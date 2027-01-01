# ===- import_ltx_video.py - LTX-Video importer ---------------------------===//
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ===----------------------------------------------------------------------===//
#
# Imports the text encoder, the VAE and the transformer as seven stages:
#
#   t5_block     one block of the T5 encoder; called per layer
#   t5_final     its output norm
#   vae_encoder  a picture -> the latents of the first frame
#   dit_prepare  patchify, timestep and caption embedders
#   dit_block    one transformer block; compiled once, called per layer with
#                the weights of that layer
#   dit_final    output norm and projection
#   vae_decoder  latents -> RGB frames
#
# Writes <stage>_forward.mlir and <stage>_subgraph.mlir, ltx_kernels.mlir (the
# kernels all stages call), the weights in arg0.data and those of T5, with its
# token embedding and position bias, in text_encoder.data (a page aligned
# section per stage, one per layer for the blocks), the layout of these files
# and of the inputs in ltx_abi.json, and tokenizer.json.
#
# ===----------------------------------------------------------------------===//

import argparse
import base64
import concurrent.futures
import hashlib
import inspect
import json
import os
import re
import sys

import numpy
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "../../.."))
sys.path.insert(0, _HERE)
_PACKAGES = os.path.join(_REPO, "build", "python_packages")
if os.path.isdir(_PACKAGES) and _PACKAGES not in sys.path:
    sys.path.insert(0, _PACKAGES)

import ltx_model  # noqa: E402
from ltx_kernels import KernelSet  # noqa: E402

PAGE = 4096
KERNELS_MLIR = "ltx_kernels.mlir"
TEXT_WEIGHTS = "text_encoder.data"


def geometry(spec):
    frames, height, width = (spec[k] for k in ("frames", "height", "width"))
    if frames % 8 != 1 or height % 32 or width % 32:
        raise ValueError(f"unsupported size {width}x{height}, {frames} frames")
    f, h, w = (frames - 1) // 8 + 1, height // 32, width // 32
    return f, h, w


def _lower_ops(graph, kernels):
    """Replaces the buddy::ltx_* nodes by calls of the kernels."""
    from buddy.compiler.graph.operation import CallExternalOp

    def shape(name):
        return list(graph.node_table[name].tensor_meta["shape"])

    for index, node in enumerate(graph.body):
        kind = getattr(node, "ltx_kind", None)
        if kind is None:
            continue
        args = [a for a in node.args if isinstance(a, str)]
        out = list(node.tensor_meta["shape"])
        x = shape(args[0])
        if kind == "linear":
            fn = kernels.get("linear", x[0], x[1], out[1])
        elif kind == "conv3d":
            fn = kernels.get("conv3d", *x, out[-1])
        else:
            fn = kernels.get(kind, x[0], shape(args[1])[0], x[1], node.args[-1])
        call = CallExternalOp(
            call_func_name=fn,
            args=args,
            args_index=[0] * len(args),
            tensor_meta={"shape": out, "dtype": node.tensor_meta["dtype"]},
            name=node.name,
        )
        call._parents = list(node._parents)
        call._children = list(node._children)
        graph.body[index] = call
        graph.node_table[node.name] = call
    graph._enable_external_calls = True


def _contiguous(tensor):
    """ "2x3xf32" -> the layout of a contiguous buffer at any offset"""
    strides, stride = [], 1
    for size in reversed(tensor.split("x")[:-1]):
        strides.insert(0, stride)
        stride *= int(size)
    return f"strided<{strides}, offset: ?>"


def _call_on_buffers(line):
    """The declaration or the call of a kernel, on buffers instead of tensors.
    A kernel only reads its arguments (`read_only`) and writes its result to
    a buffer that is allocated here (`restrict`: nothing else is in it).

    A declaration on tensors cannot say this: one-shot bufferization assumes
    that the result may be any of the arguments, thus that the arguments may
    share a buffer, and copies some of them. And with the allocation here, the
    passes of upstream MLIR free the buffer after its last use.

    The kernels take contiguous arguments (ltx_kernels.mem). With one that is
    not, such as some columns of a matrix, bufferization fails."""
    head, types = line.split(" -> ")[0], re.findall(r"tensor<([^<>]*)>", line)
    buffers = [f"memref<{t}, {_contiguous(t)}>" for t in types]
    result = f"memref<{types[-1]}>"
    declared = re.match(r"(.*func\.func private @\w+)\(", head)
    if declared:
        attributes = line[line.index(" attributes ") :]
        return f"{declared[1]}({', '.join(buffers)}){attributes}"
    indent, name, kernel, operands = re.match(
        r"(\s*)%(\w+) = (?:func\.)?call (@\w+)\((.*?)\)", head
    ).groups()
    lines, args = [], []
    for i, (operand, tensor, buffer) in enumerate(
        zip(operands.split(", "), types[:-1], buffers[:-1], strict=True)
    ):
        args.append(f"%k{name}_{i}")
        lines.append(
            f"{args[-1]} = bufferization.to_buffer {operand} read_only"
            f" : tensor<{tensor}> to {buffer}"
        )
    lines += [
        f"%k{name} = memref.alloc() alignment = 64 : {result}",
        f"%k{name}_out = memref.cast %k{name} : {result} to {buffers[-1]}",
        f"func.call {kernel}({', '.join([*args, f'%k{name}_out'])})"
        f" : ({', '.join(buffers)}) -> ()",
    ]
    lines.append(
        f"%{name} = bufferization.to_tensor %k{name} restrict writable"
        f" : {result} to tensor<{types[-1]}>"
    )
    return "\n".join(indent + x for x in lines)


def _with_buffers(subgraph):
    """Puts the kernel calls on buffers and declares the layouts of the
    arguments of the subgraph: contiguous, at an offset (the parameters are
    parts of one buffer). With the default, unknown strides, the ops on these
    buffers could not be vectorized."""

    def argument(match):
        layout = _contiguous(match[1])
        return f"{match[0]} {{bufferization.buffer_layout = {layout}}}"

    lines = subgraph.split("\n")
    for i, line in enumerate(lines):
        if "func.func private @" in line or re.search(r"\bcall @ltx_", line):
            lines[i] = _call_on_buffers(line)
        elif "func.func @" in line:
            lines[i] = re.sub(r"%arg\d+: tensor<([^<>]*)>", argument, line)
    return "\n".join(lines)


def export_stage(stage, module, inputs, kernels, output_dir):
    """Imports `module`; returns its parameters by name, in ABI order."""
    from buddy.compiler.frontend import DynamoCompiler
    from buddy.compiler.graph import GraphDriver
    from buddy.compiler.graph.operation import Op, OpType, OutputOp
    from buddy.compiler.graph.transform import simply_fuse
    from buddy.compiler.ops import tosa
    from torch._inductor.decomposition import decompositions

    compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=decompositions,
    )

    def op_class(kind):
        class LtxOp(Op):
            ltx_kind = kind

            def __init__(self):
                super().__init__()
                self._op_type = OpType.Unfusable

        return LtxOp

    for kind in ("linear", "conv3d", "attn", "attn_bias", "attn_pair"):
        compiler._ops_map[f"ltx_{kind}.default"] = op_class(kind)

    with torch.no_grad():
        graphs = compiler.importer(module, *inputs)
    if len(graphs) != 1:
        raise RuntimeError(f"{stage}: expected one graph, got {len(graphs)}")
    graph = graphs[0]
    params = compiler.imported_params[graph]
    args = list(inspect.signature(module.forward).parameters)
    sources = [s.lower() for s in compiler.imported_input_sources[graph]]
    if [f"l_{a}_" for a in args] != sources:
        raise RuntimeError(f"{stage}: inputs {sources}, expected {args}")
    _lower_ops(graph, kernels)
    graph.fuse_ops([simply_fuse])
    driver = GraphDriver(graph)
    results = next(n for n in graph.body if isinstance(n, OutputOp)).args
    if list(results) != list(driver._subgraphs_outputs["subgraph0"]):
        raise RuntimeError(f"{stage}: the results are reordered")
    driver.subgraphs[0].lower_to_top_level_ir()
    subgraph = str(driver.subgraphs[0]._imported_module).replace(
        "@subgraph0", f"@subgraph_{stage}"
    )
    subgraph = _with_buffers(subgraph)
    forward = (
        str(driver.construct_main_graph(True))
        .replace("@subgraph0", f"@subgraph_{stage}")
        .replace("@forward(", f"@forward_{stage}(")
    )
    for kind, text in (("subgraph", subgraph), ("forward", forward)):
        with open(os.path.join(output_dir, f"{stage}_{kind}.mlir"), "w") as f:
            f.write(text)

    # Match by identity: equal values may be different parameters.
    names = {id(p): n for n, p in module.named_parameters()}
    by_ptr = {p.data_ptr(): n for n, p in module.named_parameters()}
    order = [names.get(id(p)) or by_ptr[p.data_ptr()] for p in params]
    if len(set(order)) != len(order) or len(order) != len(names):
        raise RuntimeError(f"{stage}: parameters do not match the module")
    return order


def stage_inputs(stage, f, h, w, text_tokens):
    m, d = f * h * w, ltx_model.DIM
    shapes = {
        "dit_prepare": [[2, 256], [text_tokens, 4096], [m, 128]],
        "dit_block": [
            [2, 6 * d],
            [m, d],
            [m, d // 2],
            [m, d // 2],
            [text_tokens, d],
            [text_tokens],
        ],
        "dit_final": [[2, d], [m, d]],
        "vae_decoder": [[f, h, w, 128], [1, 256]],
        "vae_encoder": [[32 * h, 32 * w, 3]],
        "t5_block": [
            [text_tokens, ltx_model.T5_DIM],
            [ltx_model.T5_HEADS, text_tokens, text_tokens],
        ],
        "t5_final": [[text_tokens, ltx_model.T5_DIM]],
    }[stage]
    return [torch.zeros(s) for s in shapes]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def sample_sha256(path):
    """SHA-256 of 1024 pages spread evenly over a file (LtxVideoRunner.cpp has
    the same function): tells other weights or another layout of them without
    reading all the 15 GB. It does not find single damaged bytes."""
    digest = hashlib.sha256()
    pages = -(-os.path.getsize(path) // PAGE)
    with open(path, "rb") as f:
        for i in range(1024):
            f.seek(pages * i // 1024 * PAGE)
            digest.update(f.read(PAGE))
    return digest.hexdigest()


# The interface between the runner and the compiled model, kModelAbi of
# LtxPackage.h: increase both when the arguments of a stage change.
MODEL_ABI = 1


def model_abi_marker(abi):
    """The name of an empty function of the model library, by which the runner
    knows the library of a manifest. It depends on everything in ltx_abi.json:
    the samples of the weights, their sections, the sizes the stages are
    compiled for, the kind of kernels."""
    text = json.dumps(abi, sort_keys=True)
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    return f"ltx_model_abi{MODEL_ABI}_{digest}"


class TextEncoderWeights:
    """The tensors of a sharded safetensors directory, read on use."""

    def __init__(self, directory):
        from safetensors import safe_open

        index = os.path.join(directory, "model.safetensors.index.json")
        with open(index) as f:
            self.shards = json.load(f)["weight_map"]
        self.files = {
            name: safe_open(os.path.join(directory, name), "pt")
            for name in set(self.shards.values())
        }

    def __getitem__(self, name):
        return self.files[self.shards[name]].get_tensor(name)


def write_tokenizer(model_path, path):
    """The SentencePiece model as the tokenizer.json that BgeM3Tokenizer.h
    reads (the unigram pieces, the normalizer, the control tokens)."""
    from sentencepiece import sentencepiece_model_pb2

    model = sentencepiece_model_pb2.ModelProto()
    with open(model_path, "rb") as f:
        model.ParseFromString(f.read())
    norm = model.normalizer_spec
    if (
        model.trainer_spec.model_type != model.trainer_spec.UNIGRAM
        or not norm.add_dummy_prefix
        or not norm.remove_extra_whitespaces
        or not norm.escape_whitespaces
    ):
        raise ValueError(f"{model_path}: not a T5 tokenizer")
    control = [
        {"id": i, "content": p.piece, "special": True}
        for i, p in enumerate(model.pieces)
        if p.type != p.NORMAL
    ]
    if [c["content"] for c in control] != ["<pad>", "</s>", "<unk>"]:
        raise ValueError(f"{model_path}: control tokens {control}")
    charsmap = base64.b64encode(norm.precompiled_charsmap).decode()
    data = {
        "added_tokens": control,
        "normalizer": {
            "type": "Precompiled",
            "precompiled_charsmap": charsmap,
        },
        "post_processor": {"special_tokens": {"</s>": {"ids": [1]}}},
        "model": {
            "type": "Unigram",
            "unk_id": 2,
            "vocab": [[p.piece, p.score] for p in model.pieces],
        },
    }
    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False)


class WeightFile:
    """Sections of f32 words, each on a page of its own."""

    def __init__(self, out):
        self.out, self.offset, self.sections = out, 0, []

    def write(self, stage, arrays):
        start = self.offset
        for array in arrays:
            numpy.ascontiguousarray(array).tofile(self.out)
            self.offset += array.nbytes
        self.sections.append(
            {"stage": stage, "offset": start, "bytes": self.offset - start}
        )
        gap = -self.offset % PAGE
        self.out.write(b"\0" * gap)
        self.offset += gap

    def write_module(self, stage, module, order):
        params = dict(module.named_parameters())
        self.write(stage, [params[name].detach().numpy() for name in order])


def check_files(expected):
    """expected: {path: SHA-256}"""
    with concurrent.futures.ThreadPoolExecutor() as pool:
        for (path, want), got in zip(
            expected.items(), pool.map(sha256, expected)
        ):
            if got != want:
                raise RuntimeError(
                    f"{path}: SHA-256 {got}, the spec pins {want}"
                )


def import_ltx_video(spec, checkpoint, text_encoder, output_dir):
    from safetensors.torch import load_file

    check_files(
        {
            checkpoint: spec["checkpoint_sha256"],
            **{
                os.path.join(text_encoder, name): digest
                for name, digest in spec["text_encoder_sha256"].items()
            },
        }
    )
    sd = load_file(checkpoint)
    t5 = TextEncoderWeights(os.path.join(text_encoder, "text_encoder"))
    f, h, w = geometry(spec)
    cond, text = h * w, spec["text_tokens"]
    # "ime": the matrix engine of the SpacemiT K3 A100 cores
    ime = spec.get("ime") is True
    ltx_model.select(ime)
    kernels = KernelSet("ltx", ime)
    os.makedirs(output_dir, exist_ok=True)
    with (
        open(os.path.join(output_dir, spec["weight_file"]), "wb") as main_out,
        open(os.path.join(output_dir, TEXT_WEIGHTS), "wb") as text_out,
    ):
        main, words = WeightFile(main_out), WeightFile(text_out)

        def single(file, stage, module):
            inputs = stage_inputs(stage, f, h, w, text)
            order = export_stage(stage, module, inputs, kernels, output_dir)
            file.write_module(stage, module, order)
            return order

        def layers(file, stage, count, make):
            order = single(file, stage, make(0))
            # Packing is slow: some layers at a time, written in order.
            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                for first in range(1, count, 4):
                    chunk = range(first, min(first + 4, count))
                    for module in pool.map(make, chunk):
                        file.write_module(stage, module, order)

        single(main, "dit_prepare", ltx_model.DitPrepare(sd))
        layers(
            main,
            "dit_block",
            ltx_model.LAYERS,
            lambda i: ltx_model.DitBlock(sd, i, cond),
        )
        single(main, "dit_final", ltx_model.DitFinal(sd, cond))
        single(main, "vae_decoder", ltx_model.VaeDecoder(sd))
        single(main, "vae_encoder", ltx_model.VaeEncoder(sd))

        embedding = t5["shared.weight"].bfloat16()
        words.write("t5_embedding", [embedding.view(torch.int16).numpy()])
        table = t5[
            "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"
        ].float()
        words.write(
            "t5_position", [ltx_model.t5_position_bias(table, text).numpy()]
        )
        layers(
            words,
            "t5_block",
            ltx_model.T5_LAYERS,
            lambda i: ltx_model.T5Block(t5, i),
        )
        single(words, "t5_final", ltx_model.T5Final(t5))
    write_tokenizer(
        os.path.join(text_encoder, "tokenizer", "spiece.model"),
        os.path.join(output_dir, "tokenizer.json"),
    )

    samples = [
        sample_sha256(os.path.join(output_dir, name))
        for name in (spec["weight_file"], TEXT_WEIGHTS)
    ]
    abi = {
        "params_sample_sha256": samples[0],
        "text_params_sample_sha256": samples[1],
        "latent_frames": f,
        "latent_height": h,
        "latent_width": w,
        "ime": ime,
        "layers": ltx_model.LAYERS,
        "dim": ltx_model.DIM,
        "text_tokens": text,
        "params_bytes": main.offset,
        "sections": main.sections,
        "text_params_bytes": words.offset,
        "text_sections": words.sections,
        "text_layers": ltx_model.T5_LAYERS,
        "vocabulary": len(embedding),
        "latent_mean": sd["vae.per_channel_statistics.mean-of-means"].tolist(),
        "latent_std": sd["vae.per_channel_statistics.std-of-means"].tolist(),
        "decode_timestep_scale": ltx_model.vae_timestep_scale(sd),
        # The runner takes the f32 values PyTorch computes: the angles they
        # are multiplied to are so large that the last bit matters.
        "timestep_frequencies": ltx_model.timestep_frequencies().tolist(),
        "rotary_frequencies": ltx_model.rotary_frequencies().tolist(),
    }
    marker = model_abi_marker(abi)
    abi["model_abi_marker"] = marker
    with open(os.path.join(output_dir, KERNELS_MLIR), "w") as out:
        out.write(
            kernels.module().replace(
                "module {\n",
                f"module {{\nfunc.func @{marker}() {{\nreturn\n}}\n",
                1,
            )
        )
    with open(os.path.join(output_dir, "ltx_abi.json"), "w") as out:
        json.dump(abi, out, indent=2)
    print(
        f"[import_ltx_video] {main.offset} bytes of weights, {words.offset} "
        "of the text encoder"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="LTX-Video importer")
    parser.add_argument("--spec", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--checkpoint",
        default=os.environ.get("LTX_VIDEO_CHECKPOINT"),
        help="ltxv-2b-0.9.6-distilled-04-25.safetensors",
    )
    parser.add_argument(
        "--text-encoder",
        default=os.environ.get("LTX_VIDEO_TEXT_ENCODER"),
        help="directory with text_encoder/ and tokenizer/ (T5 v1.1 XXL)",
    )
    args = parser.parse_args()
    if not args.checkpoint or not args.text_encoder:
        parser.error(
            "--checkpoint and --text-encoder (or LTX_VIDEO_CHECKPOINT and "
            "LTX_VIDEO_TEXT_ENCODER) are required"
        )
    with open(args.spec) as f:
        spec = json.load(f)
    import_ltx_video(spec, args.checkpoint, args.text_encoder, args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
