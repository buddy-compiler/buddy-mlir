#!/usr/bin/env python3
# ===- import_mms.py - facebook/mms-tts-eng AOT importer -------------------===//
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
import argparse
import json
import math
import os
from pathlib import Path

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph import GraphDriver
from buddy.compiler.graph.transform import simply_fuse
from buddy.compiler.graph.type import DeviceType
from buddy.compiler.ops import tosa
from gen_mms_manifest import stage_sizes
from torch import nn
from torch._inductor.decomposition import decompositions
from torch.nn import functional as F
from transformers import AutoTokenizer, VitsModel


class Encoder(nn.Module):
    """Encode padded token ids and compute the duration conditioning once."""

    def __init__(self, model):
        super().__init__()
        self.text = model.text_encoder
        self.duration = model.duration_predictor

    def forward(self, tokens):
        # The attention reduction uses 16 partial sums. Mask any extra keys.
        length = tokens.shape[-1]
        if length % 16:
            tokens = F.pad(tokens, (0, -length % 16))
        ids = tokens[:, 0, :]
        mask = tokens[:, 1:2, :].float()
        padding = mask.transpose(1, 2)
        attention = (1.0 - mask.unsqueeze(1)) * torch.finfo(torch.float32).min
        attention = attention.expand(1, 1, ids.shape[1], ids.shape[1])
        x = self.text.embed_tokens(ids) * math.sqrt(
            self.text.config.hidden_size
        )
        x = x * padding
        # Inference does not need the training-time random LayerDrop branch.
        for layer in self.text.encoder.layers:
            x = layer(x, padding, attention)[0]
        x = (x * padding).transpose(1, 2)
        if length % 16:
            x, mask = x[:, :, :length], mask[:, :, :length]
        stats = self.text.project(x) * mask
        d = self.duration
        cond = d.conv_proj(d.conv_dds(d.conv_pre(x), mask)) * mask
        return torch.cat((stats, cond), dim=1)


class Duration(nn.Module):
    """One inverse duration coupling, up to its data-dependent spline."""

    def __init__(self, flow):
        super().__init__()
        self.flow = flow

    def forward(self, inputs):
        x, mask, cond = inputs[:, :1], inputs[:, 1:2], inputs[:, 2:]
        x = self.flow.conv_pre(x)
        return self.flow.conv_proj(self.flow.conv_dds(x, mask, cond)) * mask


class Flow(nn.Module):
    """Reverse residual couplings with a static split at each WaveNet gate."""

    def __init__(self, flow):
        super().__init__()
        self.flow = flow

    def forward(self, inputs):
        x, mask = inputs[:, :-1], inputs[:, -1:]
        for coupling in reversed(self.flow.flows):
            a, b = x.flip(1).chunk(2, 1)
            hidden = coupling.conv_pre(a) * mask
            net = coupling.wavenet
            skip = 0
            for i, (layer, output) in enumerate(
                zip(net.in_layers, net.res_skip_layers)
            ):
                left, right = layer(hidden).chunk(2, 1)
                value = output(left.tanh() * right.sigmoid())
                if i + 1 < net.num_layers:
                    residual, value = value.chunk(2, 1)
                    hidden = (hidden + residual) * mask
                skip = skip + value
            mean = coupling.conv_post(skip * mask) * mask
            x = torch.cat((a, (b - mean) * mask), dim=1)
        return x


class Vocoder(nn.Module):
    """Keep the original latent ABI and mask padded audio in speech windows."""

    def __init__(self, decoder, masked=False):
        super().__init__()
        self.decoder = decoder
        self.masked = masked

    def forward(self, inputs):
        dec = self.decoder
        if not self.masked:
            return dec(inputs).squeeze(1)
        x, mask = inputs[:, :-1], inputs[:, -1:]
        x = dec.conv_pre(x) * mask
        for i, upsample in enumerate(dec.upsampler):
            stride = upsample.stride[0]
            mask = (
                mask.unsqueeze(-1)
                .expand(1, 1, mask.shape[-1], stride)
                .reshape(1, 1, -1)
            )
            x = upsample(F.leaky_relu(x, dec.config.leaky_relu_slope)) * mask
            total = 0
            for j in range(dec.num_kernels):
                block = dec.resblocks[i * dec.num_kernels + j]
                y = x
                for first, second in zip(block.convs1, block.convs2):
                    z = first(F.leaky_relu(y, block.leaky_relu_slope)) * mask
                    y = (
                        y
                        + second(F.leaky_relu(z, block.leaky_relu_slope)) * mask
                    )
                total = total + y
            x = total / dec.num_kernels
        return dec.conv_post(F.leaky_relu(x)).tanh().squeeze(1)


def export(output, stage, module, inputs, spec):
    name = "forward" if stage == "vocoder" else f"mms_{stage}"
    compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=decompositions,
        func_name=name,
    )
    graphs = compiler.importer(module.eval(), inputs)
    if len(graphs) != 1:
        raise ValueError(f"{stage}: expected a single graph, got {len(graphs)}")
    graph = graphs[0]
    params = compiler.imported_params[graph]
    count = sum(p.numel() for p in params)
    key = "params_size" if stage in ("speech", "vocoder") else f"{stage}_params"
    if count != spec[key] or any(p.dtype != torch.float32 for p in params):
        raise ValueError(
            f"{stage}: unexpected weight layout ({count} parameters)"
        )
    print(f"{stage}: {count:,} float32 parameters", flush=True)
    graph.fuse_ops([simply_fuse])
    key = f"{stage}_subgraph"
    graph.op_groups[key] = graph.op_groups.pop("subgraph0")
    graph.group_map_device[key] = DeviceType.CPU
    driver = GraphDriver(graph)
    driver.subgraphs[0].lower_to_top_level_ir()
    with (output / f"{stage}_subgraph.mlir").open("w") as file:
        print(driver.subgraphs[0]._imported_module, file=file)
    with (output / f"{stage}_forward.mlir").open("w") as file:
        print(driver.construct_main_graph(True), file=file)
    return params


def write_weights(file, params):
    for param in params:
        param.detach().cpu().contiguous().numpy().tofile(file)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Compile facebook/mms-tts-eng")
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    spec = json.loads(args.spec.read_text())
    tokens = stage_sizes(spec)["max_tokens"]
    size = spec["max_seq_len"]
    if type(size) is not int or size <= 0:
        raise ValueError("invalid MMS latent length")
    # The build tracks this file even when the local override is cleared.
    checkpoint = output / "checkpoint.txt"
    local = (
        checkpoint.read_text().rstrip("\n")
        if checkpoint.is_file()
        else os.getenv("MMS_MODEL_PATH")
    )
    model_path = local or spec["hf_model_path"]
    revision = spec["model_revision"]
    model = VitsModel.from_pretrained(
        model_path, revision=revision, dtype=torch.float32
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, revision=revision)
    config = model.config
    if (
        config.model_type != "vits"
        or config.speaker_embedding_size != 0
        or not config.use_stochastic_duration_prediction
        or config.flow_size != spec["flow_size"]
        or config.upsample_rates != spec["upsample_rates"]
        or config.hidden_size != config.flow_size
        or config.hidden_size != 192
        or config.sampling_rate != spec["sample_rate"]
        or config.speaking_rate != 1.0
        or config.noise_scale != 0.667
        or config.noise_scale_duration != 0.8
        or config.duration_predictor_num_flows != 4
        or config.duration_predictor_flow_bins != 10
        or config.duration_predictor_tail_bound != 5
        or config.prior_encoder_num_flows != 4
        or config.prior_encoder_num_wavenet_layers != 4
        or config.wavenet_kernel_size != 5
        or config.wavenet_dilation_rate != 1
        or config.resblock_kernel_sizes != [3, 7, 11]
        or config.resblock_dilation_sizes != [[1, 3, 5]] * 3
        or config.upsample_kernel_sizes != [16, 16, 4, 4]
        or not tokenizer.add_blank
        or tokenizer.phonemize
        or not tokenizer.normalize
        or tokenizer.language != "eng"
        or len(tokenizer.encoder) != config.vocab_size
        or tokenizer.pad_token_id != 0
    ):
        raise ValueError("incompatible MMS-TTS checkpoint")
    for layer in model.flow.modules():
        if nn.utils.parametrize.is_parametrized(layer, "weight"):
            nn.utils.parametrize.remove_parametrizations(layer, "weight")

    channels = spec["flow_size"]
    with (output / "text.data").open("wb") as file:
        ids = torch.zeros(1, 2, tokens, dtype=torch.int64)
        ids[:, 1] = 1
        encoder = export(output, "encoder", Encoder(model), ids, spec)
        write_weights(file, encoder)
        flows = model.duration_predictor.flows
        features = torch.zeros(1, channels + 2, tokens)
        duration = export(
            output, "duration", Duration(flows[-1]), features, spec
        )
        names = {p.data_ptr(): name for name, p in flows[-1].named_parameters()}
        for layer in reversed(flows[2:]):
            weights = dict(layer.named_parameters())
            write_weights(
                file, [weights[names[p.data_ptr()]] for p in duration]
            )
        write_weights(file, (flows[0].translate, flows[0].log_scale))
        latent = torch.zeros(1, channels + 1, spec["flow_window"])
        flow = export(output, "flow", Flow(model.flow), latent, spec)
        write_weights(file, flow)
    features = torch.zeros(1, channels, size)
    params = export(output, "vocoder", Vocoder(model.decoder), features, spec)
    audio = torch.zeros(1, channels + 1, spec["speech_window"])
    shared = export(output, "speech", Vocoder(model.decoder, True), audio, spec)
    if [p.data_ptr() for p in params] != [p.data_ptr() for p in shared]:
        raise ValueError("inconsistent vocoder parameter ordering")
    with (output / spec["weight_file"]).open("wb") as file:
        write_weights(file, params)
    (output / spec["tokenizer_file"]).write_text(json.dumps(tokenizer.encoder))


if __name__ == "__main__":
    main()
