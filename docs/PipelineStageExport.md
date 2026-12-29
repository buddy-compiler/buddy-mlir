# Exporting a decoder stage

A stage is a nonempty, contiguous half-open interval of decoder layers
`[start, end)`. Use this exporter to prepare one set of MLIR entry points
and one weight file per stage. The layer partitioning workflow in
[LayerPartitioning.md](LayerPartitioning.md) addresses a different step,
parallel compilation of pieces of a model.

The first version supports a static, full-attention Qwen2 checkpoint and
the plain FP16 DeepSeek R1 Distill Qwen specification. Use a separate
output directory for each interval. The exporter checks the stage ABI
before writing its configuration. It does not launch ranks or provide a
pipeline runner.

## Export, validate and generate a manifest

Run from the repository root with the Buddy Python packages built and the
model dependencies installed. Set `DEEPSEEKR1_MODEL_PATH` to the local
DeepSeek-R1-Distill-Qwen-1.5B checkpoint. Keep the whole-model configuration
as the input for every interval.

```sh
tools=tools/buddy-codegen
python3 "$tools/gen_config.py" --spec models/deepseek_r1/specs/f16.json \
  --hf-config "$DEEPSEEKR1_MODEL_PATH/config.json" -o build/pp/config.json
for interval in 0:14 14:28; do
  start=${interval%:*}
  end=${interval#*:}
  out="build/pp/stage-$start-$end"
  python3 "$tools/import_pipeline_stage.py" --config build/pp/config.json \
    --layers "$start" "$end" --output-dir "$out"
  python3 "$tools/verify_pipeline_stage.py" --stage-dir "$out" \
    --header "$out/stage-config.inc"
  python3 "$tools/gen_manifest.py" --config "$out/config.json" \
    -o "$out/manifest.mlir"
done
```

The default loader constructs the model on the meta device, selects the
interval, then reads just the required safetensors. Single-file and indexed
sharded checkpoints are supported. Use `--load-mode full` to compare
against loading the whole checkpoint before selecting the same layers.
Packed decode weights, chunked prefill, tiered KV caches and quantized
variants are outside this ABI.

## Boundary contract

| Stage | Input | Output |
| --- | --- | --- |
| First | token IDs | hidden activations |
| Interior | hidden activations | hidden activations |
| Last | hidden activations | logits |
| Entire decoder | token IDs | logits |

A hidden activation has shape `[1, rows, activation_width]` and type
`f16`. The width is the model hidden dimension. The legacy
`shape.hidden_size` is the per-head dimension used for KV tensors.
Prefill uses the configured context length and decode uses one row.
The raw entry points use local layer numbering. Decode passes one
`memref<1xi64>` position and two KV tensors per local layer. The
stage wrapper owns these caches, so the public RHAL buffers describe the
stage boundary instead of exposing every cache.

The RAX manifest records `pp_stage_version` (1), `pp_start_layer`,
`pp_end_layer`, `pp_total_layers`, `pp_activation_type` and
`pp_activation_width`. Only the first stage requires a vocabulary.
The generated manifest describes the future shared library and runner.
The C++ parser validates a single stage. The caller must also check
coverage, ordering and compatibility across the entire chain.

## Regression tests

```sh
ninja -C build check-buddy-pipeline
ninja -C build check-buddy
```

The CTest target checks the C++ metadata parser. The Python regression
uses a small local sharded model and exercises tracing, lazy and full
loading, boundary tensors, malformed signatures and truncated weights.
