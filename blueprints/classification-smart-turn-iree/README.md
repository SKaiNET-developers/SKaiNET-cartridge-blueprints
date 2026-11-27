# classification-smart-turn-iree

A cartridge blueprint for an end-of-turn detector after [pipecat-ai/smart-turn](https://github.com/pipecat-ai/smart-turn): a Whisper-tiny encoder with attention pooling and a small classifier over the last 8 seconds of speech, defined in the SKaiNET DSL and compiled with IREE.

**Status: in progress.** The inference path works on a development machine and is checked against upstream. The blueprint cannot be materialized into a pack yet.

| Step | State |
|---|---|
| `convert`: upstream ONNX weights under the Kotlin model's names | works |
| `export`: the model traced to one StableHLO function | works |
| Compile with IREE and run on the host CPU | works (`parityHost`) |
| `upstream-parity` and `host-parity` verification | pass |
| `fetch` wired to the pinned sources, `compile` per Android target, `build-runtime`, `pack`, `sign` | not written |
| `calibrate`, `measure` | not written |
| `features`, `train` (flavor `whisper-tiny-ende`) | not written |
| Device binding (`androidMain`) | not written |

## What it builds

| | |
|---|---|
| Task | Classification, profile `classification/v1` |
| Labels | `incomplete`, `complete` |
| Input | Log-mel `[80, 800]` of the last 8 seconds of 16 kHz speech, computed by the host |
| Output | Two logits `[0, z]`; `sigmoid(z)` is the probability that the turn is complete |
| Decision | The host's. The module returns logits only. |

## The front end is part of the contract

A host must prepare audio exactly as the model was trained on it:

1. Keep the last 128,000 samples; pad shorter audio with zeros at the front (`TurnWindow.last`).
2. Normalize the padded window to zero mean and unit variance (`TurnWindow.normalize`). The padding takes part.
3. Whisper log-mel, 80 bins, 800 frames (SKaiNET-audio `MelSpectrogram` with `MelConfig.whisper(maxFrames = 800)`).

`FrontendParityTest` checks these three steps against the upstream feature extractor.

## Run what exists

The upstream weights are never in the tree. Download `smart-turn-v3.2-gpu.onnx` from the pinned revision in `blueprint.json` and pass its path:

```
./gradlew :blueprints:classification-smart-turn-iree:convert         -PsmartTurnOnnx=<file>
./gradlew :blueprints:classification-smart-turn-iree:exportStableHlo -PsmartTurnOnnx=<file>
./gradlew :blueprints:classification-smart-turn-iree:parityHost      -PsmartTurnOnnx=<file>   # needs Docker
./gradlew :blueprints:classification-smart-turn-iree:jvmTest         -PsmartTurnOnnx=<file>
```

Without `-PsmartTurnOnnx` the tests that need the file are skipped and say so.

`onnxInventory -PsmartTurnOnnx=<file> -PinventoryOut=<listing.txt>` lists what SKaiNET's ONNX reader finds in a file (opsets, node counts, each initializer with its shape and two checksums) in a form that can be compared with another ONNX reader.

## Measured on a development machine

| Check | Result | Tolerance |
|---|---|---|
| Kotlin model against onnxruntime on the upstream file, five inputs, on the probability | largest difference 2.7e-6 | 1e-3 |
| Log-mel against the upstream feature extractor, 5 s of synthetic audio | largest difference 4.0e-6 | 1e-3 |
| Audio to probability against upstream, same audio | 2.2e-6 | 1e-3 |
| IREE module on the host CPU against the eager model, five inputs, on the logits | largest difference 1.0e-5 | 1e-3 |
| SKaiNET's ONNX reader against the Python `onnx` package on the upstream file | 110 of 110 facts equal | exact |

The inputs are synthetic (tones, noise, a modulated sweep). No recorded speech and no accuracy on the upstream test set have been measured yet.

## Notes for maintainers

- **Exact GELU.** Whisper is trained with the exact (erf) GELU. The encoder in SKaiNET-transformers calls `ops.gelu(x)`, whose default is the tanh approximation. With it, the probability differs from upstream by up to 4e-3 near 0.5. The recipe runs and exports the model under `ExactGelu`, a context that forces the exact form, until the encoder asks for it itself.
- **Weights the exporter left unnamed.** The upstream ONNX keeps PyTorch names for biases, normalization, convolutions and the classifier, but the weight of every `Linear` applied to a sequence is an anonymous `MatMul` operand stored as `[in, out]`. `UpstreamOnnx` finds each through the graph (the `MatMul` its bias is added to; for `k_proj`, which has no bias, the third square `MatMul` on the same input as `q_proj` and `v_proj`) and transposes it.
- **Model size in the graph.** The export folds 8M weights into the StableHLO text, about 103 MiB. It compiles in about 12 seconds to a 31 MB module. Externalizing the weights (as `asr-whisper-iree` does with `params.irpa`) is an open choice.
- **Batch.** The encoder is built for one window at a time. Training needs a batch dimension in SKaiNET-transformers.

## Sources and licenses

| Source | Revision | License | Redistribution |
|---|---|---|---|
| [`pipecat-ai/smart-turn-v3`](https://huggingface.co/pipecat-ai/smart-turn-v3), `smart-turn-v3.2-gpu.onnx` | `f766f81d3cfdf7737ac64aad813d91bbfd56bf93` | BSD-2-Clause | allowed |
| [`openai/whisper-tiny`](https://huggingface.co/openai/whisper-tiny), `config.json`, `model.safetensors` | `169d4a4341b33bc18d8881c4b69c2e104e1cc0af` | Apache-2.0 | allowed |

The blueprint is MIT. A pack built from it carries the licenses of what it is derived from.

This blueprint re-implements the model architecture of smart-turn, Copyright (c) 2024–2025, Daily, released under the BSD 2-Clause License. No upstream source code is included.
