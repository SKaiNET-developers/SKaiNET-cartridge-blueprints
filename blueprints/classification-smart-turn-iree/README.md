# classification-smart-turn-iree

A cartridge blueprint for an end-of-turn detector after [pipecat-ai/smart-turn](https://github.com/pipecat-ai/smart-turn): a Whisper-tiny encoder with attention pooling and a small classifier over the last 8 seconds of speech, defined in the SKaiNET DSL and compiled with IREE.

**Status: in progress.** Flavor `upstream-v3-2` materializes into a signed pack for the four Android targets, and the Kotlin model reproduces upstream's published accuracy on the English and German test recordings. The Android API over the pack is written and compiles; no pack has run on a device yet.

| Step | State |
|---|---|
| `fetch`: the pinned upstream file, digest-verified | works |
| `convert`: upstream ONNX weights under the Kotlin model's names, and the label set | works |
| `export`: the model traced to one StableHLO function | works |
| `compile`: CPU and Vulkan, arm64-v8a and armeabi-v7a | compiles; not run on a device |
| `build-runtime`, `pack`, `sign` | works; signature and artifact digests verified with the spec's `verify_manifest.py` |
| `upstream-parity` and `host-parity` verification | pass |
| `measure`: accuracy on a dataset's test split | works; run on the upstream test set with the eager model and with the compiled module on the host, see below |
| `calibrate` | not written |
| `features`, `train` (flavor `whisper-tiny-ende`) | not written |
| Kotlin API: front end, pack reader, `TurnDetector` (common); IREE runner (`androidMain`) | written; tested on the host with the eager model in place of the compiled module; not run on a device |

## What it builds

| | |
|---|---|
| Task | Classification, profile `classification/v1` |
| Labels | `incomplete`, `complete` |
| Input | Log-mel `[80, 800]` of the last 8 seconds of 16 kHz speech, computed by the host |
| Output | Two logits `[0, z]`; `sigmoid(z)` is the probability that the turn is complete |
| Decision | The host's. The module returns logits only. |

## Use a pack from an Android app

No native code of your own: the pack carries the generic IREE module runner, and its Kotlin side comes with this library.

```kotlin
val pack = SmartTurnCartridge.packFromAssets(context, "smart-turn")   // or PackDir("/path/to/pack_dir")
val detector = SmartTurnCartridge.open(pack)                          // Vulkan or CPU, as the pack was built

// The current turn so far: 16 kHz mono samples in [-1, 1]. Only the last 8 seconds are used.
val probability = detector.probabilityComplete(pcm)
detector.close()
```

`TurnDetector` returns the probability and nothing else. When to ask (typically when your voice activity detector reports a pause) and what to do with the answer are the host's. Verify the pack's manifest before opening it; `PackDir` only locates files.

## The front end is part of the contract

A host must prepare audio exactly as the model was trained on it:

1. Keep the last 128,000 samples; pad shorter audio with zeros at the front (`TurnWindow.last`).
2. Normalize the padded window to zero mean and unit variance (`TurnWindow.normalize`). The padding takes part.
3. Whisper log-mel, 80 bins, 800 frames (SKaiNET-audio `MelSpectrogram` with `MelConfig.whisper(maxFrames = 800)`).

`TurnFrontend.features(pcm)` does all three, and `TurnDetector` calls it; it is the same code the recipe's checks run.

`FrontendParityTest` checks these three steps against the upstream feature extractor.

## Materialize a pack

Prerequisites: JDK 21+, Docker for the IREE steps, and an Ed25519 key (`openssl genpkey -algorithm ed25519`).

Copy [`profiles/example.cpu-arm64.upstream-v3-2.json`](profiles/example.cpu-arm64.upstream-v3-2.json) (or the Vulkan one), set `target` to one of `cpu-arm64`, `vulkan-arm64`, `cpu-armv7`, `vulkan-armv7`, and run:

```
./gradlew :blueprints:classification-smart-turn-iree:materializeCartridge -Pprofile=<yours>.json -PsigningKeyFile=<ed25519.pem>
```

It fetches the upstream file at the pinned revision, converts, exports, compiles for the target, takes the module runner for the ABI from the released runtime, and writes `build/cartridge/<id>/`:

| Artifact | Size |
|---|---|
| `artifacts/model/smart-turn.vmfb`, weights inside | about 32 MB |
| `artifacts/runtime/libskainet_iree_module.so` | 0.8 MB (arm64), 0.6 MB (armv7) |
| `artifacts/other/label-set.json` | `incomplete`, `complete` |
| `descriptor.json`, `manifest.json` | effective license `MIT AND BSD-2-Clause` |

The materializer stops until the profile carries `measurements.performance` from a run of this pack on your device; it never copies numbers for you:

```json
"measurements": { "performance": { "latency_p50_ms": 0, "measured_on": "<your device, your run>" } }
```

The pack has no calibration artifact, so under `classification/v1` it is a plain classifier: the top label, which is `complete` exactly when the probability is above 0.5. The weights are not packed a second time next to the module.

## Work on the recipe without a profile

The upstream weights are never in the tree. With a local copy of `smart-turn-v3.2-gpu.onnx` from the pinned revision:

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

The inputs of these checks are synthetic (tones, noise, a modulated sweep).

## Accuracy on recorded speech

Flavor `upstream-v3-2`, the eager Kotlin model on a development machine, on every English and German row of [`pipecat-ai/smart-turn-data-v3.2-test`](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-test) at revision `dfc179241fee65b0efe81ca37786f41ce26f38ec` (CC-BY-4.0):

| Language | Recordings | Accuracy | Precision | Recall | Cut off too early | Kept waiting | Upstream's published accuracy |
|---|---|---|---|---|---|---|---|
| German | 1,322 | 96.60% | 0.957 | 0.976 | 29 | 16 | 96.60% |
| English | 7,820 | 94.71% | 0.940 | 0.953 | 233 | 181 | 94.71% |
| Both | 9,142 | 94.98% | 0.943 | 0.956 | 262 | 197 | |

"Cut off too early" counts recordings labeled incomplete that the model calls complete; "kept waiting" the opposite. The published figures are from upstream's [benchmark of the same file](https://huggingface.co/pipecat-ai/smart-turn-v3/blob/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/benchmarks/smart-turn-v3.2-gpu.md).

Recording by recording, against upstream's own preprocessing and onnxruntime on the same 9,142 files: the largest difference in the probability is 2.2e-5, and the top class never differs.

By origin, as the dataset marks each row: the 5,367 English recordings of people score 95.45%, the 2,453 synthesized English ones 93.07%. All 1,322 German recordings are synthesized speech, so the German figure says nothing about recorded German. The report lists every part of the test set under `by_source` and both origins under `by_origin`.

The compiled module gives the same result. Built by IREE for the host CPU and run on the same 9,142 recordings, its logits differ from the eager model's by at most 5.5e-5 and its top class never differs, so its accuracy is the table above.

What this does not cover: a device (the arm64 and Vulkan modules are compiled but have not run), recorded German speech, and audio from a real microphone in a real conversation.

To repeat it:

```
./gradlew :blueprints:classification-smart-turn-iree:prepareSmartTurnData -PdatasetDir=<dir> -PacceptDatasetLicense=CC-BY-4.0
./gradlew :blueprints:classification-smart-turn-iree:measure -PsmartTurnOnnx=<file> -PsmartTurnDataset=<dir>/dataset.json
```

`prepareSmartTurnData` is not a recipe step. It downloads the ten pinned parquet files (4.8 GB, digest-verified), keeps the rows with language `eng` or `deu` (`-PdatasetLanguages=` chooses others), decodes their FLAC audio and writes `dataset.json` with 16 kHz WAV files (2.4 GB). Every decoded recording is checked against the MD5 its FLAC stream carries. The manifest format is [`schema/dataset-manifest.schema.json`](schema/dataset-manifest.schema.json); any data in that form works.

`measure` writes `build/blueprint/quality-report.upstream-v3-2.json` and, next to it, the logits of every recording. Its log and the report's `dataset` section state what was measured on: the manifest's digest, the source, revision, license and pinned files, the recordings per language and label, how many are recorded and how many synthesized, and the hours and lengths of the audio. With a profile it reads the profile's `dataset` input instead of `-PsmartTurnDataset`. Copy the report's `quality` into your profile's `measurements.quality`. The eager model is slow: the full set took about 45 minutes with six workers (`-PmeasureWorkers=`) on a 12-core machine.

`measureModule` with the same two properties repeats the measurement on the compiled module (needs Docker and a finished `measure`): it writes every recording's log-mel, calls `iree-run-module` once per recording, and fails if a logit differs from the eager model's by more than 1e-3 or a top class differs. It took two and a half hours with ten parallel calls.

`jvmTest -PsmartTurnOnnx=<file> -PsmartTurnDataset=<dir>/dataset.json` adds a parity check on 48 of the recordings against onnxruntime.

## Notes for maintainers

- **Exact GELU.** Whisper is trained with the exact (erf) GELU. The encoder in SKaiNET-transformers calls `ops.gelu(x)`, whose default is the tanh approximation. With it, the probability differs from upstream by up to 4e-3 near 0.5. The recipe runs and exports the model under `ExactGelu`, a context that forces the exact form, until the encoder asks for it itself.
- **Weights the exporter left unnamed.** The upstream ONNX keeps PyTorch names for biases, normalization, convolutions and the classifier, but the weight of every `Linear` applied to a sequence is an anonymous `MatMul` operand stored as `[in, out]`. `UpstreamOnnx` finds each through the graph (the `MatMul` its bias is added to; for `k_proj`, which has no bias, the third square `MatMul` on the same input as `q_proj` and `v_proj`) and transposes it.
- **Model size in the graph.** The export folds 8M weights into the StableHLO text, about 103 MiB. It compiles in about 12 seconds per target to a module of about 32 MB. Externalizing the weights (as `asr-whisper-iree` does with `params.irpa`) is an open choice.
- **Batch.** The encoder is built for one window at a time. Training needs a batch dimension in SKaiNET-transformers.

## Sources and licenses

| Source | Revision | License | Redistribution |
|---|---|---|---|
| [`pipecat-ai/smart-turn-v3`](https://huggingface.co/pipecat-ai/smart-turn-v3), `smart-turn-v3.2-gpu.onnx` | `f766f81d3cfdf7737ac64aad813d91bbfd56bf93` | BSD-2-Clause | allowed |
| [`openai/whisper-tiny`](https://huggingface.co/openai/whisper-tiny), `config.json`, `model.safetensors` | `169d4a4341b33bc18d8881c4b69c2e104e1cc0af` | Apache-2.0 | allowed |

The test data (`samples/smart-turn-test.source.json`, CC-BY-4.0) is used to measure only. Nothing derived from it enters a pack.

The blueprint is MIT. A pack built from it carries the licenses of what it is derived from.

This blueprint re-implements the model architecture of smart-turn, Copyright (c) 2024–2025, Daily, released under the BSD 2-Clause License. No upstream source code is included.
