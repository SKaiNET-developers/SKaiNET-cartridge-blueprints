# Blueprint: `classification-moonshine-v2-head-iree`

A small classifier on top of a speech encoder you already run. The **Moonshine v2** streaming encoder stays
frozen; this blueprint **trains** a classification head on its rows from *your* label set and *your* recordings,
calibrates when to trust it, and compiles it with IREE for a Vulkan GPU or the CPU.

The typical use is spoken intents: an utterance goes in, and the head says *this is `play_music`, act on it*, *not
sure, use the transcript*, or *not one of mine*. The label set is yours; the code only knows classes.

This directory is a [cartridge blueprint](https://skainet-developers.github.io/SKaiNET-cartridge/skainet-cartridge/blueprints.html):
the model in the SKaiNET DSL, the Kotlin API and the complete build recipe — **no weights, no data, no native
library**. It is the first blueprint whose recipe fits weights (`train` and `calibrate` steps, ADR-018), and its
cartridges follow the `classification/v1` task profile (ADR-019).

> **Status.** Every step runs on the host and is tested. A cartridge was materialized end to end from the German
> example below; the compiled module matches the eager head on test rows (see *Verification*). It has not been run
> on a device yet. The Android binding (`ClassificationHeadCartridge`) compiles and its host-side logic is tested;
> its first run on a device is still to come.

| | |
|---|---|
| Recipe | [`blueprint.json`](blueprint.json) |
| Encoder (frozen) | `moonshine-ai/moonshine-streaming-tiny-de` @ `928bfb92…` (flavor `de`) or `moonshine-ai/moonshine-streaming-tiny` @ `f8e9dfd8…` (flavor `en`), pinned by SHA-256, MIT |
| Head | Eight masked attention poolings side by side as a hidden layer of 256, then logits. About 90 000 parameters, a 0.4 MB module |
| Your inputs | `label-set` and `dataset` (see *Three files*). The dataset's license enters the cartridge's effective license |
| Code license | MIT |
| Kotlin API | Kotlin Multiplatform (`jvm`, `android`): the head, the pack locator, the classifier and the decision are common code; the Android binding runs the compiled module |
| Targets | `vulkan-armv7`, `cpu-armv7`, `vulkan-arm64`, `cpu-arm64` (Android) |
| Toolchain | SKaiNET 0.70.0, SKaiNET-transformers 0.70.0, IREE tools 3.11.0 (all from Maven Central, plus the IREE tools image) |
| Last run with | SKaiNET 0.63.0, SKaiNET-transformers 0.64.2. The export, the parity checks and the device runs in this README were not repeated on the versions above; the blueprint builds and its unit tests pass on them. |

## Three files

You bring three files. Everything else is the recipe.

**1. A label set**, like [`samples/label-set.example.json`](samples/label-set.example.json)
([schema](schema/label-set.schema.json)):

```json
{
  "labels": ["play_music", "audio_volume_up", "audio_volume_down", "other"],
  "reject_label": "other",
  "held_out": ["qa_factoid"]
}
```

- `labels` is the output order of the head.
- `reject_label` (optional) is the class for everything else. Every recording whose label is not listed trains
  that class, so the head learns what it should refuse. It is never an accepted result.
- `held_out` (optional) names dataset labels kept away from training and calibration, so the test split can
  measure how the head treats classes it has never heard.

**2. A dataset manifest** ([schema](schema/dataset-manifest.schema.json)) next to your recordings:

```json
{
  "name": "my recordings, 2026-11",
  "entries": [
    { "audio": "wav/0001.wav", "label": "play_music", "split": "train", "speaker": "s01" },
    { "audio": "wav/0002.wav", "label": "qa_factoid", "split": "test",  "speaker": "s07" }
  ]
}
```

WAV files, 16 kHz mono, 16-bit PCM or 32-bit float. `train` fits the head, `dev` picks the epoch and the
calibration, `test` is measured once at the end. Keep a speaker in one split.

**3. A profile**, from [`profiles/example.vulkan-armv7.de.json`](profiles/example.vulkan-armv7.de.json): the
target, the encoder flavor (`de` or `en`, exactly one), and the two inputs with **their licenses**.

```bash
./gradlew :blueprints:classification-moonshine-v2-head-iree:measure              -Pprofile=<yours>.json
./gradlew :blueprints:classification-moonshine-v2-head-iree:materializeCartridge -Pprofile=<yours>.json
```

`measure` writes `build/blueprint/quality-report.<flavor>.json`. Copy its `quality` object into your profile's
`measurements.quality` and add `measurements.performance` from a run on your device; the materializer never
copies numbers for you.

Prerequisites: JDK 21+, Git, and Docker for the IREE steps.

## One definition, three executions

The head is written once, in the SKaiNET DSL
([`model/ClassificationHead.kt`](src/commonMain/kotlin/sk/ainet/cartridge/classification/moonshine/head/model/ClassificationHead.kt)).
A custom module does the pooling; the rest is the layer DSL:

```kotlin
override fun onForward(input: Tensor<FP32, Float>, ctx: ExecutionContext): Tensor<FP32, Float> = context(ctx) {
    val (batch, count) = input.shape.dimensions
    val flat = input.reshape(Shape(batch * count, width))
    val padded = (flat.narrow(dim = 1, start = dim, length = 1) - 1f) * MASKED       // −1e9 on padded rows
    val scores = score.forward(flat, ctx) + ctx.ops.matmul(padded, ones)             // [b·t, heads]
    val weights = …softmax(dim = 1)…                                                 // per head, over the rows
    val weighted = rows.forward(flat, ctx) * ctx.ops.matmul(weights, owner)          // each head weighs its own features
    weighted.reshape(Shape(batch, count, features)).sum(dim = 1).relu()
}

MLP(
    MaskedAttentionPool(config.dim, config.heads, config.hidden / config.heads, ctx, random),
    Dropout(p = config.dropout, name = "dropout", random = random),
    sequential<FP32, Float>(ctx) {
        input(config.hidden)
        dense(config.classes, id = "logits") { weights { randn(std = 0.05f, random = random) }; bias { zeros() } }
    },
)
```

The same object is then used three ways. Nothing in the definition knows which.

| Execution | Context | Where |
|---|---|---|
| **Trained** | `cpu.forTraining()`: dropout on, the tape records for autograd | `TrainCli`, with the training DSL below |
| **Run eagerly** | `CpuExecutionContext()` | dev accuracy, calibration, the quality report, the parity reference |
| **Traced** | `RecordingExecutionContext.symbolic()` → `StableHloConverterFactory` | `ExportCli`: one static StableHLO function, weights folded in |

Training is the SKaiNET training DSL:

```kotlin
val runner = training<FP32, Float> {
    model { model }
    loss { CrossEntropyLoss() }
    optimizer { adam(lr = 0.001).apply { model.trainableParameters().forEach { addParameter(it) } } }
}
val loss = runner.step(ctx, rows, targets)
```

There is no Python anywhere in the recipe, and no second description of the model to keep in step.

## The recipe

| Step | Kind | What it does |
|---|---|---|
| `fetch` | fetch | The selected encoder's `config.json` and `model.safetensors`, digest-verified |
| `features` | export | Every recording through the frozen encoder, windowed exactly as a streaming recognizer windows it; rows cached in safetensors shards. Resumable |
| `train` | **train** | Fits the head on `train`; class-balanced sampling; keeps the epoch with the best `dev` top-1. Seeded |
| `calibrate` | **calibrate** | On `dev`: the temperature, then the accept and reject thresholds |
| `measure` | measure | The `test` split, once: the quality report |
| `export` | export | The fitted head, traced to StableHLO |
| `compile` | compile | IREE, for the profile's target |
| `build-runtime` | build-runtime | The generic module runner for the target ABI, from the released runtime |
| `pack`, `sign` | | The plugin's |

`train` and `calibrate` follow ADR-018: their data is declared, their seed is in `blueprint.json`, their outputs
are `derived_from` the dataset, and since trained weights are not byte-reproducible, the blueprint's
`verification` states a metric tolerance instead.

`features` is the slow step: about 20 times real time on a 12-core desktop with `-PfeatureWorkers=6`, so ten
hours of audio take about half an hour. Training takes minutes to about three quarters of an hour.

## What the cartridge is

```
artifacts/model/head.vmfb                   classify(rows[1, 256, 321]) -> logits[1, classes]
artifacts/weights/head.safetensors          the same weights, to run the head eagerly with SKaiNET
artifacts/other/label-set.json              labels in output order, reject_label
artifacts/calibration/calibration.json      temperature, score, thresholds.accept / .reject
artifacts/runtime/libskainet_iree_module.so the generic single-shot module runner
```

**Input.** The head takes what the encoder gives, described in the descriptor's `attributes.features`:

- rows of the named encoder at its pinned revision, taken *before* the recognizer's adapter (no positional
  table), 50 per second, 320 wide;
- computed in streaming windows of 64 frames that advance by 44, with 4 frames of lookahead;
- at most 256 rows (5.12 s); a longer utterance keeps its first 256;
- one extra column, the mask: 1 for a real row, 0 for padding. Padded rows are ignored exactly.

A recognizer that already runs this encoder can hand its rows to the head; the head costs one small extra call.
`PackDir.features.input(rows, count)` builds the input tensor.

**Output.** Raw logits. The decision is host arithmetic, the same on every backend:

```kotlin
val pack = PackDir("/path/to/pack")
when (val outcome = pack.decision().decide(logits)) {
    is Outcome.Accepted  -> act(outcome.label)        // score at or below thresholds.accept
    is Outcome.Undecided -> useAnotherPath()          // between the thresholds
    is Outcome.Rejected  -> refuse()                  // above thresholds.reject, or the reject class won
}
```

On Android the binding does the call for you, on the generic IREE module runner:

```kotlin
ClassificationHeadCartridge.open(pack).use { classifier ->
    val outcome = classifier.classify(rows, count)    // rows: [count, 320] from the encoder you already run
}
```

`Classifier(pack, runner)` is common code: another platform supplies a `HeadRunner` for the same function.

The score is one minus the top probability, `1 − max softmax(z / T)` (lower is more confident); the recipe's
`calibrate` step can fit the temperature-scaled energy instead (`"score": "energy"`). `thresholds.accept` is the
loosest score at which, on `dev`, at most `target_risk` (1 %) of the accepted inputs were wrong: a wrong label,
or an out-of-set input accepted. `thresholds.reject` keeps 95 % of the in-set inputs.

## Verification

- `./gradlew :blueprints:classification-moonshine-v2-head-iree:check` runs the unit tests: the head trains on
  masked rows and ignores padding, survives its weight file, exports to one static function; the decision, the
  metrics and the feature cache; and the blueprint's own rules (no data or weights in the tree, declared data and
  seed on the fitted steps, trained outputs derived from the dataset).
- `parityHost -Pprofile=…` compiles the head for the host and compares `iree-run-module` with the eager head on
  test rows. Measured: 8 test inputs, maximum absolute difference 3.8e-6.
- `test-top1` (`blueprint.json`): a re-materialization from the same inputs and seed reaches the reported test
  top-1 within 0.02.

## The German example: Speech-MASSIVE

[Speech-MASSIVE](https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE) has spoken German utterances with intent
labels. It is licensed **CC BY-NC-SA 4.0**: non-commercial, share-alike. A cartridge trained on it carries that
license (`MIT AND CC-BY-NC-SA-4.0`), so the example is for trying the recipe and for research, not for shipping.

The blueprint does not contain or pin the data as a source. A helper task, not a recipe step, turns the published
parquet files into a manifest and 16 kHz WAVs. It downloads nothing until you name the license:

```bash
./gradlew :blueprints:classification-moonshine-v2-head-iree:prepareSpeechMassive \
    -PdatasetDir=<dir> -PacceptDatasetLicense=CC-BY-NC-SA-4.0
```

It needs about 4.5 GB of downloads and 1.6 GB of WAVs (`-PdatasetOnly='train-00000|validation'` takes a tenth).
The files are pinned by revision and SHA-256 in [`samples/speech-massive-de.source.json`](samples/speech-massive-de.source.json).
The published `train` files become `train` and `dev` (every tenth speaker, whole, goes to `dev`); the published
`validation` files become `test`. Then point your profile's `dataset` input at `<dir>/dataset.json` with
`"license": "CC-BY-NC-SA-4.0"`.

With the example label set (18 classes plus `other`, three classes held out), flavor `de`, seed 20261113:

| | |
|---|---|
| Data | 8 676 train, 1 512 dev, 2 033 test recordings (after holding three classes out of train and dev) |
| Test top-1 (19 classes) | **0.845** |
| Macro F1 | 0.772 |
| Calibration error (ECE) | 0.024 |
| In-set vs out-of-set, AUROC | 0.913 (0.894 against the three classes never heard) |
| Accepted, at the recipe's 1 % target | 53 of 846 in-set inputs (6.3 %), 1 of 1 187 out-of-set inputs; 1 of the 54 was wrong (1.9 %) |
| Rejected | 1 051 of 1 187 out-of-set inputs, 114 of 846 in-set inputs |
| Time | features 36 min (10 workers), training 23 epochs in about three quarters of an hour |

How much is accepted depends on the risk you allow. The report's `risk_coverage` gives the trade, each threshold
fitted on `dev` and applied to `test`:

| Target risk (dev) | In-set inputs accepted | Wrong among accepted (test) |
|---|---|---|
| 1 % | 6.3 % | 1.9 % |
| 2 % | 13.0 % | 0.9 % |
| 5 % | 51.5 % | 6.4 % |
| 10 % | 64.7 % | 10.2 % |

Read these plainly. The classifier is decent for a head this small on a frozen recognizer encoder, on a hard
set: 18 everyday classes against everything else people say to an assistant. At a 1 % risk it acts on one input
in sixteen; at 5 % on half of them. The thresholds come from 1 512 dev recordings, so the risk met on test
wanders around the target, most at the strict end where few inputs decide it. A closed set of short, distinct
phrases and more dev data per class both move these numbers; the recipe's `target_risk` is yours to set.

These are what the authors measured on the host, as an expectation. Your cartridge reports your own numbers.

## Limits

- The head decides a class. It does not fill slots; open values (titles, names) need the transcript.
- 256 rows: 5.12 s of speech. Longer utterances are cut.
- The manifest's digest pins the list of recordings, not the audio bytes.
- The feature contract is strict: rows from another encoder, another revision, or taken after the adapter are
  not what the head was trained on.
- Quality depends on your data, above all on the out-of-set examples. A head that has heard few of them accepts
  little: the accept threshold is set by the risk you allow, not by a wish for coverage.

## Licensing

- This blueprint's code: MIT. The encoders: MIT.
- Your dataset and label set carry the licenses you state in the profile; the materializer computes the
  cartridge's effective license from them and records it in the manifest, per artifact.
- The example data adapter uses DuckDB (MIT) to read parquet. It is a separate compilation and never part of a
  cartridge or of the recipe.
