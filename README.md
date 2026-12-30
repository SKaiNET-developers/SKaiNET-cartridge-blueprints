# SKaiNET cartridge blueprints

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Maven Central](https://img.shields.io/maven-central/v/sk.ainet.cartridge/detection-yolov8-iree.svg)](https://central.sonatype.com/artifact/sk.ainet.cartridge/detection-yolov8-iree)
[![REUSE status](https://api.reuse.software/badge/github.com/SKaiNET-developers/SKaiNET-cartridge-blueprints)](https://api.reuse.software/info/github.com/SKaiNET-developers/SKaiNET-cartridge-blueprints)

Open-source **blueprints** for [SKaiNET cartridges](https://github.com/SKaiNET-developers/SKaiNET-cartridge),
and the reference **materializer** that turns a blueprint into a cartridge.

A *cartridge* is a self-contained package that runs one model on one target: native runtime, model
artifacts, capability descriptor, signed manifest. A **blueprint** is everything needed to build one —
API and runtime *source*, a descriptor template and a machine-readable recipe — **without** the model
weights and without compiled binaries. Turning a blueprint into a cartridge is *materialization*:

![Blueprint to cartridge: source, blueprint, materialize, cartridge, on device](docs/modules/ROOT/images/blueprint-to-cartridge.png)

*The whole path at a glance; [From blueprint to cartridge](docs/modules/ROOT/pages/explanation/blueprint-to-cartridge.adoc) explains each stage.*

The materialization, step by step:

```mermaid
flowchart LR
    blueprint["blueprint<br/>recipe + source"]
    profile["your profile<br/>target, measurements,<br/>license acceptance"]
    subgraph materialize ["./gradlew materializeCartridge — on your machine"]
        direction LR
        fetch["fetch<br/>weights, pinned by<br/>revision + SHA-256"]
        convert["convert<br/>Kotlin"]
        quantize["quantize<br/>Kotlin"]
        export["export<br/>StableHLO"]
        compile["compile<br/>IREE tools"]
        pack["pack + sign<br/>descriptor + manifest"]
    end
    cartridge["cartridge<br/>graphs + params<br/>+ native runtime"]
    blueprint --> fetch
    profile -- "license gate: terms are YOURS to accept,<br/>never accepted for you" --> fetch
    fetch --> convert --> quantize --> export --> compile --> pack --> cartridge
```

Normative text: [Blueprints](https://skainet-developers.github.io/SKaiNET-cartridge/skainet-cartridge/blueprints.html)
(cartridge spec v0.6, SKEEP-007). This repository never contains weights, `.vmfb`, `.irpa` or native libraries.

## What is here

| Path | Content | Status |
|---|---|---|
| [`blueprint-gradle-plugin/`](blueprint-gradle-plugin/) | Gradle plugin `sk.ainet.cartridge.blueprint` — the materializer | core working, see below |
| [`cartridge-host/`](cartridge-host/) | The host side, two libraries: `cartridge-pack` reads and verifies a pack (the plugin's `verifyCartridge` uses it); `cartridge-host-jvm` loads a verified pack on the JVM and calls its runtime through the Runtime ABI (Java 22+, `java.lang.foreign`). [How-to](docs/modules/ROOT/pages/how-to/load-a-pack-from-the-jvm.adoc), [what a pack holds and how a host uses it](docs/modules/ROOT/pages/explanation/pack-anatomy-and-lifecycle.adoc) | loads both turbovec packs in CI, same answers as the C host; x86_64 Linux only; streaming calls tested against a C test cartridge, no real streaming pack yet |
| [`blueprints/nlu-functiongemma-270m-iree/`](blueprints/nlu-functiongemma-270m-iree/) | Function-calling NLU, FunctionGemma 270M — Kotlin Multiplatform API (runtime binding: Android), recipe, step-by-step guide (weights: Gemma Terms of Use, acceptance required) | recipe verified step by step; end-to-end materialization needs your license acceptance |
| [`blueprints/asr-moonshine-v2-streaming-iree/`](blueprints/asr-moonshine-v2-streaming-iree/) | Streaming speech-to-text, Moonshine v2 tiny en + de — Kotlin Multiplatform API (runtime binding: Android), recipe, step-by-step guide (weights: MIT) | German flavor materialized end to end, signed, verified on a device against the previous build |
| [`blueprints/nlu-qwen-iree/`](blueprints/nlu-qwen-iree/) | Function-calling NLU, Qwen instruct models, one flavor per checkpoint (today: Qwen3-0.6B) — Kotlin Multiplatform API (runtime binding: Android), recipe, step-by-step guide (weights: Apache-2.0) | recipe runs on the host; compiled graphs match llama.cpp token for token on host IREE; not yet run on a device |
| [`blueprints/detection-yolov8-iree/`](blueprints/detection-yolov8-iree/) | Single-shot object detection, YOLOv8n (COCO, 80 classes) — Kotlin Multiplatform API implementing the `yolo/v1` task profile, the YOLOv8 graph in the SKaiNET DSL, recipe (weights: AGPL-3.0, `restricted`) | materialized end to end, signed; verified on a device (Pixel 8a, Vulkan, 320/640); consumer library on Maven Central |
| [`blueprints/classification-moonshine-v2-head-iree/`](blueprints/classification-moonshine-v2-head-iree/) | A classification head on a frozen Moonshine v2 encoder (spoken intents and the like), **trained by the recipe** on your label set and recordings, calibrated to accept, defer or refuse — the head in the SKaiNET DSL, trained with the training DSL, recipe with `train` / `calibrate` steps (encoder: MIT; your data's license applies) | materialized end to end on the host from the German example; compiled module matches the eager head; not yet run on a device |
| [`blueprints/asr-whisper-iree/`](blueprints/asr-whisper-iree/) | Speech-to-text for short utterances, Whisper tiny en + de (encoder, prefill and step graphs) — Kotlin Multiplatform API (runtime binding: Android), recipe, step-by-step guide (weights: Apache-2.0) | the runtime reproduces the reference tokens on an arm32 Android device (3.05 s for a 4 s clip, encoder on a Mali GPU) |
| [`blueprints/embedding-leaf-skainet/`](blueprints/embedding-leaf-skainet/) | Text embedding, MongoDB mdbr-leaf-ir (768-d) in eager mode on SKaiNET-transformers' BERT path, implementing the `embedding/v1` task profile (weights: Apache-2.0) | golden vectors committed and checked in tests; eager, no compile step |
| [`blueprints/generator-smollm2-skainet/`](blueprints/generator-smollm2-skainet/) | Text generation, SmolLM2-135M-Instruct in eager mode, the first `llm/v1` implementation; JVM and all Apple targets (weights: Apache-2.0) | greedy golden transcript committed and checked in tests |
| [`blueprints/generator-llama32-1b-skainet/`](blueprints/generator-llama32-1b-skainet/) | Text generation, Llama-3.2-1B-Instruct from a Q4_K_M GGUF in eager mode, `llm/v1` (weights: Llama 3.2 Community License, acceptance required) | smoke test of a real greedy decode and the `llm/v1` event contract; golden transcript not yet committed |
| [`blueprints/generator-qwen3-skainet/`](blueprints/generator-qwen3-skainet/) | Qwen3-0.6B (Q4_K_M, weights kept packed) eager generation through `llm/v1`, plus tokenizer, raw completion and a residual-stream inspector — Kotlin Multiplatform API for `jvm`, `android`, iOS, `macosArm64`, `wasmJs` and `js` | verified on the JVM against the pinned GGUF; other targets compile, not run on a device or in a browser |
| [`blueprints/generator-lfm25-350m-skainet/`](blueprints/generator-lfm25-350m-skainet/) | LFM2.5-350M eager CPU generation through existing `llm/v1` and shared POSIX/JVM runtime | Source recipe; each rebuilt artifact closure requires fresh CPU measurement and final materialization validation; unsigned evaluation only |
| [`blueprints/generator-lfm25-350m-iree/`](blueprints/generator-lfm25-350m-iree/) | Complete cached LFM2.5-350M StableHLO/IREE Vulkan generation at context64, with the same shared profile/runtime | Source pipeline and provisional staging; complete GPU target qualification pending, materialization fails closed |
| [`blueprints/generator-lfm25-350m-torq/`](blueprints/generator-lfm25-350m-torq/) | Text generation, LFM2.5-350M, one decode step per call on the Synaptics Torq NPU (Q8_0 projections and Q4_0 head as block-quant matmuls, bf16, one dispatch) — Kotlin Multiplatform API for the host side of the step (JVM, Linux), recipe (weights: LFM Open License v1.0, acceptance required) | step compiled and run on an SL2610 (533 ms per step, top-1 equal to FP32); end-to-end materialization needs your license acceptance |
| [`blueprints/retrieval-turbovec-rust/`](blueprints/retrieval-turbovec-rust/) | Vector retrieval over a frozen TurboQuant index, served by the upstream Rust library turbovec behind the Runtime ABI; no Kotlin and no SKaiNET in the runtime (glue crate: [`runtimes/turbovec-rust/`](runtimes/turbovec-rust/); turbovec: MIT) | spike: materialized end to end and signed on linux-x86_64 with a synthetic corpus; breaks the house rules on purpose, see its README |
| [`blueprints/retrieval-turbovec-skainet/`](blueprints/retrieval-turbovec-skainet/) | The same pack on SKaiNET's Kotlin port of turbovec, as a Kotlin/Native runtime ([`runtimes/turbovec-skainet/`](runtimes/turbovec-skainet/)); serves the same index file | spike: both packs pass one golden query set |
| [`profiles/yolo-v1/`](profiles/yolo-v1/) | The `yolo/v1` task-profile contract (copy of the spec's normative types until they are published) | working, on Maven Central |
| [`docs/`](docs/modules/ROOT/pages/) | Antora docs: [from blueprint to cartridge](docs/modules/ROOT/pages/explanation/blueprint-to-cartridge.adoc) (explanation), [add a new model as a blueprint](docs/modules/ROOT/pages/how-to/add-model.adoc) (how-to) | written; model-specific guides planned |

Two libraries and the materializer plugin are published to
[Maven Central](https://central.sonatype.com/namespace/sk.ainet.cartridge) — code only: packs are
materialized locally from the blueprint, weights never ship:

```kotlin
implementation("sk.ainet.cartridge.profiles:yolo-v1:0.6.0")      // the yolo/v1 contract alone
implementation("sk.ainet.cartridge:detection-yolov8-iree:0.6.0") // the blueprint's consumer library
```

## The materializer

From 0.3.0 the plugin is on Maven Central (`sk.ainet.cartridge:blueprint-gradle-plugin`). A build
outside this repository applies it by version, with `mavenCentral()` in `pluginManagement`:

```kotlin
// settings.gradle.kts
pluginManagement {
    repositories {
        mavenCentral()
        gradlePluginPortal()
    }
}

// build.gradle.kts
plugins { id("sk.ainet.cartridge.blueprint") version "0.6.0" }
```

Releases 0.4.0 to 0.6.0 write and validate descriptors of cartridge spec v0.6 (measurement entries per task,
ADR-020); release 0.3.0 is the one for spec v0.5. Inside this repository the blueprint modules use the
plugin from source:

```kotlin
plugins { id("sk.ainet.cartridge.blueprint") }

blueprint {
    // What the model-specific build tasks produced, under the names blueprint.json uses.
    product("graphs-vmfb", compileGraphs.flatMap { it.outputDir })
    product("runtime-so", buildRuntime.flatMap { it.library })
    // Optional: the version of a toolchain entry a step really ran; provenance records it instead of the pinned one.
    toolUsed("iree-compile", ireeVersion)   // a String or a Provider<String>
}
```

```
./gradlew blueprintValidate                                   # blueprint.json (+ profile) against the spec schemas
./gradlew blueprintValidateExamples                           # blueprint.json and every profiles/example*.json; part of check
./gradlew blueprintFetch       -Pprofile=profiles/mine.json   # license gate, then download + verify every digest
./gradlew blueprintResolveDescriptor -Pprofile=profiles/mine.json   # the descriptor the pack will get, for a native runtime to embed
./gradlew materializeCartridge -Pprofile=profiles/mine.json   # descriptor, effective license, pack_dir, manifest, signature
./gradlew verifyCartridge -PpackDir=<pack> -PtrustedKeys=<keyid>=<key.pub>   # the host's check before loading: digests, no unlisted file, signature
```

`verifyCartridge` without `-PpackDir` checks the pack this build materializes. `blueprint.packDir` gives a build
script that pack's directory, for a step that runs against it.

What it does today, each covered by tests:

- validates `blueprint.json` and the profile against the spec's JSON Schemas (bundled at a recorded spec commit);
- **stops before any download** when a source is `acceptance-required` and the profile records no acceptance — it
  never accepts a license for you;
- fetches `hf://`, `https://` and `file:` sources (or a profile's mirror) **with SKaiNET's own
  [`skainet-data-source`](https://github.com/SKaiNET-developers/SKaiNET/tree/develop/skainet-data/skainet-data-source)**:
  SHA-256 verified while streaming and before anything enters the cache, one shared cache per machine
  (`~/.cache/skainet/data`), `./gradlew --offline` served from that cache, and `HF_TOKEN` /
  `HUGGING_FACE_HUB_TOKEN` attached to hub requests only — not forwarded along the hub's CDN redirect
  (pinned by a test). Plain `http://` is refused;
- resolves the descriptor from the template — `performance`/`quality` must come from the profile's *measurements*,
  never from a blueprint's reference numbers;
- for a task with a KPI profile (`asr/v1`), copies the profile's measurement entries into the descriptor, derives
  `performance`/`quality` from the baseline entry, and refuses what the spec's schema cannot catch: two entries
  for one condition, a KPI both measured and unmeasured, an entry for a task profile the descriptor does not
  list, a hand-written number that disagrees with the entry (`MeasurementRules`, usable on any descriptor);
- computes the effective license from what each artifact is `derived_from`;
- writes the `pack_dir` (`descriptor.json`, `manifest.json`, `artifacts/<role>/…`) with `provenance.blueprint` and
  `provenance.materialization`;
- signs with Ed25519 exactly as the spec's `sign_manifest.py` does — a manifest produced here verifies with the
  spec's `verify_manifest.py`;
- verifies a finished pack the way the spec asks of a host (`PackVerifier`, task `verifyCartridge`): both documents
  against their schemas, `descriptor_digest`, the size and digest of every artifact, no file the manifest does not
  list, and a signature by a key the caller trusts. It reads files only and reports every problem it finds. It does
  not run a blueprint's `verification` entries; those are tasks of each blueprint module.

The steps in between — convert, quantize, export, compile, build-runtime, measure — are model- and
backend-specific. They are ordinary Gradle tasks in each blueprint module; the plugin sees their results as
named *products*.

Reusable step tasks the plugin offers to blueprint modules: `HostGatherTask` (move a decoder's token-embedding
lookup to the host; a text rewrite of the exported StableHLO, byte-identical to the rewrite it replaces),
`IreeCompileTask` and `IreeConvertParametersTask` (IREE tools, StableHLO → IREE, in the pinned container image),
`blueprint.sourceFile(source, path)` (a fetched, verified file as a task input) and `blueprint.target` (the
profile's target and its params).

The signing key is read from the environment variable the profile's `signing.key_ref` names, or from
`-PsigningKeyFile=<pem>` (unencrypted PKCS#8, `openssl genpkey -algorithm ed25519`). It is never in a profile.

## Build

```
./gradlew build                        # builds the plugin and the blueprint modules, and runs their tests
./gradlew -p blueprint-gradle-plugin check   # the plugin's unit tests and TestKit functional tests
./gradlew -p cartridge-host check      # the host libraries; needs a C compiler and JDK 22 or newer for the test cartridge
```

JDK 21 or newer. `BLUEPRINT_NETWORK_TESTS=1 ./gradlew build` additionally runs real `hf://` downloads of two small,
MIT-licensed, pinned files (off by default, so the build works offline).

## License

Code and recipes: MIT, see [`LICENSE`](LICENSE). Model weights are not part of this repository and keep their
publishers' licenses — each blueprint states them per source, with a link.
