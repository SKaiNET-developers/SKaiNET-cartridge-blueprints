# Changelog

Releases of this repository: the materializer plugin, the task-profile libraries and the blueprints.
A release is a version tag; from 0.2.2 it also publishes to
[Maven Central](https://central.sonatype.com/namespace/sk.ainet.cartridge). Dates are tag dates.
The cartridge specification has its own
[changelog](https://skainet-developers.github.io/SKaiNET-cartridge/).

## Unreleased

- `generator-qwen3-skainet` 0.1.0: Qwen3-0.6B (Q4_K_M GGUF, weights kept packed) in eager mode through `llm/v1`, for
  `jvm`, `android`, iOS, `macosArm64`, `wasmJs` and `js`. Beyond the profile it offers tokenization, completion without
  a chat template, and an inspector with the next-token distribution and each block's residual stream. Run with the
  model on the JVM only; the other targets compile.
- `profiles/llm-v1` also builds for `android`, `wasmJs` and `js`.
- `sk.ainet.cartridge.profiles:llm-v1` and `sk.ainet.cartridge:generator-qwen3-skainet` are published to Maven Central
  from the next release on.

## 0.6.0 (2026-12-24)

- SKaiNET core 0.70.0, SKaiNET-transformers 0.70.0, SKaiNET-audio 0.3.2 and SKaiNET-vision 0.1.2 for every blueprint
  that builds by default: the version catalog, the pins in the blueprints' build files and the `toolchain` entries of
  their recipes now name the same versions. Before, each blueprint pinned its own (core 0.61.0 to 0.68.0). The export
  tools move with them, so a pack materialized from now on is exported with the 0.70.0 exporters. The figures in the
  READMEs (parity, device runs) were measured with the older versions and were not repeated; each README names them
  in a "Last run with" row.
- Source changes for the two breaking core releases (0.69.0 and 0.70.0): `CpuExecutionContext` replaces
  `DirectCpuExecutionContext`; the training and export tools of `classification-moonshine-v2-head-iree` and the export
  tool of `detection-yolov8-iree` create their contexts with `cpu.forTraining()` and
  `RecordingExecutionContext.symbolic()`; `DataTensor` replaces `VoidOpsTensor`; the head's `onForward` computes inside
  `context(ctx) { }`. No public signature of a blueprint changes.
- `generator-lfm25-350m-skainet`, `generator-lfm25-350m-iree` and `runtimes/lfm2-jvm` are part of the default build.
  They were skipped unless a SKaiNET-transformers checkout or a local snapshot was given, because the LFM2 modules were
  unreleased; they now take SKaiNET-transformers 0.70.0 from Maven Central instead of `0.63.4-SNAPSHOT`.
- `generator-lfm25-350m-skainet`: the recipe's digest-pinned library closure is the one of the 0.70.0 build (SKaiNET
  core 0.70.0 with the added `skainet-io-iree-params`, Kotlin 2.5.0, kotlinx-io 0.9.3, kotlinx-serialization 1.13.0,
  kotlinx-benchmark 0.6.0). The four library sources lose the version in their names (`skainet-engine`, `jopt-simple`,
  `jvm-deps-apache2`, `jmh-core`): the blueprint schema allows no dot in a source name, so the recipe did not validate.
  No pack was materialized or measured with this closure.
- Kotlin 2.4.21 → 2.5.0 for the whole repository (version catalog and the blueprint plugin's build script). A
  Kotlin/Native compiler refuses a library written by a newer one, and SKaiNET-vision 0.1.0 and SKaiNET-audio 0.3.0
  are compiled with 2.5.0; libraries built with older Kotlin, such as SKaiNET core up to 0.68.0, are read as before.
  Consumers of the published blueprints and profiles need Kotlin 2.5.0 or newer from this release on.
- `detection-yolov8-iree`: letterbox, boxes and NMS come from SKaiNET-vision (`sk.ainet.vision:vision-media` 0.1.0,
  package `sk.ainet.vision.media`) instead of SKaiNET core's `skainet-data-media`, which leaves core after 0.68.0
  (SKaiNET #1747). The engine goes from 0.62.1 to 0.68.0, on which SKaiNET-vision is built. Breaking for users of
  the blueprint's Kotlin API: `BoundingBox` and `ScoredBox` in its signatures are now `sk.ainet.vision.media` types;
  the names and fields are unchanged.

## 0.5.0 (2026-12-10)

- New: `cartridge-host`, an included build with two libraries for the host side of a cartridge.
  `sk.ainet.cartridge:cartridge-pack` reads and verifies a pack (`PackVerifier`, `CanonicalJson`, `Digests`, the
  four spec schemas); it is the code `verifyCartridge` ran, moved out of the plugin, which now depends on it.
  `sk.ainet.cartridge:cartridge-host-jvm` loads a verified pack on the JVM and calls its runtime through the Runtime
  ABI with `java.lang.foreign` (Java 22 or newer, no JNI): `Cartridge.open(packDir, trustedKeys)` verifies, loads
  the runtime artifact, refuses another ABI major version or another embedded descriptor, runs `ctg_preflight` and
  `ctg_open`; `Session` has `infer`, `push`, `pull`, `flush` and `cancel`. Its tests call a cartridge written in C
  for them (all 16 functions). CI job `packs` runs `cartridge-host/retrieval-host-sample` on both turbovec packs
  and requires the answer of the C host. The release workflow publishes both libraries before the plugin, and
  now runs on JDK 25. Breaking for build scripts: `CanonicalJson`, `Digests`, `SpecSchema` and `PackVerifier` moved
  from `sk.ainet.cartridge.blueprint.core` to `sk.ainet.cartridge.pack`; `PackVerifier` throws `PackException`.
  New how-to "Load a pack from the JVM" and explanation "What a pack holds and how a host uses it" (two diagrams,
  the order of calls, several instances, and the lifecycle questions the spec leaves open).
- `retrieval-turbovec-rust` and `retrieval-turbovec-skainet`: the `io` shapes of the descriptor leave the vector
  size and the neighbours per query open; `attributes.embedding_dimensions` and `attributes.top_k` state them.
  A profile may set `attributes` and may not change `io`, so this is what lets a materialization choose them.
  `tools/end_to_end.py --corpus <vectors.f32> --corpus-license <SPDX> [--dim N] [--top-k N]` builds, measures, signs
  and checks a pack from your own vectors. Both `blueprint.json` digests change.

- Plugin: new task `verifyCartridge` and `PackVerifier`, the check the spec asks of a host before it loads a pack:
  manifest and descriptor against their schemas, `descriptor_digest`, the size and digest of every artifact, no file
  the manifest does not list, and a signature by a trusted key (`-PtrustedKeys=<keyid>=<public key PEM>`, or
  `blueprint { trustedKey(...) }`). It checks the pack of the build, or any pack with `-PpackDir=<dir>`.
  `blueprint.packDir` is the directory `materializeCartridge` writes.
- `retrieval-turbovec-rust` and `retrieval-turbovec-skainet` are complete end to end. Both recipes declare their
  `verification` checks and have them as tasks (`verifyCartridge`, `abiConformance`, `goldenCheck`,
  `checkCartridge`); `tools/end_to_end.py` runs corpus, bootstrap pack, measurement, final pack and the checks;
  `tools/host_example.c` is a host in C. CI job `packs` runs all of it for both runtimes on every change: the first
  packs this repository materializes, signs, verifies and loads in CI. `tools/golden.py` gained `conform` (the ABI
  checks alone) and a check that the runtime library exports the 16 ABI functions and no other symbol. New how-to:
  "Build, verify and call a pack end to end". Both `blueprint.json` digests change. Found by the CI job: on a CPU with
  AVX-512 VNNI and VBMI the Rust engine uses another kernel and returns other scores from the same index file (up to
  2.0 apart at values around 250; 604 of 640 golden ids). `goldenCheck` selects the classic scan with
  `TURBOVEC_NO_VECTOR_MAJOR=1` and prints the difference on the machine's default kernel.

- Plugin: `blueprintValidate` and `blueprintValidateExamples` now check `descriptor_template` against the descriptor
  schema, for every target and, where a flavor is the pack, every flavor. A value the descriptor schema rejects used
  to show only when a descriptor was resolved with a measured profile (#56). The check found one:
  `generator-smollm2-skainet` and `generator-llama32-1b-skainet` declared `io.mode` `stream`; the schema's value is
  `streaming`. Both recipes are corrected, so their `blueprint.json` digests change.
- Plugin: `blueprint { toolUsed("<tool>", <version>) }` reports the version of a `toolchain` entry a step actually ran.
  The manifest's provenance records it, and `materializeCartridge` warns when it is not the pinned one. A tool
  nobody reports is recorded with its pinned version, as before (#57).
- Plugin: new task `blueprintResolveDescriptor` and `blueprint.resolvedDescriptorFile` / `resolvedDescriptorDir`: the
  descriptor `materializeCartridge` will write, for a native runtime to embed. It runs the code the materializer
  runs. The three build scripts that each had their own copy use it; the copy in `generator-lfm25-350m-torq` left
  input licenses out of the effective license (#58).
- `runtimes/lfm2-torq` gates its own tasks and its blueprint's descriptor task only; it used to enable and disable
  tasks of the same names in other projects (#59).
- New, as a spike: `retrieval-turbovec-rust` and `retrieval-turbovec-skainet`, two blueprints for one pack: a frozen
  TurboQuant vector index behind the Runtime ABI, queries in, top-k ids and scores out. The first runtime is the
  upstream Rust library turbovec with a glue crate (`runtimes/turbovec-rust`), the first blueprint here whose
  runtime is not Kotlin. The second is SKaiNET's Kotlin port as a Kotlin/Native library
  (`runtimes/turbovec-skainet`). For the same corpus both recipes write the same index file, and both packs pass
  one golden query set (`tools/golden.py`). The Rust blueprint breaks the house rules on purpose and lists how; the
  Kotlin one uses `skainet-index-turbovec` 0.68.0.
- `generator-smollm2-skainet` 0.2.0: built against skainet-transformers and SKaiNET 0.67.0 (from 0.57.1 and
  0.57.0). The golden transcript is now "The capital of France is Paris.", token for token what Hugging Face
  transformers decodes. The old golden, "The capital of France", was the output of a RoPE pairing bug in the
  safetensors path of skainet-transformers (SKaiNET-transformers #483, fixed in 0.67.0). Every decode of this
  cartridge changes, so a cartridge materialized from 0.1.0 does not behave like one from 0.2.0. The cartridge
  no longer pins the RoPE base by hand; the config parser reads `rope_theta` now.
- `asr-moonshine-v2-streaming-iree`, `asr-whisper-iree`, `generator-lfm25-350m-torq` and
  `generator-llama32-1b-skainet` state their `verification` entries: the checks their READMEs already describe,
  and the ones still pending, marked as such. No artifact changes.
- `generator-llama32-1b-skainet`: `profiles/example.jvm.json` no longer ships a `license_acceptance` record. The
  license gate matches `source` and `license` only, so the placeholder let the example profile download the
  weights without anyone accepting the Llama 3.2 Community License. The README shows the record to add to your
  own profile.
- `embedding-leaf-skainet`, `generator-llama32-1b-skainet` and `generator-smollm2-skainet` have a
  `BlueprintBoundaryTest`, like the other blueprints. The sources of `embedding-leaf-skainet` and
  `generator-smollm2-skainet` state their `license_url` (the model card at the pinned revision).
- Plugin: the new task `blueprintValidateExamples` validates `blueprint.json` and every `profiles/example*.json`
  of a blueprint, and reports all profiles that fail. `check` depends on it, so `./gradlew build` fails on an
  example profile that no longer fits the profile schema or its blueprint. `blueprint { exampleProfiles }`
  changes which files count. Two example profiles had lacked `spec_version` and `kind` without any build
  noticing.

## 0.4.0 (2026-12-03)

Cartridge spec v0.6.

- Plugin: writes and validates descriptors of spec v0.6. A materialization profile states measurement
  entries per task profile and condition (`measurements.entries`); `performance` and `quality` are
  derived from the baseline entry (ADR-020).
- Plugin: checks the measurement rules a schema cannot express: one entry per task profile and
  condition, no KPI both measured and listed as unmeasured, every entry's task profile among
  `capabilities`, `performance` and `quality` equal to the baseline entry.
- Plugin: bundles the `asr/v1` KPI profile of the spec.
- `asr-moonshine-v2-streaming-iree` states the capability `asr/v1`.

A profile that writes a `performance` or `quality` field differently from its baseline entry is now
refused. Profiles without measurement entries are not affected.

## 0.3.0 (2026-12-02)

Cartridge spec v0.5. First release of the plugin on Maven Central
(`sk.ainet.cartridge:blueprint-gradle-plugin`, plugin id `sk.ainet.cartridge.blueprint`).

- Plugin: writes and validates descriptors of spec v0.5 (`measured_with`, quality with a named metric).
- Plugin: step kinds `train` and `calibrate`, `blueprint.inputFile(name)`.
- Plugin: `torq-bf16` rewrite step and the `torq` compile backend.
- New blueprints: `classification-moonshine-v2-head-iree`, `generator-lfm25-350m-torq`,
  `generator-lfm25-350m-skainet`, `generator-lfm25-350m-iree`, `generator-llama32-1b-skainet`.
- `asr-moonshine-v2-streaming-iree`: `torq-sl26xx` targets (encoder, frontend and decoder on the NPU),
  `data_tiling` parameter, TOSA route for NPU graphs.
- `detection-yolov8-demo`, a smoke app for the YOLOv8 blueprint.
- CI: a release runs only on a semver tag; Actions pinned to commit SHAs; the dry run publishes
  unsigned to Maven Local and reads no release secret.

## 0.2.2 (2026-10-23)

First release on Maven Central: `sk.ainet.cartridge.profiles:yolo-v1` and
`sk.ainet.cartridge:detection-yolov8-iree`. The content is that of 0.2.0.

## 0.2.1 (2026-10-23)

Publish configuration only. Not on Maven Central.

## 0.2.0 (2026-10-23)

Not on Maven Central; 0.2.2 is the published release of this content.

- New task profiles: `yolo/v1`, `embedding/v1`, `llm/v1`.
- New blueprints: `detection-yolov8-iree`, `asr-whisper-iree` (en and de), `nlu-qwen-iree`,
  `embedding-leaf-skainet`, `generator-smollm2-skainet`.
- `nlu-functiongemma-270m-iree`: `vulkan-arm64` and `cpu-arm64` targets.
- `cpu-sl26xx` targets for Moonshine and FunctionGemma, with the convert steps `conv1d-im2col`,
  `int8-weights` and `int8-parameters`.
- `asr-moonshine-v2-streaming-iree`: incremental frontend (`frontend_step.vmfb`).
- Plugin: descriptor schema with ADR-016 (quality names its metric); a lone flavor without a base
  model describes the pack itself.

## 0.1.0 (2026-09-22)

First tag. Not on Maven Central.

- The materializer plugin `sk.ainet.cartridge.blueprint`: validate, fetch, pack, sign.
- Blueprints `nlu-functiongemma-270m-iree` and `asr-moonshine-v2-streaming-iree` (en and de).
