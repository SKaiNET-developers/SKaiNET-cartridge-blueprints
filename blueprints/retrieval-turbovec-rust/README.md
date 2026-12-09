# retrieval-turbovec-rust

Status: **spike**. A frozen, search-only TurboQuant vector index, served by the upstream Rust
[turbovec](https://github.com/RyanCodrai/turbovec) crate behind the Cartridge Runtime ABI 0.1.
It exists to test the cartridge spec against a runtime that is neither Kotlin nor SKaiNET.

One `ctg_infer` call takes `nq x 256` float32 query embeddings and returns `nq x 10` records
(`id` u64, `score` f32, little-endian), best first.

## What this module is not

It breaks the house rules in `docs/modules/ROOT/pages/how-to/add-model.adoc` on purpose:

* The model does not run in SKaiNET. There is no Kotlin API, no `src/commonMain`, no task profile.
* The glue crate (`turbovec-cartridge`: the `ctg_*` exports and `build_index`) is Rust code in
  this repository, in [`runtimes/turbovec-rust`](../../runtimes/turbovec-rust). The manifest
  still says the runtime derives from upstream turbovec only.
* 40 crates come from crates.io during `buildRuntime`, pinned by the glue crate's `Cargo.lock`
  and not listed under `sources`.
* `modality` is `sensor` because the enum has no value for a vector input.

## Build

Needs cargo 1.96.1 (the build fails on any other version), Python 3 with numpy for the tools.

Everything below in one command, with a throwaway key, for this blueprint and its twin:
`python3 tools/end_to_end.py`. CI runs it on every change (job `packs`). The how-to
"Build, verify and call a pack end to end" in `docs/` walks through it, and `tools/host_example.c`
is a host in C.

By hand:

```
python3 tools/make_sample_corpus.py          # build/sample/corpus.f32, 5000 x 256, synthetic
./gradlew :blueprints:retrieval-turbovec-rust:materializeCartridge \
    -Pprofile=<your profile> -PsigningKeyFile=<ed25519 pem>
python3 tools/measure.py build/cartridge/retrieval-turbovec-rust-cpu-x86-64 build/sample/corpus.f32
```

Your profile is a copy of `profiles/example.cpu-x86-64.json` with `measurements` added (next
section). Keep it out of the repository, for example under `build/`; `inputs.corpus.path` is
relative to the profile file.

Steps: `blueprintFetch` (source archive, SHA-256 verified) → `blueprintResolveDescriptor` → `unpackSource`
→ `buildRuntime` (cargo, with the resolved descriptor embedded) → `buildIndex` → pack → sign.

## Checks on the pack

The `verification` entries of `blueprint.json`, as tasks (each takes the `-Pprofile` the pack was built with):

- `verifyCartridge -PtrustedKeys=<keyid>=<key.pub>`: the host's check before loading. Schemas, the size and digest
  of every artifact, no unlisted file, a signature by a trusted key.
- `abiConformance`: the pack through the Runtime ABI. The library exports the 16 `ctg_*` functions and nothing
  else, embeds the pack's descriptor, and returns the specified status codes. For a pack of any corpus.
- `goldenCheck`: `abiConformance` plus the golden query set, for a pack built from the sample corpus.
- `checkCartridge`: `verifyCartridge` and `goldenCheck`.

The golden answers are those of the engine's classic scan, which `goldenCheck` selects with
`TURBOVEC_NO_VECTOR_MAJOR=1`. On a CPU with AVX-512 VNNI and VBMI the engine by default uses an integer kernel whose
scores differ (in CI: up to 2.0 at values around 250, and 604 of 640 golden ids returned); the check prints that
difference and does not fail on it. See the how-to.

The checker and the golden set are shared with the twin: `../retrieval-turbovec-skainet/tools/golden.py`.

## Measuring takes two passes

The runtime embeds the descriptor, and the descriptor carries `performance`, which has to be
measured on the built runtime. So:

1. Materialize with a profile whose `measurements` is
   `{"performance": {"measured_on": "not measured: bootstrap pass"}}`.
2. Run `tools/measure.py` on the pack.
3. Put its output into the profile as `measurements` and materialize again.

The example profile carries no measurements. What the authors measured, on one laptop and the
synthetic corpus, is in `reference_measurements` of `blueprint.json`; it is an expectation and is
never copied into a descriptor.

## Licensing

Blueprint content: MIT. turbovec: MIT. The effective license of a pack also includes the license
the profile states for the corpus.
