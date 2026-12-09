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
