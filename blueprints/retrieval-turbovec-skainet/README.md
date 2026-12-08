# retrieval-turbovec-skainet

A frozen, search-only TurboQuant vector index served by SKaiNET's Kotlin port of turbovec
(`sk.ainet.core:skainet-index-turbovec`), behind the Cartridge Runtime ABI.

It is the twin of [`retrieval-turbovec-rust`](../retrieval-turbovec-rust): the pack layout, the index file and the
input and output encodings are the same, the runtime is different. For the same corpus the two recipes produce the
same index file, byte for byte, and both packs pass one golden query set.

**Status: spike.** The index module is not released; the build needs a snapshot in the local Maven repository.

## What is in the module

| Part | Where |
|---|---|
| Kotlin API: `TurbovecRetriever` (open an index image, search, encode the records) | `src/commonMain` (jvm, linuxX64) |
| Index builder, the `quantize` step: `BuildIndex <vectors.f32> <dim> <bits> <out.tvim>` | `src/jvmMain` |
| Recipe and example profiles | `blueprint.json`, `profiles/` |
| The ABI library, Kotlin/Native, linux-x86_64 | [`runtimes/turbovec-skainet`](../../runtimes/turbovec-skainet) |
| Golden query set and its checker | `samples/golden-queries.json`, `tools/golden.py` |

## Build

```sh
# once, in a SKaiNET checkout on the branch `feature/quantized-vector-index`: publish the KotlinMultiplatform, Jvm and LinuxX64
# publications of skainet-index-turbovec, skainet-lang-core and skainet-lang-ksp-annotations, for example
./gradlew -PVERSION_NAME=0.67.0-vector-index-SNAPSHOT -PsignAllPublications=false \
    :skainet-index:skainet-index-turbovec:publishLinuxX64PublicationToMavenLocal   # and so on

# here:
python3 blueprints/retrieval-turbovec-rust/tools/make_sample_corpus.py
./gradlew -PturbovecIndexVersion=0.67.0-vector-index-SNAPSHOT \
    :blueprints:retrieval-turbovec-skainet:materializeCartridge \
    -Pprofile=<your profile> -PsigningKeyFile=<ed25519 pem>
```

Without `-PturbovecIndexVersion` the module and its runtime are not part of the build.

Your profile is a copy of `profiles/example.cpu-x86-64.json` with `measurements` added; keep it out of the
repository. The measurements are part of the descriptor, and the runtime embeds the descriptor, so a new pack takes
two passes: materialize with `"measurements": {"performance": {"measured_on": "not measured: bootstrap pass"}}`, run
`../retrieval-turbovec-rust/tools/measure.py <pack> <corpus>`, put its output into the profile, materialize again.
What the authors measured is in `reference_measurements` of `blueprint.json`.

## The golden query set

```sh
python3 tools/golden.py check <pack_dir> samples/golden-queries.json
```

`tools/golden.py` drives a pack through the ABI only, so it works for either runtime. The set holds 64 Gaussian
queries against the sample corpus (5000 x 256, 4 bits) and the ten ids and scores the Rust pack returned for each.
A pack passes when it returns the same ids in the same order, scores within `1e-5 * max(1, |score|)`, and walks the
lifecycle with the expected status codes. `golden.py write` records a new set from a reference pack.

Measured on an Intel Core i7-9750H laptop (x86_64 Linux), 2026-12-08:

| | Rust pack | this pack |
|---|---|---|
| Golden check | 22 of 22 | 22 of 22 |
| Scores bit-identical to the golden scores | 640 of 640 | 39 of 640 (largest difference 3.4e-5) |
| Index file | `sha256:55db6a75...`, 1,014,996 bytes | the same file |
| Runtime library | 1.64 MB | 1.44 MB |
| One query, p50 / p95 | 0.118 ms / 0.157 ms | 0.711 ms / 0.772 ms |
| Recall@10 against exact cosine search | 0.792 | 0.792 |

The Kotlin/Native runtime runs the scalar scan kernel; the port has a SIMD kernel on the JVM only.

## What the recipe had to bend

- **`sources` needs at least one pinned file.** The runtime is built from Maven dependencies, which a blueprint
  cannot list as a source. The one file source is `cartridge_abi.h`, which the library is compiled against; the
  build fails if the fetched header differs from the checked-in copy.
- **The Kotlin dependencies are pinned by version only**, in `toolchain`, with no digest, and the index module is a
  local snapshot.
- Everything `retrieval-turbovec-rust` had to bend applies here too: `modality: sensor`, an invented output dtype,
  `top_k` and the dimension fixed per pack.
