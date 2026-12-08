# turbovec-rust runtime

The Cartridge Runtime ABI 0.1 over a frozen [turbovec](https://github.com/RyanCodrai/turbovec) index, in Rust:
the glue crate of the [`retrieval-turbovec-rust`](../../blueprints/retrieval-turbovec-rust) blueprint. Its Kotlin
counterpart is [`runtimes/turbovec-skainet`](../turbovec-skainet).

- `src/lib.rs`: a `cdylib` that exports the 16 `ctg_*` functions and nothing else. `ctg_open` loads
  `artifacts/other/index.tvim`; `ctg_infer` takes `nq x dim` little-endian float32 and returns `nq x top_k`
  records of 12 bytes (id u64, score f32).
- `src/bin/build_index.rs`: the blueprint's `quantize` step, raw float32 rows in, index file out.
- `build.rs`: embeds the descriptor named by `CTG_DESCRIPTOR` (the one the materializer resolved), or the crate's
  own sample `descriptor.json`.
- `tests/smoke.py`, `tests/abi_check.c`: a ctypes smoke test and a compile check against `cartridge_abi.h`.

The crate is not a Gradle project. It depends on the turbovec crate by the relative path `../turbovec`, so it
builds only beside the upstream source: the blueprint's `unpackSource` task copies it into the unpacked, pinned
archive, and `buildRuntime` runs `cargo build --release --locked` there. `Cargo.lock` pins 40 crates from crates.io.
