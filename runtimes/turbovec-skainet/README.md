# turbovec-skainet runtime

`libturbovec_skainet_cartridge.so`: the Cartridge Runtime ABI 0.1 for the
[`retrieval-turbovec-skainet`](../../blueprints/retrieval-turbovec-skainet) blueprint, as a Kotlin/Native shared
library for linux-x86_64. It is the Kotlin counterpart of the Rust crate `turbovec-cartridge`: same pack layout, same
encodings, same status code for the same mistake.

- `src/linuxX64Main/.../CartridgeAbi.kt`: the 16 `ctg_*` functions over the blueprint's `TurbovecRetriever`.
- `src/nativeInterop/cinterop/cartridge_abi.def`: the ABI's types, from the pinned header in
  `runtimes/lfm2-torq/native/include`.
- `src/nativeInterop/exports.map`: the library exports the 16 `ctg_*` functions only. Without it a Kotlin/Native
  shared library also exports about 900 runtime symbols.
- `generateDescriptorSource`: the pack's `descriptor.json` becomes a string constant, returned by
  `ctg_descriptor_json`. The blueprint supplies the file; a plain `build` embeds `{}`.

The module is part of the build only with `-PturbovecIndexVersion=<version>` (see `settings.gradle.kts`). The library
is linked by the blueprint's `materializeCartridge`, or by name: `linkCartridgeReleaseSharedLinuxX64`.

Limits: the scan is scalar; the library links glibc's `libcrypt`,
`libresolv`, `libutil` and `librt`, which Kotlin/Native adds by default.
