package sk.ainet.cartridge.generator.qwen3

import sk.ainet.exec.wasm.WasmSimd

// The browser has no file system; a web host opens the cartridge from a RandomAccessSource.
internal actual fun fileSize(path: String): Long? = null

internal actual suspend fun installKernelPacks() {
    if (WasmSimd.isInstalled) return
    try {
        WasmSimd.install()
    } catch (e: Throwable) {
        // The scalar kernels stay in place: the cartridge still works, only slower.
        println("[generator-qwen3-skainet] SIMD128 sidecar unavailable: ${e.message ?: e::class.simpleName}")
    }
}

internal actual fun envVar(name: String): String? = null

internal actual fun homeDir(): String? = null
