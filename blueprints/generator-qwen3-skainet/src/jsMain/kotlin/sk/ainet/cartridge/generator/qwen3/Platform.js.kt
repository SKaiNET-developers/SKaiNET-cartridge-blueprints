package sk.ainet.cartridge.generator.qwen3

// The browser has no file system; a web host opens the cartridge from a RandomAccessSource.
internal actual fun fileSize(path: String): Long? = null

// No native kernel backend exists for Kotlin/JS; the scalar kernels stay in place.
internal actual suspend fun installKernelPacks() {}

internal actual fun envVar(name: String): String? = null

internal actual fun homeDir(): String? = null
