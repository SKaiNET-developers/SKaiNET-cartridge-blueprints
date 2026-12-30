package sk.ainet.cartridge.generator.qwen3

import java.io.File

internal actual fun fileSize(path: String): Long? =
    File(path).takeIf { it.isFile }?.length()

// Nothing to install by hand: skainet-backend-jni-cpu registers its NEON kernels and its
// mapped-weight kernel pack through ServiceLoader, and the engine picks them up on the first
// dispatch.
internal actual suspend fun installKernelPacks() {}

// An Android app has no model cache to default to; it passes the path or a source explicitly.
internal actual fun envVar(name: String): String? = null

internal actual fun homeDir(): String? = null
