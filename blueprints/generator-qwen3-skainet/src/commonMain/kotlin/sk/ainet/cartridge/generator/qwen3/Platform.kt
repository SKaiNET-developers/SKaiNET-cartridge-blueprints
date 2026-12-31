package sk.ainet.cartridge.generator.qwen3

/** Byte-count of a file; null when it does not exist or the target has no file system. */
internal expect fun fileSize(path: String): Long?

/**
 * Make the target's native matmul kernels available, once per process. The packed Q4_K_M
 * weights this cartridge serves fall to the decoding reference kernel without them — correct,
 * but orders of magnitude slower per matmul. Must run before the execution context is created:
 * a context only uses kernels that were registered before it was built.
 *
 * Suspend because the browser target loads its kernels asynchronously.
 */
internal expect suspend fun installKernelPacks()

internal expect fun envVar(name: String): String?

internal expect fun homeDir(): String?
