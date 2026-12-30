package sk.ainet.cartridge.generator.qwen3

import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import sk.ainet.backend.api.kernel.KernelPacks
import sk.ainet.exec.kernel.FfmRowMajorKernelPack

internal actual fun fileSize(path: String): Long? =
    File(path).takeIf { it.isFile }?.length()

private val kernelsInstalled = AtomicBoolean(false)

internal actual suspend fun installKernelPacks() {
    if (!kernelsInstalled.compareAndSet(false, true)) return
    KernelPacks.install()
    FfmRowMajorKernelPack.install()
}

internal actual fun envVar(name: String): String? = System.getenv(name)

internal actual fun homeDir(): String? = System.getProperty("user.home")
