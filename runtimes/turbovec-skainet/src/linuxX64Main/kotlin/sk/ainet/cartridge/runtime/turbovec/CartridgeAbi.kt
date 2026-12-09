@file:OptIn(ExperimentalForeignApi::class, kotlin.experimental.ExperimentalNativeApi::class)

package sk.ainet.cartridge.runtime.turbovec

import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.COpaquePointerVar
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.StableRef
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.asStableRef
import kotlinx.cinterop.convert
import kotlinx.cinterop.nativeHeap
import kotlinx.cinterop.pointed
import kotlinx.cinterop.readBytes
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.set
import kotlinx.cinterop.sizeOf
import kotlinx.cinterop.toKString
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value
import platform.posix.R_OK
import platform.posix.SEEK_END
import platform.posix.SEEK_SET
import platform.posix.access
import platform.posix.fclose
import platform.posix.fopen
import platform.posix.fread
import platform.posix.free
import platform.posix.fseek
import platform.posix.ftell
import platform.posix.strdup
import sk.ainet.cartridge.retrieval.turbovec.TurbovecRetriever
import sk.ainet.cartridge.retrieval.turbovec.floatsFromLittleEndian
import sk.ainet.cartridge.runtime.turbovec.abi.ctg_buffer
import sk.ainet.cartridge.runtime.turbovec.abi.ctg_open_options
import sk.ainet.cartridge.runtime.turbovec.abi.ctg_preflight_report
import sk.ainet.cartridge.runtime.turbovec.abi.ctg_session_options
import kotlin.concurrent.AtomicInt

// Cartridge Runtime ABI 0.1 (cartridge_abi.h) over a frozen turbovec index, exported from
// libturbovec_skainet_cartridge.so. The counterpart of the Rust crate turbovec-cartridge: same pack layout, same
// input and output encodings, same status for the same mistake. Every entry point catches everything: no Kotlin
// exception crosses the C boundary. Handles are StableRefs.

private const val INDEX_REL = "artifacts/other/index.tvim"
private const val RESULT_FINAL = 2

internal object Status {
    const val OK = 0
    const val INVALID_ARG = -1
    const val UNSUPPORTED = -2
    const val PREFLIGHT = -3
    const val LOAD = -4
    const val BACKEND = -5
    const val CANCELLED = -6
    const val STATE = -7
    const val ABI_MISMATCH = -8
    const val INTERNAL = -99
}

internal class CartridgeException(val status: Int, message: String) : Exception(message)

/** An error message in C storage, stable until the next failure recorded in the same slot. */
internal class ErrorSlot {
    var text: CPointer<ByteVar>? = null
        private set

    fun set(message: String) {
        val old = text
        text = strdup(message.replace('\u0000', ' '))
        old?.let { free(it) }
    }

    fun clear() {
        text?.let { free(it) }
        text = null
    }
}

internal class Cartridge(val retriever: TurbovecRetriever) {
    val errors = ErrorSlot()
    val openSessions = AtomicInt(0)
}

internal class Session(val cartridge: Cartridge) {
    val errors = ErrorSlot()

    /** Set by ctg_cancel, the one call that may come from another thread. */
    val cancelled = AtomicInt(0)
}

internal class Result(payload: ByteArray) {
    val length: Int = payload.size
    val bytes: CPointer<ByteVar> = nativeHeap.allocArray<ByteVar>(length.coerceAtLeast(1)).also { b ->
        for (i in payload.indices) b[i] = payload[i]
    }

    fun free() = nativeHeap.free(bytes.rawValue)
}

/** Failures with no handle: ctg_open, ctg_preflight, a NULL or foreign handle. */
private val processErrors = ErrorSlot()

/** ctg_preflight's report detail: valid until the next preflight. */
private val preflightDetail = ErrorSlot()

/** The descriptor this library was built with, as a C string for ctg_descriptor_json. Never freed. */
private val descriptorCString: CPointer<ByteVar> by lazy {
    val bytes = EMBEDDED_DESCRIPTOR.encodeToByteArray()
    nativeHeap.allocArray<ByteVar>(bytes.size + 1).also { p ->
        for (i in bytes.indices) p[i] = bytes[i]
        p[bytes.size] = 0
    }
}

private inline fun guarded(errors: ErrorSlot, block: () -> Int): Int = try {
    block()
} catch (e: CartridgeException) {
    errors.set(e.message ?: "failed"); e.status
} catch (e: Throwable) {
    errors.set("${e::class.simpleName}: ${e.message}"); Status.INTERNAL
}

private fun handleOf(p: COpaquePointer?): Any? = p?.asStableRef<Any>()?.get()

private fun readFile(path: String, status: Int): ByteArray {
    val f = fopen(path, "rb") ?: throw CartridgeException(status, "cannot open $path")
    try {
        fseek(f, 0, SEEK_END)
        val size = ftell(f)
        fseek(f, 0, SEEK_SET)
        if (size < 0 || size > Int.MAX_VALUE) throw CartridgeException(status, "$path: unsupported size $size")
        val bytes = ByteArray(size.toInt())
        if (bytes.isNotEmpty()) {
            val n = bytes.usePinned { fread(it.addressOf(0), 1u, bytes.size.convert(), f) }
            if (n.toLong() != size) throw CartridgeException(status, "$path: short read")
        }
        return bytes
    } finally {
        fclose(f)
    }
}

/** Checks that need no index load: the pack's descriptor is the embedded one and the index file is present. */
private fun checkPack(pack: String, status: Int) {
    val onDisk = readFile("$pack/descriptor.json", status).decodeToString()
    if (onDisk.trimEnd() != EMBEDDED_DESCRIPTOR.trimEnd()) {
        throw CartridgeException(status, "descriptor.json differs from the descriptor embedded in the runtime")
    }
    if (access("$pack/$INDEX_REL", R_OK) != 0) throw CartridgeException(status, "$INDEX_REL is missing")
}

/** Integer value of `"key": <digits>` in the embedded descriptor. */
private fun descriptorUInt(key: String): Int? =
    Regex("\"$key\"\\s*:\\s*(\\d+)").find(EMBEDDED_DESCRIPTOR)?.groupValues?.get(1)?.toIntOrNull()

@CName("ctg_abi_version")
public fun ctgAbiVersion(): UInt = (0u shl 16) or 1u

@CName("ctg_descriptor_json")
public fun ctgDescriptorJson(): CPointer<ByteVar>? = descriptorCString

@CName("ctg_preflight")
public fun ctgPreflight(packDir: CPointer<ByteVar>?, report: CPointer<ctg_preflight_report>?): Int {
    if (report == null) return Status.INVALID_ARG
    if (report.pointed.size < sizeOf<ctg_preflight_report>().convert()) return Status.ABI_MISMATCH
    val status = guarded(processErrors) {
        if (packDir == null) throw CartridgeException(Status.PREFLIGHT, "pack_dir is NULL")
        checkPack(packDir.toKString(), Status.PREFLIGHT)
        Status.OK
    }
    if (status == Status.OK) {
        report.pointed.ok = 1
        preflightDetail.clear()
        report.pointed.detail = null
    } else {
        report.pointed.ok = 0
        preflightDetail.set(processErrors.text?.toKString() ?: "preflight failed")
        report.pointed.detail = preflightDetail.text
    }
    return status
}

@CName("ctg_open")
public fun ctgOpen(packDir: CPointer<ByteVar>?, opts: CPointer<ctg_open_options>?, out: CPointer<COpaquePointerVar>?): Int {
    if (out == null) return Status.INVALID_ARG
    out.pointed.value = null
    if (opts != null && opts.pointed.size < sizeOf<ctg_open_options>().convert()) return Status.ABI_MISMATCH
    return guarded(processErrors) {
        if (packDir == null) throw CartridgeException(Status.INVALID_ARG, "pack_dir is NULL")
        val pack = packDir.toKString()
        checkPack(pack, Status.LOAD)
        val topK = descriptorUInt("top_k")
        val dim = descriptorUInt("embedding_dimensions")
        if (topK == null || dim == null) {
            throw CartridgeException(Status.LOAD, "descriptor lacks attributes.top_k or embedding_dimensions")
        }
        val retriever = try {
            TurbovecRetriever.open(readFile("$pack/$INDEX_REL", Status.LOAD), topK)
        } catch (e: CartridgeException) {
            throw e
        } catch (e: Exception) {
            throw CartridgeException(Status.LOAD, "$INDEX_REL: ${e.message}")
        }
        if (retriever.dimensions != dim) {
            throw CartridgeException(Status.LOAD, "index dim ${retriever.dimensions} does not match descriptor dim $dim")
        }
        out.pointed.value = StableRef.create<Any>(Cartridge(retriever)).asCPointer()
        Status.OK
    }
}

@CName("ctg_close")
public fun ctgClose(handle: COpaquePointer?): Int {
    val c = handleOf(handle) as? Cartridge ?: return Status.INVALID_ARG
    if (c.openSessions.value != 0) {
        c.errors.set("sessions are still open")
        return Status.STATE
    }
    c.errors.clear()
    handle!!.asStableRef<Any>().dispose()
    return Status.OK
}

@CName("ctg_session_begin")
public fun ctgSessionBegin(handle: COpaquePointer?, opts: CPointer<ctg_session_options>?, out: CPointer<COpaquePointerVar>?): Int {
    val c = handleOf(handle) as? Cartridge ?: return Status.INVALID_ARG
    if (out == null) return Status.INVALID_ARG
    out.pointed.value = null
    if (opts != null && opts.pointed.size < sizeOf<ctg_session_options>().convert()) return Status.ABI_MISMATCH
    c.openSessions.incrementAndGet()
    out.pointed.value = StableRef.create<Any>(Session(c)).asCPointer()
    return Status.OK
}

@CName("ctg_session_end")
public fun ctgSessionEnd(handle: COpaquePointer?): Int {
    val s = handleOf(handle) as? Session ?: return Status.INVALID_ARG
    s.cartridge.openSessions.decrementAndGet()
    s.errors.clear()
    handle!!.asStableRef<Any>().dispose()
    return Status.OK
}

@CName("ctg_infer")
public fun ctgInfer(handle: COpaquePointer?, input: CPointer<ctg_buffer>?, out: CPointer<COpaquePointerVar>?): Int {
    val s = handleOf(handle) as? Session ?: return Status.INVALID_ARG
    return guarded(s.errors) {
        if (out == null || input == null) throw CartridgeException(Status.INVALID_ARG, "input or out is NULL")
        out.pointed.value = null
        val view = input.pointed
        if (view.size < sizeOf<ctg_buffer>().convert()) throw CartridgeException(Status.ABI_MISMATCH, "ctg_buffer.size too small")
        if (s.cancelled.value != 0) throw CartridgeException(Status.CANCELLED, "session was cancelled")

        val retriever = s.cartridge.retriever
        val rowBytes = retriever.dimensions * 4
        val len = view.len.toLong()
        val data = view.data
        if (data == null || len == 0L || len % rowBytes != 0L || len > Int.MAX_VALUE) {
            throw CartridgeException(
                Status.INVALID_ARG,
                "input must be a non-empty multiple of $rowBytes bytes (f32 x ${retriever.dimensions})",
            )
        }
        // Borrowed bytes may be unaligned: copy and decode instead of casting.
        val queries = floatsFromLittleEndian(data.reinterpret<ByteVar>().readBytes(len.toInt()))
        val hits = try {
            retriever.search(queries)
        } catch (e: Exception) {
            throw CartridgeException(Status.BACKEND, "search failed: ${e.message}")
        }
        if (s.cancelled.value != 0) throw CartridgeException(Status.CANCELLED, "session was cancelled")
        out.pointed.value = StableRef.create<Any>(Result(hits.toRecords())).asCPointer()
        Status.OK
    }
}

@CName("ctg_push")
public fun ctgPush(handle: COpaquePointer?, chunk: CPointer<ctg_buffer>?): Int = Status.UNSUPPORTED

@CName("ctg_pull")
public fun ctgPull(handle: COpaquePointer?, out: CPointer<COpaquePointerVar>?): Int = Status.UNSUPPORTED

@CName("ctg_flush")
public fun ctgFlush(handle: COpaquePointer?): Int = Status.UNSUPPORTED

@CName("ctg_cancel")
public fun ctgCancel(handle: COpaquePointer?): Int {
    val s = handleOf(handle) as? Session ?: return Status.INVALID_ARG
    s.cancelled.value = 1
    return Status.OK
}

@CName("ctg_result_get_kind")
public fun ctgResultGetKind(result: COpaquePointer?): Int = RESULT_FINAL

@CName("ctg_result_get_payload")
public fun ctgResultGetPayload(result: COpaquePointer?, view: CPointer<ctg_buffer>?): Int {
    val r = handleOf(result) as? Result ?: return Status.INVALID_ARG
    val v = view?.pointed ?: return Status.INVALID_ARG
    if (v.size < sizeOf<ctg_buffer>().convert()) return Status.ABI_MISMATCH
    v.data = r.bytes
    v.len = r.length.convert()
    return Status.OK
}

@CName("ctg_result_release")
public fun ctgResultRelease(result: COpaquePointer?) {
    val ref = result?.asStableRef<Any>() ?: return
    (ref.get() as? Result)?.let { it.free(); ref.dispose() }
}

@CName("ctg_last_error")
public fun ctgLastError(handle: COpaquePointer?): CPointer<ByteVar>? = when (val h = handleOf(handle)) {
    null -> processErrors.text
    is Cartridge -> h.errors.text
    is Session -> h.errors.text
    else -> null
}
