package sk.ainet.cartridge.host

import java.lang.foreign.Arena
import java.lang.foreign.FunctionDescriptor
import java.lang.foreign.Linker
import java.lang.foreign.MemoryLayout
import java.lang.foreign.MemorySegment
import java.lang.foreign.StructLayout
import java.lang.foreign.SymbolLookup
import java.lang.foreign.ValueLayout.ADDRESS
import java.lang.foreign.ValueLayout.JAVA_INT
import java.lang.foreign.ValueLayout.JAVA_LONG
import java.lang.invoke.MethodHandle
import java.nio.file.Path

/**
 * The 16 functions of `cartridge_abi.h` (ABI 0.1) in one loaded runtime library, and the three structs a host fills.
 *
 * The library is loaded for the life of the process and never unloaded: a runtime may run threads of its own
 * (a Kotlin/Native library does), and unloading code under a running thread crashes the process.
 */
internal class Abi(private val library: Path) {

    init {
        // size_t and pointers are 8 bytes on every platform this host supports.
        check(ADDRESS.byteSize() == 8L) { "cartridge-host-jvm supports 64-bit platforms only" }
    }

    private val linker = Linker.nativeLinker()
    private val lookup: SymbolLookup = try {
        SymbolLookup.libraryLookup(library, Arena.global())
    } catch (e: IllegalArgumentException) {
        throw CartridgeException(Status.LOAD, "The runtime library $library could not be loaded on this machine: ${e.message}")
    }

    private fun function(name: String, descriptor: FunctionDescriptor): MethodHandle {
        val symbol = lookup.find(name).orElseThrow {
            CartridgeException(Status.ABI_MISMATCH, "The runtime library $library does not export $name")
        }
        return linker.downcallHandle(symbol, descriptor)
    }

    private fun status(vararg arguments: MemoryLayout) = FunctionDescriptor.of(JAVA_INT, *arguments)

    val abiVersion = function("ctg_abi_version", FunctionDescriptor.of(JAVA_INT))
    val descriptorJson = function("ctg_descriptor_json", FunctionDescriptor.of(ADDRESS))
    val preflight = function("ctg_preflight", status(ADDRESS, ADDRESS))
    val open = function("ctg_open", status(ADDRESS, ADDRESS, ADDRESS))
    val close = function("ctg_close", status(ADDRESS))
    val sessionBegin = function("ctg_session_begin", status(ADDRESS, ADDRESS, ADDRESS))
    val sessionEnd = function("ctg_session_end", status(ADDRESS))
    val resultGetKind = function("ctg_result_get_kind", status(ADDRESS))
    val resultGetPayload = function("ctg_result_get_payload", status(ADDRESS, ADDRESS))
    val resultRelease = function("ctg_result_release", FunctionDescriptor.ofVoid(ADDRESS))
    val infer = function("ctg_infer", status(ADDRESS, ADDRESS, ADDRESS))
    val push = function("ctg_push", status(ADDRESS, ADDRESS))
    val pull = function("ctg_pull", status(ADDRESS, ADDRESS))
    val flush = function("ctg_flush", status(ADDRESS))
    val cancel = function("ctg_cancel", status(ADDRESS))
    val lastError = function("ctg_last_error", FunctionDescriptor.of(ADDRESS, ADDRESS))

    /** `ctg_last_error(handle)`, or null when the runtime has no message. Pass [MemorySegment.NULL] for process-level calls. */
    fun lastError(handle: MemorySegment): String? = cString(lastError.invoke(handle) as MemorySegment)

    /** The text a call's failure is reported with. */
    fun failure(what: String, code: Int, handle: MemorySegment): CartridgeException {
        val status = Status.of(code)
        val detail = lastError(handle)?.takeIf { it.isNotBlank() }
        return CartridgeException(status, code, "$what failed with ${status.name} ($code)" + (detail?.let { ": $it" } ?: ""))
    }

    companion object {
        const val ABI_MAJOR = 0

        /** `struct ctg_preflight_report { size_t size; int32_t ok; const char* detail; }` */
        val PREFLIGHT_REPORT: StructLayout = MemoryLayout.structLayout(
            JAVA_LONG.withName("size"),
            JAVA_INT.withName("ok"),
            MemoryLayout.paddingLayout(4),
            ADDRESS.withName("detail"),
        )

        /** `struct ctg_buffer { size_t size; const void* data; size_t len; }` */
        val BUFFER: StructLayout = MemoryLayout.structLayout(
            JAVA_LONG.withName("size"),
            ADDRESS.withName("data"),
            JAVA_LONG.withName("len"),
        )

        const val BUFFER_DATA = 8L
        const val BUFFER_LEN = 16L
        const val REPORT_OK = 8L
        const val REPORT_DETAIL = 16L

        /** A NUL-terminated UTF-8 string the runtime owns, copied; null for a NULL pointer. */
        fun cString(pointer: MemorySegment): String? =
            if (pointer == MemorySegment.NULL) null else pointer.reinterpret(Long.MAX_VALUE).getString(0)
    }
}
