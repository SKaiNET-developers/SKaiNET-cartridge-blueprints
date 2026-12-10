package sk.ainet.cartridge.host

import java.lang.foreign.Arena
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.ADDRESS
import java.lang.foreign.ValueLayout.JAVA_BYTE
import java.lang.foreign.ValueLayout.JAVA_LONG
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/** What a result is (`ctg_result_kind`). [ENDPOINT] is a data event of a streaming cartridge that signals end of speech. */
enum class ResultKind(val code: Int) {
    PARTIAL(1),
    FINAL(2),
    ENDPOINT(3),
}

/** One result of a streaming cartridge. [payload] is a copy; its encoding is the descriptor's `io.output`. */
class CartridgeResult(val kind: ResultKind, val payload: ByteArray)

/**
 * One inference, or one stream, on a [Cartridge].
 *
 * A batch cartridge (descriptor `io.mode` = `batch`) answers [infer]; a streaming one answers [push], [pull] and
 * [flush]. The other family fails with [Status.UNSUPPORTED].
 *
 * The calls of a session run one at a time: a second thread waits. [cancel] is the exception, it is meant to be
 * called from another thread while a call is running.
 */
class Session internal constructor(
    private val abi: Abi,
    private val handle: MemorySegment,
    private val onClose: (Session) -> Unit,
) : AutoCloseable {

    private val calls = ReentrantLock()
    private val state = Any()
    private var ended = false

    /** One whole input, one result. The returned bytes are a copy of the result's payload. */
    fun infer(input: ByteArray): ByteArray = call { arena ->
        val out = arena.allocate(ADDRESS)
        val code = abi.infer.invoke(handle, buffer(arena, input), out) as Int
        if (code != 0) throw abi.failure("ctg_infer", code, handle)
        val result = take(arena, out.get(ADDRESS, 0))
            ?: throw CartridgeException(Status.INTERNAL, "ctg_infer returned CTG_OK and no result")
        result.payload
    }

    /** Hands the next chunk of a stream to the cartridge. */
    fun push(chunk: ByteArray): Unit = call { arena ->
        val code = abi.push.invoke(handle, buffer(arena, chunk)) as Int
        if (code != 0) throw abi.failure("ctg_push", code, handle)
    }

    /**
     * The next pending result, or null when there is none now. After [flush], null means the stream is drained.
     */
    fun pull(): CartridgeResult? = call { arena ->
        val out = arena.allocate(ADDRESS)
        val code = abi.pull.invoke(handle, out) as Int
        if (code != 0) throw abi.failure("ctg_pull", code, handle)
        take(arena, out.get(ADDRESS, 0))
    }

    /** Signals the end of the input. Afterwards [push] fails with [Status.STATE]; [pull] until it returns null. */
    fun flush(): Unit = call {
        val code = abi.flush.invoke(handle) as Int
        if (code != 0) throw abi.failure("ctg_flush", code, handle)
    }

    /**
     * Asks the cartridge to stop the call that is running on this session. That call then fails with
     * [Status.CANCELLED], and the session accepts nothing but [close]. Does nothing on a closed session.
     */
    fun cancel() {
        synchronized(state) {
            if (ended) return
            val code = abi.cancel.invoke(handle) as Int
            if (code != 0) throw abi.failure("ctg_cancel", code, handle)
        }
    }

    /** Ends the session. Waits for a call that is running. Calling it again does nothing. */
    override fun close() {
        calls.withLock {
            synchronized(state) {
                if (ended) return
                ended = true
            }
            onClose(this)
            val code = abi.sessionEnd.invoke(handle) as Int
            if (code != 0) throw abi.failure("ctg_session_end", code, MemorySegment.NULL)
        }
    }

    private fun <T> call(block: (Arena) -> T): T = calls.withLock {
        check(!ended) { "The session is closed" }
        Arena.ofConfined().use(block)
    }

    /** A `ctg_buffer` over a native copy of [bytes]; both live until the call returns. */
    private fun buffer(arena: Arena, bytes: ByteArray): MemorySegment {
        val data = arena.allocate(maxOf(bytes.size, 1).toLong())
        MemorySegment.copy(bytes, 0, data, JAVA_BYTE, 0, bytes.size)
        return arena.allocate(Abi.BUFFER).also {
            it.set(JAVA_LONG, 0, Abi.BUFFER.byteSize())
            it.set(ADDRESS, Abi.BUFFER_DATA, data)
            it.set(JAVA_LONG, Abi.BUFFER_LEN, bytes.size.toLong())
        }
    }

    /** Copies kind and payload out of a result and releases it; null for a NULL result. */
    private fun take(arena: Arena, result: MemorySegment): CartridgeResult? {
        if (result == MemorySegment.NULL) return null
        try {
            val kindCode = abi.resultGetKind.invoke(result) as Int
            val kind = ResultKind.entries.firstOrNull { it.code == kindCode }
                ?: throw CartridgeException(Status.INTERNAL, "The runtime returned a result of unknown kind $kindCode")
            val view = arena.allocate(Abi.BUFFER)
            view.set(JAVA_LONG, 0, Abi.BUFFER.byteSize())
            val code = abi.resultGetPayload.invoke(result, view) as Int
            if (code != 0) throw abi.failure("ctg_result_get_payload", code, handle)
            val length = view.get(JAVA_LONG, Abi.BUFFER_LEN)
            if (length > Int.MAX_VALUE) {
                throw CartridgeException(Status.INTERNAL, "A result of $length bytes does not fit a ByteArray")
            }
            val payload = if (length == 0L) ByteArray(0) else view.get(ADDRESS, Abi.BUFFER_DATA).reinterpret(length).toArray(JAVA_BYTE)
            return CartridgeResult(kind, payload)
        } finally {
            abi.resultRelease.invoke(result)
        }
    }
}
