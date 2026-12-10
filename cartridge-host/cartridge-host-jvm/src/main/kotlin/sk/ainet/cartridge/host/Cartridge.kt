package sk.ainet.cartridge.host

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonObject
import sk.ainet.cartridge.pack.CanonicalJson
import sk.ainet.cartridge.pack.PackException
import sk.ainet.cartridge.pack.PackVerifier
import java.io.File
import java.lang.foreign.Arena
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.ADDRESS
import java.lang.foreign.ValueLayout.JAVA_INT
import java.lang.foreign.ValueLayout.JAVA_LONG
import java.nio.file.Path
import java.security.PublicKey

/**
 * A cartridge pack, loaded: its runtime library is in the process and has opened the pack's artifacts.
 *
 * ```
 * Cartridge.open(packDir, mapOf("publisher-2026" to publisherKey)).use { cartridge ->
 *     cartridge.session().use { session ->
 *         val output: ByteArray = session.infer(input)   // the bytes mean what cartridge.descriptor says
 *     }
 * }
 * ```
 *
 * [open] verifies the pack before any of its code is loaded. What the input and output bytes are is said by
 * [descriptor] (`io.input`, `io.output`); this class moves bytes and knows no task.
 *
 * A cartridge may be used from several threads, each with its own [Session]. [close] ends the sessions that are
 * still open. The runtime library itself stays loaded until the process ends.
 */
class Cartridge private constructor(
    private val abi: Abi,
    private val handle: MemorySegment,
    private val pack: PackVerifier.Pack,
    /** The key ids whose signatures were verified; empty for [openUnverified]. */
    val verifiedBy: List<String>,
    /** The runtime library that was loaded, a file inside the pack. */
    val runtimeLibrary: Path,
    /** `ctg_abi_version` of the runtime: major to minor. */
    val abiVersion: Pair<Int, Int>,
) : AutoCloseable {

    val id: String get() = pack.id
    val version: String get() = pack.version
    val packDir: Path get() = pack.dir.toPath()

    /** The capability descriptor: `descriptor.json` of the pack, which the runtime embeds too. */
    val descriptor: JsonObject get() = pack.descriptor
    val manifest: JsonObject get() = pack.manifest

    private val lock = Any()
    private val sessions = LinkedHashSet<Session>()
    private var closed = false

    /** Begins a session: one inference, or one stream. Cheap next to [open]. */
    fun session(): Session = synchronized(lock) {
        check(!closed) { "The cartridge $id is closed" }
        Arena.ofConfined().use { arena ->
            val out = arena.allocate(ADDRESS)
            val code = abi.sessionBegin.invoke(handle, MemorySegment.NULL, out) as Int
            if (code != 0) throw abi.failure("ctg_session_begin", code, handle)
            Session(abi, out.get(ADDRESS, 0)) { synchronized(lock) { sessions.remove(it) } }.also { sessions += it }
        }
    }

    /** Ends the open sessions and closes the cartridge. Calling it again does nothing. */
    override fun close() {
        val open = synchronized(lock) {
            if (closed) return
            closed = true
            sessions.toList()
        }
        open.forEach { it.close() }
        val code = abi.close.invoke(handle) as Int
        if (code != 0) throw abi.failure("ctg_close", code, MemorySegment.NULL)
    }

    companion object {
        /**
         * Verifies the pack in [packDir] against [trustedKeys] (key id to public key, see [PackVerifier.parsePublicKey]),
         * then loads its runtime library, checks it, and opens the pack with it.
         *
         * The order is the point: until the digests and a trusted signature are checked, nothing of the pack is
         * loaded, because loading a library already runs its code. After that the host refuses a runtime whose ABI
         * major version is not its own, and one that embeds another descriptor than the pack's.
         *
         * @param runtimeLibrary the runtime artifact to load, for a pack that lists several; a path inside the pack
         * @throws PackException if the pack does not verify, or its runtime artifact cannot be chosen
         * @throws CartridgeException if the library cannot be loaded or used, or preflight or open fails
         */
        fun open(packDir: Path, trustedKeys: Map<String, PublicKey>, runtimeLibrary: Path? = null): Cartridge {
            val report = PackVerifier.verify(packDir.toFile(), trustedKeys)
            return load(report.pack, report.verifiedKeyIds, runtimeLibrary)
        }

        /**
         * As [open], without checking digests or signatures. Only for a pack that was verified where it was staged
         * and has been out of nobody else's reach since (spec, threat model): this call runs the pack's code.
         */
        fun openUnverified(packDir: Path, runtimeLibrary: Path? = null): Cartridge =
            load(PackVerifier.read(packDir.toFile()), emptyList(), runtimeLibrary)

        private fun load(pack: PackVerifier.Pack, verifiedBy: List<String>, chosen: Path?): Cartridge {
            val library = runtimeLibrary(pack, chosen)
            val abi = Abi(library.toPath())

            val version = abi.abiVersion.invoke() as Int
            val major = version ushr 16
            val minor = version and 0xFFFF
            if (major != Abi.ABI_MAJOR) {
                throw CartridgeException(
                    Status.ABI_MISMATCH,
                    "The runtime of ${pack.id} implements Runtime ABI $major.$minor; this host calls ABI ${Abi.ABI_MAJOR}.x",
                )
            }

            val embedded = Abi.cString(abi.descriptorJson.invoke() as MemorySegment)
            val same = try {
                embedded != null && CanonicalJson.encode(Json.parseToJsonElement(embedded).jsonObject) == CanonicalJson.encode(pack.descriptor)
            } catch (e: Exception) {
                false
            }
            if (!same) {
                throw PackException(
                    "The runtime library of ${pack.id} embeds another descriptor than the pack's descriptor.json: " +
                        "it was not built for this pack.",
                )
            }

            Arena.ofConfined().use { arena ->
                val dir = arena.allocateFrom(pack.dir.absolutePath)

                val report = arena.allocate(Abi.PREFLIGHT_REPORT)
                report.set(JAVA_LONG, 0, Abi.PREFLIGHT_REPORT.byteSize())
                val preflight = abi.preflight.invoke(dir, report) as Int
                if (preflight != 0 || report.get(JAVA_INT, Abi.REPORT_OK) != 1) {
                    val detail = Abi.cString(report.get(ADDRESS, Abi.REPORT_DETAIL)) ?: abi.lastError(MemorySegment.NULL)
                    val status = if (preflight != 0) Status.of(preflight) else Status.PREFLIGHT
                    throw CartridgeException(
                        status,
                        if (preflight != 0) preflight else Status.PREFLIGHT.code,
                        "This machine does not meet a requirement of ${pack.id}" + (detail?.let { ": $it" } ?: ""),
                    )
                }

                val out = arena.allocate(ADDRESS)
                val code = abi.open.invoke(dir, MemorySegment.NULL, out) as Int
                if (code != 0) throw abi.failure("ctg_open", code, MemorySegment.NULL)
                return Cartridge(abi, out.get(ADDRESS, 0), pack, verifiedBy, library.toPath(), major to minor)
            }
        }

        /** The one artifact of role `runtime`, or [chosen] if the manifest lists it with that role. */
        private fun runtimeLibrary(pack: PackVerifier.Pack, chosen: Path?): File {
            val listed = pack.artifacts("runtime").map { it.canonicalFile }
            if (chosen != null) {
                val file = (if (chosen.isAbsolute) chosen.toFile() else File(pack.dir, chosen.toString())).canonicalFile
                if (file !in listed) {
                    throw PackException("$chosen is not an artifact of role `runtime` in the manifest of ${pack.id}")
                }
                return file
            }
            return when (listed.size) {
                1 -> listed.single()
                0 -> throw PackException("The pack ${pack.id} has no artifact of role `runtime`")
                else -> throw PackException(
                    "The pack ${pack.id} lists ${listed.size} runtime artifacts " +
                        "(${listed.joinToString { it.relativeTo(pack.dir.canonicalFile).invariantSeparatorsPath }}); name the one to load",
                )
            }
        }
    }
}
