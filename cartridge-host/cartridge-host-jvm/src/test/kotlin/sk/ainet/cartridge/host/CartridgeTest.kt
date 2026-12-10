package sk.ainet.cartridge.host

import sk.ainet.cartridge.pack.PackException
import java.io.File
import java.security.KeyPairGenerator
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** The host against a real shared library: the test cartridge, loaded and called through the ABI. */
class CartridgeTest {

    private fun open(pack: StubPack = StubPack()) = Cartridge.open(pack.dir.toPath(), pack.trusted)

    @Test
    fun `a verified pack opens and answers a batch call`() {
        open().use { cartridge ->
            assertEquals("stub-echo-cpu", cartridge.id)
            assertEquals("0.1.0", cartridge.version)
            assertEquals(0 to 1, cartridge.abiVersion)
            assertEquals(listOf(StubPack.KEY_ID), cartridge.verifiedBy)
            assertEquals("libstub.so", cartridge.runtimeLibrary.fileName.toString())
            cartridge.session().use { session ->
                assertContentEquals("olleh".toByteArray(), session.infer("hello".toByteArray()))
                // A session answers more than one call, and a payload with every byte value survives the copy.
                val all = ByteArray(256) { it.toByte() }
                assertContentEquals(all.reversedArray(), session.infer(all))
            }
        }
    }

    @Test
    fun `a failing call carries the status and the runtime's message, and the session goes on`() {
        open().use { cartridge ->
            cartridge.session().use { session ->
                val e = assertFailsWith<CartridgeException> { session.infer(ByteArray(0)) }
                assertEquals(Status.INVALID_ARG, e.status)
                assertContains(e.message!!, "stub: empty input")
                assertContentEquals("ba".toByteArray(), session.infer("ab".toByteArray()))
            }
        }
    }

    @Test
    fun `a stream is pushed, pulled and drained after flush`() {
        open().use { cartridge ->
            cartridge.session().use { session ->
                assertNull(session.pull())
                session.push("abc".toByteArray())
                session.push("de".toByteArray())
                val first = session.pull()!!
                assertEquals(ResultKind.PARTIAL, first.kind)
                assertContentEquals("abc".toByteArray(), first.payload)
                assertContentEquals("de".toByteArray(), session.pull()!!.payload)
                assertNull(session.pull())

                session.flush()
                assertEquals(Status.STATE, assertFailsWith<CartridgeException> { session.push("x".toByteArray()) }.status)
                val last = session.pull()!!
                assertEquals(ResultKind.FINAL, last.kind)
                assertContentEquals(byteArrayOf(5, 0, 0, 0, 0, 0, 0, 0), last.payload)
                assertNull(session.pull())
            }
        }
    }

    @Test
    fun `cancel from another thread stops the running call`() {
        open().use { cartridge ->
            val session = cartridge.session()
            val started = CountDownLatch(1)
            var failure: CartridgeException? = null
            val worker = thread {
                started.countDown()
                failure = assertFailsWith<CartridgeException> { session.infer("wait".toByteArray()) }
            }
            assertTrue(started.await(5, TimeUnit.SECONDS))
            Thread.sleep(50)   // let the worker enter ctg_infer; cancelling before it is equally valid for the stub
            session.cancel()
            worker.join(8000)
            assertEquals(Status.CANCELLED, failure?.status)
            session.close()
            session.cancel()   // on a closed session: nothing
        }
    }

    @Test
    fun `closing the cartridge ends its sessions, and both refuse further use`() {
        val cartridge = open()
        val session = cartridge.session()
        cartridge.close()
        cartridge.close()
        assertFailsWith<IllegalStateException> { session.infer("x".toByteArray()) }
        assertFailsWith<IllegalStateException> { cartridge.session() }
    }

    @Test
    fun `a changed runtime library is refused before it is loaded`() {
        val pack = StubPack()
        // If this library were loaded, the host would report an ABI mismatch. It must fail on the digest instead.
        File(System.getProperty("stub.dir"), "libstub_abi7.so").copyTo(File(pack.dir, "artifacts/runtime/libstub.so"), overwrite = true)
        val e = assertFailsWith<PackException> { open(pack) }
        assertContains(e.message!!, "artifact 'artifacts/runtime/libstub.so'")
    }

    @Test
    fun `a pack signed by a key the host does not trust is refused`() {
        val pack = StubPack()
        val other = KeyPairGenerator.getInstance("Ed25519").generateKeyPair().public
        assertContains(assertFailsWith<PackException> { Cartridge.open(pack.dir.toPath(), mapOf(StubPack.KEY_ID to other)) }.message!!, "does not verify")
        assertContains(assertFailsWith<PackException> { Cartridge.open(pack.dir.toPath(), mapOf("someone" to other)) }.message!!, "no signature by a trusted key")
    }

    @Test
    fun `a runtime with another ABI major version is refused`() {
        val e = assertFailsWith<CartridgeException> { open(StubPack(library = "libstub_abi7.so")) }
        assertEquals(Status.ABI_MISMATCH, e.status)
        assertContains(e.message!!, "Runtime ABI 7.1")
    }

    @Test
    fun `a runtime built for another descriptor is refused`() {
        val descriptor = File(System.getProperty("stub.descriptor")).readText().replace("\"0.1.0\"", "\"0.2.0\"")
        val e = assertFailsWith<PackException> { open(StubPack(descriptorText = descriptor)) }
        assertContains(e.message!!, "embeds another descriptor")
    }

    @Test
    fun `the embedded descriptor is compared as JSON, not as bytes`() {
        // The same document with other whitespace is the same descriptor.
        val compact = File(System.getProperty("stub.descriptor")).readText().lines().joinToString("") { it.trim() }
        open(StubPack(descriptorText = compact)).close()
    }

    @Test
    fun `preflight and open failures carry the runtime's reason`() {
        val noAccelerator = StubPack().also { File(it.dir, ".stub-fail-preflight").writeText("") }
        val preflight = assertFailsWith<CartridgeException> { open(noAccelerator) }
        assertEquals(Status.PREFLIGHT, preflight.status)
        assertContains(preflight.message!!, "imaginary accelerator")

        val damaged = StubPack().also { File(it.dir, ".stub-fail-open").writeText("") }
        val load = assertFailsWith<CartridgeException> { open(damaged) }
        assertEquals(Status.LOAD, load.status)
        assertContains(load.message!!, "the model file is damaged")
    }

    @Test
    fun `with several runtime artifacts the host asks which, and takes only a listed one`() {
        val pack = StubPack()
        File(System.getProperty("stub.dir"), "libstub_abi7.so").copyTo(File(pack.dir, "artifacts/runtime/libstub_abi7.so"))
        pack.writeManifest(
            listOf("descriptor" to "descriptor.json", "runtime" to "artifacts/runtime/libstub.so", "runtime" to "artifacts/runtime/libstub_abi7.so"),
        )
        assertContains(assertFailsWith<PackException> { open(pack) }.message!!, "lists 2 runtime artifacts")
        Cartridge.open(pack.dir.toPath(), pack.trusted, File("artifacts/runtime/libstub.so").toPath()).close()
        assertContains(
            assertFailsWith<PackException> { Cartridge.open(pack.dir.toPath(), pack.trusted, File("descriptor.json").toPath()) }.message!!,
            "not an artifact of role `runtime`",
        )
    }

    @Test
    fun `openUnverified loads a pack without a trusted key`() {
        val pack = StubPack()
        Cartridge.openUnverified(pack.dir.toPath()).use { cartridge ->
            assertEquals(emptyList(), cartridge.verifiedBy)
            cartridge.session().use { assertContentEquals("cba".toByteArray(), it.infer("abc".toByteArray())) }
        }
    }
}
