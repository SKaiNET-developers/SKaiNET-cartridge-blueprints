package sk.ainet.cartridge.blueprint

import sk.ainet.cartridge.blueprint.core.Documents
import sk.ainet.cartridge.blueprint.core.Materializer
import sk.ainet.cartridge.blueprint.core.PackVerifier
import sk.ainet.cartridge.blueprint.core.Selection
import sk.ainet.cartridge.blueprint.core.SourceFetcher
import sk.ainet.cartridge.blueprint.model.MaterializationException
import java.io.File
import java.security.PublicKey
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

/** The host-side check, against packs the materializer wrote and then something changed. */
class PackVerifierTest {

    private class Signed(val pack: File, val key: PublicKey)

    private fun signedPack(): Signed {
        val f = Fixture()
        val (privatePem, publicKey) = Fixture.keyPair()
        val blueprint = Documents.blueprint(f.blueprintFile)
        val profile = Documents.profile(f.profileFile)
        val fetcher = SourceFetcher(File(f.root, "cache"))
        val fetched = Selection.sources(blueprint.value, profile.value).associate { it.name to fetcher.fetch(it) }
        val result = Materializer(blueprint, profile, fetched, f.productMap, "test-materializer@0")
            .materialize(File(f.root, "out/pack"), privatePem)
        return Signed(result.packDir, publicKey)
    }

    private fun failure(s: Signed, keys: Map<String, PublicKey> = mapOf("test-key" to s.key)): String =
        assertFailsWith<MaterializationException> { PackVerifier.verify(s.pack, keys) }.message!!

    @Test
    fun `a pack as materialized verifies under the key that signed it`() {
        val s = signedPack()
        val report = PackVerifier.verify(s.pack, mapOf("test-key" to s.key, "unused" to Fixture.keyPair().second))
        assertEquals("nlu-toy-iree-cpu-arm64", report.id)
        assertEquals(listOf("test-key"), report.verifiedKeyIds)
        // A producer's dot-prefixed entry at the root is not part of the pack (ADR-012).
        File(s.pack, ".cache").mkdirs()
        File(s.pack, ".cache/scratch").writeText("x")
        PackVerifier.verify(s.pack, mapOf("test-key" to s.key))
    }

    @Test
    fun `a changed artifact, a missing one and an added file are each named`() {
        val s = signedPack()
        val weights = File(s.pack, "artifacts/weights/model.bin")
        val original = weights.readBytes()
        weights.writeBytes(original.copyOf().also { it[0] = (it[0] + 1).toByte() })
        assertContains(failure(s), "artifact 'artifacts/weights/model.bin' does not have the manifest's digest")

        weights.delete()
        assertContains(failure(s), "artifact 'artifacts/weights/model.bin' is missing")

        weights.writeBytes(original)
        File(s.pack, "artifacts/runtime/extra.so").writeText("not listed")
        assertContains(failure(s), "file 'artifacts/runtime/extra.so' is not listed in the manifest")
    }

    @Test
    fun `a changed manifest breaks the signature, and a changed descriptor its digest`() {
        val s = signedPack()
        val manifest = File(s.pack, "manifest.json")
        val text = manifest.readText()
        manifest.writeText(text.replace("\"effective_license\": \"", "\"effective_license\": \"MIT AND "))
        assertContains(failure(s), "the signature by trusted key 'test-key' does not verify")
        manifest.writeText(text)

        val descriptor = File(s.pack, "descriptor.json")
        descriptor.writeText(descriptor.readText().replace("\"task\": \"nlu\"", "\"task\": \"asr\""))
        val message = failure(s)
        assertContains(message, "descriptor.json does not have the manifest's descriptor_digest")
        assertContains(message, "artifact 'descriptor.json' does not have the manifest's digest")
    }

    @Test
    fun `a signature by a key the host does not hold is not trust`() {
        val s = signedPack()
        assertContains(failure(s, mapOf("someone-else" to s.key)), "no signature by a trusted key (trusted: [someone-else])")
        assertContains(failure(s, mapOf("test-key" to Fixture.keyPair().second)), "the signature by trusted key 'test-key' does not verify")
    }

    @Test
    fun `an unsigned pack and a directory that is no pack are refused`() {
        val f = Fixture()
        val blueprint = Documents.blueprint(f.blueprintFile)
        val profile = Documents.profile(f.profileFile)
        val fetcher = SourceFetcher(File(f.root, "cache"))
        val fetched = Selection.sources(blueprint.value, profile.value).associate { it.name to fetcher.fetch(it) }
        val pack = Materializer(blueprint, profile, fetched, f.productMap, "test-materializer@0")
            .materialize(File(f.root, "out/pack"), null).packDir
        val unsigned = assertFailsWith<MaterializationException> { PackVerifier.verify(pack, mapOf("test-key" to Fixture.keyPair().second)) }
        assertContains(unsigned.message!!, "signatures")

        val notAPack = assertFailsWith<MaterializationException> { PackVerifier.verify(f.root, emptyMap()) }
        assertContains(notAPack.message!!, "Not a pack")
    }
}
