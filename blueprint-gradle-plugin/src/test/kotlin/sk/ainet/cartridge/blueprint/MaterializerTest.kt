package sk.ainet.cartridge.blueprint

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import sk.ainet.cartridge.blueprint.core.DescriptorResolver
import sk.ainet.cartridge.blueprint.core.Documents
import sk.ainet.cartridge.blueprint.core.EffectiveLicense
import sk.ainet.cartridge.blueprint.core.InputResolver
import sk.ainet.cartridge.blueprint.core.LicenseGate
import sk.ainet.cartridge.blueprint.core.Materializer
import sk.ainet.cartridge.blueprint.core.PackDescriptor
import sk.ainet.cartridge.blueprint.core.Selection
import sk.ainet.cartridge.blueprint.core.SourceFetcher
import sk.ainet.cartridge.blueprint.core.TemplateCheck
import sk.ainet.cartridge.blueprint.model.MaterializationException
import sk.ainet.data.source.CachePolicy
import sk.ainet.data.source.DataSourceException
import sk.ainet.data.source.DataSourceRequest
import sk.ainet.data.source.DataSourceResolver
import sk.ainet.data.source.JvmDataSourceResolver
import java.io.File
import java.security.Signature
import java.util.Base64
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import sk.ainet.cartridge.pack.SpecSchema
import sk.ainet.cartridge.pack.Digests
import sk.ainet.cartridge.pack.CanonicalJson
import sk.ainet.cartridge.blueprint.core.require

class MaterializerTest {

    private fun materialize(f: Fixture, key: String? = null, toolsUsed: Map<String, String> = emptyMap()): Materializer.Result {
        val blueprint = Documents.blueprint(f.blueprintFile)
        val profile = Documents.profile(f.profileFile)
        val fetcher = SourceFetcher(File(f.root, "cache"))
        val fetched = Selection.sources(blueprint.value, profile.value).associate { it.name to fetcher.fetch(it) }
        return Materializer(blueprint, profile, fetched, f.productMap, "test-materializer@0", toolsUsed)
            .materialize(File(f.root, "out/pack"), key)
    }

    // --- the descriptor before the pack, the template before the profile, the tools as they ran -------

    @Test
    fun `the descriptor resolved ahead of the pack is the one the pack gets`() {
        // An input with its own license: the effective license, and with it the descriptor, depends on it.
        val f = Fixture(inputLicense = "proprietary")
        val ahead = PackDescriptor.resolve(Documents.blueprint(f.blueprintFile), Documents.profile(f.profileFile))
        val result = materialize(f)
        assertEquals(result.descriptor, ahead.descriptor)
        assertEquals("proprietary", ahead.effectiveLicense)
        assertEquals(
            File(result.packDir, "descriptor.json").readText(),
            Documents.json.encodeToString(JsonObject.serializer(), ahead.descriptor) + "\n",
        )
    }

    @Test
    fun `a template value the descriptor schema rejects is found without a profile`() {
        val f = Fixture()
        assertEquals(emptyList(), TemplateCheck.violations(Documents.blueprint(f.blueprintFile).value))

        f.blueprintFile.writeText(f.blueprintFile.readText().replace("\"modality\":\"text\"", "\"modality\":\"vector\""))
        val blueprint = Documents.blueprint(f.blueprintFile)   // the blueprint schema still accepts it
        val found = TemplateCheck.violations(blueprint.value)
        assertEquals(1, found.size, found.toString())
        assertContains(found.single(), "target 'cpu-arm64': /modality")
        val e = assertFailsWith<MaterializationException> { TemplateCheck.require(blueprint) }
        assertContains(e.message!!, "descriptor_template")
    }

    @Test
    fun `a template that is complete only with its flavor is checked with it`() {
        // Model and weights belong to the flavor, and so does a field the descriptor requires.
        val base = Documents.blueprint(Fixture(withGermanFlavor = true).blueprintFile).value
        fun withFlavorModality(modality: String) = base.copy(
            descriptorTemplate = JsonObject(base.descriptorTemplate - "modality"),
            outputs = base.outputs.filter { it.flavor != null || it.role !in setOf("model", "weights") },
            flavors = base.flavors.map {
                it.copy(descriptorOverrides = JsonObject(it.descriptorOverrides!! + ("modality" to JsonPrimitive(modality))))
            },
        )
        assertEquals(emptyList(), TemplateCheck.violations(withFlavorModality("text")))
        assertContains(TemplateCheck.violations(withFlavorModality("vector")).single(), "target 'cpu-arm64', flavor 'de': /modality")
    }

    @Test
    fun `provenance records the tool version a step reported, and the result names the substitution`() {
        val pinned = materialize(Fixture())
        assertEquals(emptyList(), pinned.substitutedTools)

        val result = materialize(Fixture(), toolsUsed = mapOf("compiler" to "3.12.1", "plugin" to "0.1.0"))
        val toolchain = result.manifest["provenance"]!!.jsonObject["materialization"]!!.jsonObject["toolchain"]!!.jsonObject
        assertEquals("3.12.1", toolchain["compiler"]!!.jsonPrimitive.content)
        assertEquals("0.1.0", toolchain["plugin"]!!.jsonPrimitive.content)
        assertEquals(listOf(Materializer.SubstitutedTool("compiler", "3.11.0", "3.12.1")), result.substitutedTools)

        val e = assertFailsWith<MaterializationException> { materialize(Fixture(), toolsUsed = mapOf("linker" to "1")) }
        assertContains(e.message!!, "does not declare")
    }

    // --- the spec's own worked example ----------------------------------------------------------------

    @Test
    fun `spec worked blueprint and profile load and match`() {
        val dir = File(javaClass.getResource("/spec-examples")!!.toURI())
        val blueprint = Documents.blueprint(File(dir, "nlu-functiongemma-270m-iree.blueprint.json"))
        val profile = Documents.profile(File(dir, "nlu-functiongemma-270m-iree.vulkan-arm64.profile.json"))
        assertEquals("nlu-functiongemma-270m-iree", blueprint.value.id)
        assertEquals(listOf("weights", "tokenizer"), Selection.sources(blueprint.value, profile.value).map { it.name })
        // The example profile pins a placeholder digest, so the match must be refused — same version, different bytes.
        val e = assertFailsWith<MaterializationException> { Documents.requireMatch(blueprint, profile) }
        assertContains(e.message!!, "digest mismatch")
    }

    @Test
    fun `schema violations are reported with their location`() {
        val f = Fixture()
        f.blueprintFile.writeText(f.blueprintFile.readText().replace(""""io":{""", """"performance":{"measured_on":"nope"},"io":{"""))
        val e = assertFailsWith<MaterializationException> { Documents.blueprint(f.blueprintFile) }
        assertContains(e.message!!, "descriptor_template")
    }

    // --- licensing --------------------------------------------------------------------------------------

    @Test
    fun `acceptance-required source without acceptance stops before any fetch`() {
        val f = Fixture(accept = false)
        val blueprint = Documents.blueprint(f.blueprintFile).value
        val profile = Documents.profile(f.profileFile).value
        val e = assertFailsWith<MaterializationException> { LicenseGate.check(blueprint, profile) }
        assertContains(e.message!!, "Toy Terms of Use")
        assertContains(e.message!!, "will not accept a license for you")
    }

    @Test
    fun `acceptance must name the exact license`() {
        val f = Fixture()
        f.profileFile.writeText(f.profileFile.readText().replace(""""license":"Toy Terms of Use"""", """"license":"Some Other Terms""""))
        assertFailsWith<MaterializationException> {
            LicenseGate.check(Documents.blueprint(f.blueprintFile).value, Documents.profile(f.profileFile).value)
        }
    }

    @Test
    fun `effective license states every obligation and never hides a proprietary input`() {
        assertEquals("MIT", EffectiveLicense.compute("MIT", listOf("MIT")))
        assertEquals("MIT AND Apache-2.0", EffectiveLicense.compute("MIT", listOf("Apache-2.0", "MIT")))
        assertEquals("MIT AND LicenseRef-Gemma-Terms-of-Use", EffectiveLicense.compute("MIT", listOf("Gemma Terms of Use")))
        assertEquals("proprietary", EffectiveLicense.compute("MIT", listOf("Gemma Terms of Use", "proprietary")))
        assertEquals("NOASSERTION", EffectiveLicense.compute("MIT", listOf("NOASSERTION", "proprietary")))
    }

    // --- fetching ---------------------------------------------------------------------------------------

    @Test
    fun `fetch verifies digests and refuses changed bytes`() {
        val f = Fixture()
        val source = Documents.blueprint(f.blueprintFile).value.source("weights")!!
        val fetcher = SourceFetcher(File(f.root, "cache"))

        val first = fetcher.fetch(source).getValue("model.bin")
        assertEquals(Digests.sha256(f.weights), Digests.sha256(first))

        f.weights.appendBytes(byteArrayOf(42))          // the "publisher" changed the file at the same revision
        val e = assertFailsWith<MaterializationException> { fetcher.fetch(source) }
        assertContains(e.message!!, "Digest mismatch")
        assertContains(e.message!!, "do not proceed")
    }

    @Test
    fun `a mirror changes where bytes come from, never which bytes`() {
        val f = Fixture()
        val source = Documents.blueprint(f.blueprintFile).value.source("weights")!!
        val mirror = File(f.root, "mirror").apply { mkdirs() }
        f.weights.copyTo(File(mirror, "model.bin"))
        f.weights.delete()                                 // only the mirror has it now
        val ok = SourceFetcher(File(f.root, "cache"), mirrors = mapOf("weights" to mirror.toURI().toString())).fetch(source)
        assertEquals(source.files.single().digest, Digests.sha256(ok.getValue("model.bin")))

        File(mirror, "model.bin").writeText("tampered")
        assertFailsWith<MaterializationException> {
            SourceFetcher(File(f.root, "cache2"), mirrors = mapOf("weights" to mirror.toURI().toString())).fetch(source)
        }
    }

    @Test
    fun `requests use skainet hf uris pinned to the revision, and plain http is refused`() {
        val f = Fixture()
        val source = Documents.blueprint(f.blueprintFile).value.source("weights")!!.copy(uri = "hf://org/model", revision = "abc123")
        val fetcher = SourceFetcher(File(f.root, "cache"))
        assertEquals("hf://org/model@abc123/model.bin", fetcher.requestUri(source, source.files.single()))
        assertEquals(
            "https://mirror.example.org/m/model.bin",
            SourceFetcher(File(f.root, "cache"), mirrors = mapOf("weights" to "https://mirror.example.org/m/")).requestUri(source, source.files.single()),
        )
        val e = assertFailsWith<MaterializationException> { fetcher.requestUri(source.copy(uri = "http://insecure.example/x"), source.files.single()) }
        assertContains(e.message!!, "plain http is not fetched")
        assertFailsWith<MaterializationException> { fetcher.requestUri(source, source.files.single().copy(path = "../outside.bin")) }
    }

    @Test
    fun `a hugging face model page is refused as a source, a resolve url is a valid mirror`() {
        val f = Fixture()
        val source = Documents.blueprint(f.blueprintFile).value.source("weights")!!.copy(uri = "hf://org/model", revision = "abc123")
        val file = source.files.single()
        val fetcher = SourceFetcher(File(f.root, "cache"))
        for (page in listOf("https://huggingface.co/org/model", "https://huggingface.co/org/model/")) {
            val e = assertFailsWith<MaterializationException> { fetcher.requestUri(source.copy(uri = page), file) }
            assertContains(e.message!!, "hf://org/model")
        }
        assertEquals(
            "https://huggingface.co/org/model/resolve/abc123/model.bin",
            SourceFetcher(File(f.root, "cache"), mirrors = mapOf("weights" to "https://huggingface.co/org/model/resolve/abc123"))
                .requestUri(source, file),
        )
    }

    @Test
    fun `a stale cache entry is refreshed once, offline builds never touch the network`() {
        val f = Fixture()
        val source = Documents.blueprint(f.blueprintFile).value.source("weights")!!.copy(uri = "hf://org/model", revision = "abc123")
        val policies = mutableListOf<CachePolicy>()
        val real = JvmDataSourceResolver(File(f.root, "cache"))
        val resolver = object : DataSourceResolver {
            override suspend fun resolve(request: DataSourceRequest) = run {
                policies += request.cachePolicy
                when (request.cachePolicy) {
                    CachePolicy.Use -> throw DataSourceException("SHA-256 mismatch for ${request.uri}: expected x, actual y")
                    CachePolicy.Offline -> throw DataSourceException("No cached artifact available for offline source: ${request.uri}")
                    else -> real.resolve(DataSourceRequest(f.weights.path, expectedSha256 = request.expectedSha256))
                }
            }
        }
        val fetched = SourceFetcher(resolver).fetch(source).getValue("model.bin")
        assertEquals(listOf(CachePolicy.Use, CachePolicy.Refresh), policies)
        assertEquals(Digests.sha256(f.weights), Digests.sha256(fetched))

        policies.clear()
        val e = assertFailsWith<MaterializationException> { SourceFetcher(resolver, offline = true).fetch(source) }
        assertEquals(listOf(CachePolicy.Offline), policies)
        assertContains(e.message!!, "the build is offline")
    }

    // --- materialization --------------------------------------------------------------------------------

    @Test
    fun `materializes a schema-valid, signed pack_dir whose manifest names the blueprint`() {
        val f = Fixture(inputLicense = "proprietary")
        val (privatePem, publicKey) = Fixture.keyPair()
        val result = materialize(f, privatePem)
        val pack = result.packDir

        assertEquals(
            setOf("descriptor.json", "manifest.json", "artifacts/runtime/libtoy-ctg.so", "artifacts/model/prefill.vmfb",
                "artifacts/model/decode.vmfb", "artifacts/weights/model.bin", "artifacts/tokenizer/tokenizer.json",
                "artifacts/other/tool-catalog.json"),
            pack.walkTopDown().filter { it.isFile }.map { it.relativeTo(pack).invariantSeparatorsPath }.toSet(),
        )

        val descriptor = result.descriptor
        assertEquals("nlu-toy-iree-cpu-arm64", descriptor["id"]!!.jsonPrimitive.content)
        assertEquals("1.2.3", descriptor["version"]!!.jsonPrimitive.content)
        assertEquals("proprietary", descriptor["license"]!!.jsonPrimitive.content)
        assertTrue(SpecSchema.DESCRIPTOR.violations(descriptor).isEmpty())

        val manifest = result.manifest
        assertTrue(SpecSchema.MANIFEST.violations(manifest).isEmpty())
        assertEquals(CanonicalJson.sha256(descriptor), manifest["descriptor_digest"]!!.jsonPrimitive.content)
        val provenance = manifest["provenance"]!!.jsonObject
        assertEquals(Digests.sha256(f.blueprintFile), provenance["blueprint"]!!.jsonObject["digest"]!!.jsonPrimitive.content)
        assertEquals(Digests.sha256(f.profileFile), provenance["materialization"]!!.jsonObject["profile_digest"]!!.jsonPrimitive.content)
        assertEquals("3.11.0", provenance["materialization"]!!.jsonObject["toolchain"]!!.jsonObject["compiler"]!!.jsonPrimitive.content)
        assertTrue(provenance["inputs"]!!.jsonArray.any { it.jsonObject["name"]!!.jsonPrimitive.content == "input:tool-catalog" })

        // Every artifact on disk matches its manifest entry; licenses trace through derived_from.
        val artifacts = manifest["artifacts"]!!.jsonArray.map { it.jsonObject }
        for (a in artifacts) {
            val file = File(pack, a["path"]!!.jsonPrimitive.content)
            assertEquals(Digests.sha256(file), a["digest"]!!.jsonPrimitive.content, a["path"].toString())
            assertEquals(file.length(), a["size"]!!.jsonPrimitive.content.toLong())
        }
        fun licenseOf(path: String) = artifacts.single { it["path"]!!.jsonPrimitive.content == path }["license"]!!.jsonPrimitive.content
        assertEquals("MIT", licenseOf("artifacts/runtime/libtoy-ctg.so"))
        assertEquals("Toy Terms of Use", licenseOf("artifacts/model/prefill.vmfb"))
        assertEquals("proprietary", licenseOf("artifacts/other/tool-catalog.json"))

        // The signature is the spec's construction: Ed25519 over the ASCII hex digest of the canonical unsigned manifest.
        val sig = manifest["signatures"]!!.jsonArray.single().jsonObject
        val unsigned = JsonObject(manifest.filterKeys { it != "signatures" })
        val message = CanonicalJson.sha256(unsigned).removePrefix("sha256:").toByteArray(Charsets.US_ASCII)
        val verifier = Signature.getInstance("Ed25519").apply { initVerify(publicKey); update(message) }
        assertTrue(verifier.verify(Base64.getDecoder().decode(sig["signature"]!!.jsonPrimitive.content)))
        assertEquals("test-key", sig["keyid"]!!.jsonPrimitive.content)
    }

    @Test
    fun `without a key the manifest is written unsigned and says so`() {
        val result = materialize(Fixture())
        assertFalse(result.signed)
        assertFalse("signatures" in result.manifest)
        assertEquals("MIT AND LicenseRef-Toy-Terms-of-Use", result.manifest["effective_license"]!!.jsonPrimitive.content)
    }

    @Test
    fun `performance is never invented`() {
        val e = assertFailsWith<MaterializationException> { materialize(Fixture(measurements = false)) }
        assertContains(e.message!!, "MEASURED")
        assertContains(e.message!!, "reference_measurements")
    }

    @Test
    fun `inputs are validated against the schema the blueprint declares`() {
        val f = Fixture()
        f.catalog.writeText("""{"functions":[]}""")
        val e = assertFailsWith<MaterializationException> { materialize(f) }
        assertContains(e.message!!, "tool-catalog")
        assertContains(e.message!!, "does not conform")
    }

    @Test
    fun `a step task sees an input exactly as the materializer does`() {
        val f = Fixture()
        val resolved = InputResolver.resolve(Documents.blueprint(f.blueprintFile), Documents.profile(f.profileFile))
        assertEquals(f.catalog.canonicalFile, resolved.getValue("tool-catalog").file)
        assertEquals(Digests.sha256(f.catalog), resolved.getValue("tool-catalog").digest)

        f.catalog.writeText("""{"functions":[]}""")
        val e = assertFailsWith<MaterializationException> {
            InputResolver.resolve(Documents.blueprint(f.blueprintFile), Documents.profile(f.profileFile))
        }
        assertContains(e.message!!, "does not conform")
    }

    @Test
    fun `train and calibrate are step kinds a blueprint may declare`() {
        val f = Fixture()
        f.blueprintFile.writeText(
            f.blueprintFile.readText().replace(
                """"steps":[""",
                """"steps":[{"id":"fit","kind":"train","tool":"compiler","uses":["weights","tool-catalog"],"produces":["fitted"],"params":{"seed":7}},""" +
                    """{"id":"cal","kind":"calibrate","tool":"compiler","uses":["fitted","tool-catalog"],"produces":["calibration"],"params":{"seed":7}},""",
            ),
        )
        val kinds = Documents.blueprint(f.blueprintFile).value.steps.map { it.kind }
        assertTrue("train" in kinds && "calibrate" in kinds)
    }

    @Test
    fun `a selected flavor brings its source, its artifact and its descriptor flavor`() {
        val base = materialize(Fixture(withGermanFlavor = true))
        assertFalse(File(base.packDir, "artifacts/weights/de/model.bin").exists())
        assertFalse("flavors" in base.descriptor)

        val de = materialize(Fixture(withGermanFlavor = true, selectFlavors = listOf("de")))
        assertTrue(File(de.packDir, "artifacts/weights/de/model.bin").isFile)
        val flavor = (de.descriptor["flavors"] as JsonArray).single().jsonObject
        assertEquals("nlu-toy-iree-cpu-arm64-de", flavor["id"]!!.jsonPrimitive.content)
        assertEquals(listOf("de"), de.manifest["provenance"]!!.jsonObject["materialization"]!!.jsonObject["flavors"]!!.jsonArray.map { it.jsonPrimitive.content })
    }

    /**
     * The fixture with every model and weights output moved into the `de` flavor: a blueprint without a base model.
     * The flavor overrides the model and the languages; the template keeps an attribute the merge must not lose.
     */
    private fun flavorOnly(flavorMeasurements: String = ""): Fixture {
        val f = Fixture(withGermanFlavor = true, selectFlavors = listOf("de"))
        val bp = Json.parseToJsonElement(f.blueprintFile.readText()).jsonObject.toMutableMap()
        val template = bp.getValue("descriptor_template").jsonObject.toMutableMap()
        template["attributes"] = Json.parseToJsonElement("""{"languages":[],"window_s":4}""")
        template["model"] = Json.parseToJsonElement("""{"name":"toy","checkpoint":"toy/base-en"}""")
        bp["descriptor_template"] = JsonObject(template)
        bp["flavors"] = Json.parseToJsonElement(
            """[{"id":"de","sources":["weights-de"],"descriptor_overrides":{"attributes":{"languages":["de"]},"model":{"checkpoint":"toy/de"}}}]""",
        )
        bp["outputs"] = JsonArray(bp.getValue("outputs").jsonArray.map { o ->
            val role = o.jsonObject["role"]!!.jsonPrimitive.content
            if (role == "model" || role == "weights") JsonObject(o.jsonObject + ("flavor" to JsonPrimitive("de"))) else o
        })
        f.blueprintFile.writeText(JsonObject(bp).toString())
        if (flavorMeasurements.isNotEmpty()) {
            f.profileFile.writeText(f.profileFile.readText().replace(
                """"measurements":{"performance":{"latency_p50_ms":12.5,"measured_on":"synthetic test device"}}""",
                """"measurements":{"performance":{"latency_p50_ms":12.5,"measured_on":"synthetic test device"},"flavors":{"de":$flavorMeasurements}}""",
            ))
        }
        return f
    }

    @Test
    fun `without a base model a lone flavor describes the pack itself`() {
        val d = materialize(flavorOnly()).descriptor
        // deep merge: the flavor's checkpoint over the template's, the template's name kept; languages replaced
        assertEquals("toy/de", d["model"]!!.jsonObject["checkpoint"]!!.jsonPrimitive.content)
        assertEquals("toy", d["model"]!!.jsonObject["name"]!!.jsonPrimitive.content)
        val attributes = d["attributes"]!!.jsonObject
        assertEquals(listOf("de"), attributes["languages"]!!.jsonArray.map { it.jsonPrimitive.content })
        assertEquals("4", attributes["window_s"]!!.jsonPrimitive.content)
        // no second identity for the same contents
        assertFalse("flavors" in d)
    }

    @Test
    fun `a lone flavor's own measurements become the pack's`() {
        val d = materialize(flavorOnly("""{"performance":{"latency_p50_ms":30,"measured_on":"synthetic test device, de"}}""")).descriptor
        assertEquals("30", d["performance"]!!.jsonObject["latency_p50_ms"]!!.jsonPrimitive.content)
    }

    @Test
    fun `the descriptor declares the spec version the materializer implements, and a pinned measurement is valid in it`() {
        val f = Fixture()
        val plain = """"measurements":{"performance":{"latency_p50_ms":12.5,"measured_on":"synthetic test device"}}"""
        assertTrue(plain in f.profileFile.readText())
        f.profileFile.writeText(f.profileFile.readText().replace(
            plain,
            """"measurements":{"performance":{"latency_p50_ms":12.5,"measured_on":"synthetic test device",""" +
                """"latency_scope":"one call, cartridge alone",""" +
                """"measured_with":{"cartridge_version":"1.2.3","run":{"id":"run-1","date":"2026-12-01"}}}}""",
        ))
        val d = materialize(f).descriptor
        assertEquals(DescriptorResolver.SPEC_VERSION, d["spec_version"]!!.jsonPrimitive.content)
        assertEquals("0.6", DescriptorResolver.SPEC_VERSION)
        assertEquals("run-1", d["performance"]!!.jsonObject["measured_with"]!!.jsonObject["run"]!!.jsonObject["id"]!!.jsonPrimitive.content)
    }

    @Test
    fun `quality is unmeasured unless the profile measured it, and the pack lists its flavors' languages`() {
        val de = materialize(Fixture(withGermanFlavor = true, selectFlavors = listOf("de")))
        val quality = de.descriptor["quality"]!!.jsonObject
        assertEquals(true, quality["unmeasured"]!!.jsonPrimitive.content.toBoolean())
        assertTrue("harness" in quality)
        // The fixture's flavor overrides attributes.languages to ["de"]; the top level must list it too.
        assertEquals(listOf("en", "de"), de.descriptor["attributes"]!!.jsonObject["languages"]!!.jsonArray.map { it.jsonPrimitive.content })
    }

    @Test
    fun `a profile for another blueprint version is refused`() {
        val f = Fixture()
        f.profileFile.writeText(f.profileFile.readText().replace(""""version":"0.1.0"""", """"version":"0.2.0""""))
        val e = assertFailsWith<MaterializationException> { materialize(f) }
        assertContains(e.message!!, "nlu-toy-iree@0.2.0")
    }
}
