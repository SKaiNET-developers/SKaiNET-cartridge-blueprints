package sk.ainet.cartridge.host

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonObject
import sk.ainet.cartridge.pack.CanonicalJson
import sk.ainet.cartridge.pack.Digests
import java.io.File
import java.nio.file.Files
import java.security.KeyPair
import java.security.KeyPairGenerator
import java.security.Signature
import java.util.Base64

/**
 * A signed pack around the test cartridge (src/test/c/stub_cartridge.c), written the way the spec describes one:
 * descriptor.json, artifacts/runtime/<library>, manifest.json signed with a key made for the test.
 */
class StubPack(library: String = "libstub.so", descriptorText: String = File(System.getProperty("stub.descriptor")).readText()) {
    val keys: KeyPair = KeyPairGenerator.getInstance("Ed25519").generateKeyPair()
    val dir: File = Files.createTempDirectory("stub-pack").toFile()
    val trusted get() = mapOf(KEY_ID to keys.public)

    init {
        File(dir, "descriptor.json").writeText(descriptorText)
        val runtime = File(dir, "artifacts/runtime/$library").apply { parentFile.mkdirs() }
        File(System.getProperty("stub.dir"), library).copyTo(runtime)
        writeManifest(listOf("descriptor" to "descriptor.json", "runtime" to "artifacts/runtime/$library"))
    }

    /** Writes and signs a manifest over [artifacts] (role to path) as the files are now. */
    fun writeManifest(artifacts: List<Pair<String, String>>) {
        val descriptor = Json.parseToJsonElement(File(dir, "descriptor.json").readText()).jsonObject
        val unsigned = buildJsonObject {
            put("schema_version", JsonPrimitive("2"))
            put("kind", JsonPrimitive("cartridge"))
            put("id", descriptor.getValue("id"))
            put("version", descriptor.getValue("version"))
            put("effective_license", JsonPrimitive("MIT"))
            put("descriptor_digest", JsonPrimitive(CanonicalJson.sha256(descriptor)))
            put("digest_alg", JsonPrimitive("sha256"))
            put("artifacts", JsonArray(artifacts.map { (role, path) ->
                val file = File(dir, path)
                buildJsonObject {
                    put("role", JsonPrimitive(role))
                    put("path", JsonPrimitive(path))
                    put("digest", JsonPrimitive(Digests.sha256(file)))
                    put("size", JsonPrimitive(file.length()))
                    put("license", JsonPrimitive("MIT"))
                }
            }))
            put("provenance", buildJsonObject {
                put("producer", JsonPrimitive("cartridge-host-jvm tests"))
                put("built_at", JsonPrimitive("2026-12-10T00:00:00Z"))
                put("inputs", JsonArray(emptyList()))
            })
        }
        val signature = Signature.getInstance("Ed25519").run {
            initSign(keys.private)
            update(CanonicalJson.sha256(unsigned).removePrefix("sha256:").toByteArray(Charsets.US_ASCII))
            sign()
        }
        val manifest = JsonObject(unsigned + ("signatures" to JsonArray(listOf(buildJsonObject {
            put("keyid", JsonPrimitive(KEY_ID))
            put("alg", JsonPrimitive("ed25519"))
            put("signer", JsonPrimitive("test"))
            put("signature", JsonPrimitive(Base64.getEncoder().encodeToString(signature)))
            put("signed_at", JsonPrimitive("2026-12-10T00:00:00Z"))
        }))))
        File(dir, "manifest.json").writeText(Json.encodeToString(JsonObject.serializer(), manifest))
    }

    companion object {
        const val KEY_ID = "test-key"
    }
}
