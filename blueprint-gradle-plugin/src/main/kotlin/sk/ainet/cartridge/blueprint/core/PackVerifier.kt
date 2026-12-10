package sk.ainet.cartridge.blueprint.core

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject
import sk.ainet.cartridge.blueprint.model.MaterializationException
import java.io.File
import java.security.KeyFactory
import java.security.PublicKey
import java.security.Signature
import java.security.spec.X509EncodedKeySpec
import java.util.Base64

/**
 * The check a host makes before it loads a pack (spec, "Integrity": recompute every artifact digest, recompute the
 * manifest digest, check the signatures against keys the host already holds). It reads files only: nothing from the
 * pack is loaded or run.
 *
 * A pack passes when
 *  - `manifest.json` and `descriptor.json` fit their schemas and name the same cartridge;
 *  - the manifest's `descriptor_digest` is the digest of the descriptor;
 *  - every artifact exists inside the pack with the size and digest the manifest lists;
 *  - the pack holds no file the manifest does not list (dot-prefixed entries at the root are ignored, ADR-012);
 *  - one artifact has role `runtime`;
 *  - at least one signature is by a trusted key and verifies, and no signature that names a trusted key fails.
 */
object PackVerifier {

    data class Report(val id: String, val version: String, val artifacts: Int, val verifiedKeyIds: List<String>)

    /** [trustedKeys]: keyid → public key, the host's trust store for this cartridge. */
    fun verify(packDir: File, trustedKeys: Map<String, PublicKey>): Report {
        val problems = mutableListOf<String>()
        val manifestFile = File(packDir, "manifest.json")
        val descriptorFile = File(packDir, "descriptor.json")
        for (f in listOf(manifestFile, descriptorFile)) {
            if (!f.isFile) throw MaterializationException("Not a pack: ${packDir.path} has no ${f.name}")
        }
        val manifest = parse(manifestFile)
        val descriptor = parse(descriptorFile)
        problems += SpecSchema.MANIFEST.violations(manifest).map { "manifest.json $it" }
        problems += SpecSchema.DESCRIPTOR.violations(descriptor).map { "descriptor.json $it" }
        if (problems.isNotEmpty()) fail(packDir, problems)   // the checks below read fields the schemas guarantee

        for (field in listOf("id", "version")) {
            if (manifest[field] != descriptor[field]) problems += "manifest and descriptor disagree on `$field`"
        }
        manifest.string("descriptor_digest")?.let {
            if (it != CanonicalJson.sha256(descriptor)) problems += "descriptor.json does not have the manifest's descriptor_digest"
        }

        val root = packDir.canonicalFile
        val artifacts = (manifest.getValue("artifacts") as JsonArray).map { it.jsonObject }
        val listed = mutableSetOf<File>()
        for (a in artifacts) {
            val path = a.string("path")!!
            val file = File(root, path).canonicalFile
            if (!file.path.startsWith(root.path + File.separator)) { problems += "artifact '$path' is outside the pack"; continue }
            listed += file
            when {
                !file.isFile -> problems += "artifact '$path' is missing"
                file.length() != (a.getValue("size") as JsonPrimitive).content.toLong() -> problems += "artifact '$path' has another size than the manifest lists"
                Digests.sha256(file) != a.string("digest") -> problems += "artifact '$path' does not have the manifest's digest"
            }
        }
        if (artifacts.none { it.string("role") == "runtime" }) problems += "no artifact of role `runtime`"
        val ignored = root.listFiles().orEmpty().filter { it.name.startsWith(".") }.map { it.path }
        root.walkTopDown()
            .onEnter { dir -> dir == root || ignored.none { dir.path == it } }
            .filter { it.isFile && it !in listed && it.canonicalFile != manifestFile.canonicalFile && it.path !in ignored }
            .forEach { problems += "file '${it.relativeTo(root).invariantSeparatorsPath}' is not listed in the manifest" }

        val digestHex = CanonicalJson.sha256(JsonObject(manifest - "signatures")).removePrefix("sha256:").toByteArray(Charsets.US_ASCII)
        val verified = mutableListOf<String>()
        for (s in (manifest.getValue("signatures") as JsonArray).map { it.jsonObject }) {
            val keyId = s.string("keyid")!!
            val key = trustedKeys[keyId] ?: continue   // someone else's signature: neither trusted nor a failure
            val ok = try {
                Signature.getInstance("Ed25519").run {
                    initVerify(key)
                    update(digestHex)
                    verify(Base64.getDecoder().decode(s.string("signature")!!))
                }
            } catch (e: Exception) {
                false
            }
            if (ok) verified += keyId else problems += "the signature by trusted key '$keyId' does not verify"
        }
        if (verified.isEmpty() && problems.none { "signature" in it }) {
            problems += "no signature by a trusted key (trusted: ${trustedKeys.keys.sorted()})"
        }
        if (problems.isNotEmpty()) fail(packDir, problems)
        return Report(manifest.string("id")!!, manifest.string("version")!!, artifacts.size, verified)
    }

    /** An X.509 `-----BEGIN PUBLIC KEY-----` PEM, as `openssl pkey -pubout` writes it. */
    fun parsePublicKey(pem: String): PublicKey {
        val body = pem.lineSequence().map { it.trim() }.filter { it.isNotEmpty() && !it.startsWith("-----") }.joinToString("")
        if (body.isEmpty() || !pem.contains("BEGIN PUBLIC KEY")) {
            throw MaterializationException(
                "A trusted key is not a public-key PEM (`-----BEGIN PUBLIC KEY-----`). " +
                    "Write one with: openssl pkey -in key.pem -pubout -out key.pub",
            )
        }
        return try {
            KeyFactory.getInstance("Ed25519").generatePublic(X509EncodedKeySpec(Base64.getDecoder().decode(body)))
        } catch (e: Exception) {
            throw MaterializationException("A trusted key could not be read as an Ed25519 public key: ${e.message}", e)
        }
    }

    private fun parse(file: File): JsonObject = try {
        Documents.json.parseToJsonElement(file.readText()).jsonObject
    } catch (e: Exception) {
        throw MaterializationException("${file.path} is not a JSON object: ${e.message}", e)
    }

    private fun JsonObject.string(key: String): String? = (this[key] as? JsonPrimitive)?.takeIf { it.isString }?.content

    private fun fail(packDir: File, problems: List<String>): Nothing =
        throw MaterializationException("The pack ${packDir.path} does not verify:\n" + problems.joinToString("\n") { "  - $it" })
}
