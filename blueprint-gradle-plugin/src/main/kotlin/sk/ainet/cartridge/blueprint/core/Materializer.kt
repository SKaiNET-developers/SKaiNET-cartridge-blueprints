package sk.ainet.cartridge.blueprint.core

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import sk.ainet.cartridge.blueprint.model.Blueprint
import sk.ainet.cartridge.blueprint.model.MaterializationException
import sk.ainet.cartridge.blueprint.model.Output
import sk.ainet.cartridge.blueprint.model.Profile
import java.io.File
import java.time.Instant
import java.time.temporal.ChronoUnit
import sk.ainet.cartridge.pack.SpecSchema
import sk.ainet.cartridge.pack.Digests
import sk.ainet.cartridge.pack.CanonicalJson

/**
 * Steps 4 and 7–10 of materialization (blueprints.adoc): validate inputs, resolve the descriptor, compute
 * the effective license, pack the `pack_dir` (ADR-012) with a manifest that names the blueprint, and sign it.
 *
 * Everything between fetching and packing — convert, quantize, export, compile, build-runtime — is model- and
 * backend-specific and runs as ordinary build tasks; this class only sees their results as named [products].
 */
class Materializer(
    private val blueprint: Loaded<Blueprint>,
    private val profile: Loaded<Profile>,
    /** source name → (file path in the source → verified local file), as returned by [SourceFetcher]. */
    private val fetched: Map<String, Map<String, File>>,
    /** step product name → the file or directory a build task produced. */
    private val products: Map<String, File>,
    private val materializerId: String,
    /**
     * tool name → the version a step of this build actually ran, where the build script reported one. A tool
     * nobody reported is recorded with the version the blueprint pins.
     */
    private val toolsUsed: Map<String, String> = emptyMap(),
    private val now: () -> Instant = Instant::now,
) {
    private val bp get() = blueprint.value
    private val pf get() = profile.value

    /** A tool whose version in this build is not the one the blueprint pins. */
    data class SubstitutedTool(val name: String, val pinned: String, val used: String)

    data class Result(
        val packDir: File,
        val descriptor: JsonObject,
        val manifest: JsonObject,
        val signed: Boolean,
        /** Recorded in the manifest's provenance with the version used; the caller should say so. */
        val substitutedTools: List<SubstitutedTool> = emptyList(),
    )

    /** What provenance records: the pinned version of every tool, replaced by the reported one where there is one. */
    private val toolchainUsed: Map<String, String> = run {
        val unknown = toolsUsed.keys - bp.toolchain.keys
        if (unknown.isNotEmpty()) {
            throw MaterializationException(
                "The build reports versions for tools the blueprint's `toolchain` does not declare: $unknown " +
                    "(declared: ${bp.toolchain.keys})",
            )
        }
        bp.toolchain.mapValues { (name, tool) -> toolsUsed[name] ?: tool.version }
    }

    fun materialize(packDir: File, privateKeyPem: String?): Result {
        val resolved = PackDescriptor.resolve(blueprint, profile)
        val inputs = resolved.inputs
        val outputs = resolved.outputs.keys
        val upstreamOf = resolved.outputs
        val effective = resolved.effectiveLicense
        val descriptor = resolved.descriptor

        if (packDir.exists()) packDir.deleteRecursively()
        packDir.mkdirs()

        val artifacts = mutableListOf<JsonObject>()
        val descriptorFile = File(packDir, "descriptor.json").apply { writeText(Documents.json.encodeToString(JsonObject.serializer(), descriptor) + "\n") }
        artifacts += artifact("descriptor", "descriptor.json", descriptorFile, bp.license, emptyList())

        for (output in outputs) {
            val up = upstreamOf.getValue(output)
            val license = if (up.isEmpty()) bp.license else EffectiveLicense.compute(up.first().license, up.drop(1).map { it.license })
            for ((relPath, src) in place(output, inputs)) {
                val dest = File(packDir, relPath).canonicalFile
                if (!dest.path.startsWith(packDir.canonicalPath + File.separator)) {
                    throw MaterializationException("Output path '$relPath' escapes the pack_dir")
                }
                dest.parentFile.mkdirs()
                src.copyTo(dest, overwrite = true)
                artifacts += artifact(output.role, relPath, dest, license, up)
            }
        }
        if (artifacts.none { it["role"] == JsonPrimitive("runtime") }) {
            throw MaterializationException(
                "The pack_dir has no artifact of role `runtime`. A cartridge bundles the native runtime that " +
                    "implements the Runtime ABI (ADR-012); the blueprint's outputs must map one.",
            )
        }

        val unsigned = manifest(descriptor, effective, artifacts, inputs)
        val signing = pf.signing
        val manifest = when {
            signing == null || privateKeyPem == null -> unsigned
            else -> ManifestSigner.sign(unsigned, signing, privateKeyPem, now())
        }
        val signed = "signatures" in manifest
        // The schema requires `signatures`; an unsigned manifest is still checked for everything else.
        val checkable = if (signed) manifest else JsonObject(manifest + ("signatures" to JsonArray(listOf(PLACEHOLDER_SIGNATURE))))
        SpecSchema.MANIFEST.require(checkable, "The manifest for ${descriptor["id"]}")
        File(packDir, "manifest.json").writeText(Documents.json.encodeToString(JsonObject.serializer(), manifest) + "\n")
        val substituted = bp.toolchain.mapNotNull { (name, tool) ->
            toolchainUsed.getValue(name).takeIf { it != tool.version }?.let { SubstitutedTool(name, tool.version, it) }
        }
        return Result(packDir, descriptor, manifest, signed, substituted)
    }

    // --- outputs -----------------------------------------------------------------------------------

    /** What `from` names: a step product, else a supplied input, else (for a `fetch` product) the fetched source. */
    private fun locate(from: String, inputs: Map<String, ResolvedInput>): List<File> {
        products[from]?.let { return listOf(it) }
        inputs[from]?.let { return listOf(it.file) }
        for (step in bp.steps.filter { it.kind == "fetch" && it.uses.size == it.produces.size }) {
            val i = step.produces.indexOf(from)
            if (i >= 0) return fetched[step.uses[i]]?.values?.toList()
                ?: throw MaterializationException("Product '$from' is the fetched source '${step.uses[i]}', which was not fetched")
        }
        throw MaterializationException(
            "Output maps product '$from', but no build task registered it and it is neither an input nor a fetch product. " +
                "Register it in the build script: blueprint { product(\"$from\", <file or directory>) }",
        )
    }

    private fun place(output: Output, inputs: Map<String, ResolvedInput>): List<Pair<String, File>> {
        val files = locate(output.from, inputs).flatMap { f ->
            when {
                f.isDirectory -> f.walkTopDown().filter { it.isFile }.sortedBy { it.path }.map { it.relativeTo(f).invariantSeparatorsPath to it }.toList()
                f.isFile -> listOf(f.name to f)
                else -> throw MaterializationException("Product '${output.from}' does not exist: ${f.path}")
            }
        }
        if (files.isEmpty()) throw MaterializationException("Product '${output.from}' is empty")
        return if (output.path.endsWith("/")) {
            files.map { (rel, f) -> output.path + rel to f }
        } else {
            if (files.size != 1) {
                throw MaterializationException(
                    "Output path '${output.path}' names one file, but product '${output.from}' has ${files.size}. " +
                        "End the path with '/' to place a directory.",
                )
            }
            listOf(output.path to files.single().second)
        }
    }

    private fun artifact(role: String, path: String, file: File, license: String, upstream: List<PackDescriptor.Upstream>) = buildJsonObject {
        put("role", JsonPrimitive(role))
        put("path", JsonPrimitive(path))
        put("digest", JsonPrimitive(Digests.sha256(file)))
        put("size", JsonPrimitive(file.length()))
        put("license", JsonPrimitive(license))
        if (upstream.isNotEmpty()) {
            put("derived_from", buildJsonObject {
                put("source", JsonPrimitive(upstream.joinToString(", ") { it.label }))
                put("license", JsonPrimitive(upstream.map { it.license }.distinct().joinToString(" AND ")))
            })
        }
    }

    // --- manifest ----------------------------------------------------------------------------------

    private fun manifest(descriptor: JsonObject, effective: String, artifacts: List<JsonObject>, inputs: Map<String, ResolvedInput>) = buildJsonObject {
        put("schema_version", JsonPrimitive("2"))
        put("kind", JsonPrimitive("cartridge"))
        put("id", descriptor.getValue("id"))
        put("version", descriptor.getValue("version"))
        put("effective_license", JsonPrimitive(effective))
        put("descriptor_digest", JsonPrimitive(CanonicalJson.sha256(descriptor)))
        put("digest_alg", JsonPrimitive("sha256"))
        put("artifacts", JsonArray(artifacts))
        put("provenance", buildJsonObject {
            put("producer", JsonPrimitive(materializerId))
            put("built_at", JsonPrimitive(now().truncatedTo(ChronoUnit.SECONDS).toString()))
            put("inputs", JsonArray(
                Selection.sources(bp, pf).flatMap { s -> s.files.map { f -> provenanceInput("${s.name}/${f.path}", f.digest) } } +
                    inputs.map { (name, i) -> provenanceInput("input:$name", i.digest) },
            ))
            put("blueprint", buildJsonObject {
                put("id", JsonPrimitive(bp.id))
                put("version", JsonPrimitive(bp.version))
                put("digest", JsonPrimitive(blueprint.fileDigest))
                pf.blueprint.source?.let { put("source", it) }
            })
            put("materialization", buildJsonObject {
                put("profile_digest", JsonPrimitive(profile.fileDigest))
                put("target", JsonPrimitive(pf.target))
                if (pf.flavors.isNotEmpty()) put("flavors", JsonArray(pf.flavors.map(::JsonPrimitive)))
                put("toolchain", JsonObject(toolchainUsed.mapValues { JsonPrimitive(it.value) }))
                put("materializer", JsonPrimitive(materializerId))
            })
        })
    }

    private companion object {
        val PLACEHOLDER_SIGNATURE = buildJsonObject {
            put("keyid", JsonPrimitive("unsigned")); put("alg", JsonPrimitive("ed25519")); put("signer", JsonPrimitive("unsigned"))
            put("signature", JsonPrimitive("")); put("signed_at", JsonPrimitive("1970-01-01T00:00:00Z"))
        }
    }

    private fun provenanceInput(name: String, digest: String) = buildJsonObject {
        put("name", JsonPrimitive(name))
        put("digest", JsonPrimitive(digest))
    }
}
