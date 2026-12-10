package sk.ainet.cartridge.pack

import io.github.optimumcode.json.schema.ErrorCollector
import io.github.optimumcode.json.schema.JsonSchema
import kotlinx.serialization.json.JsonElement

/** The four spec schemas, bundled at the spec revision recorded in `schema/SOURCE.txt`. */
enum class SpecSchema(val resource: String) {
    BLUEPRINT("cartridge-blueprint.schema.json"),
    PROFILE("materialization-profile.schema.json"),
    DESCRIPTOR("cartridge-descriptor.schema.json"),
    MANIFEST("cartridge-manifest.schema.json"),
    ;

    private val schema: JsonSchema by lazy {
        val text = SpecSchema::class.java.getResourceAsStream("/sk/ainet/cartridge/pack/schema/$resource")
            ?.reader()?.use { it.readText() }
            ?: error("Bundled schema $resource is missing from the cartridge-pack jar")
        JsonSchema.fromDefinition(text)
    }

    /** Returns one line per violation, `<json pointer>: <message>`; empty when valid. */
    fun violations(instance: JsonElement): List<String> {
        val errors = mutableListOf<String>()
        schema.validate(instance, ErrorCollector { e -> errors += "${e.objectPath}: ${e.message}" })
        return errors
    }
}

/** A pack that is not what its manifest says, or a key or file of it that cannot be read. */
class PackException(message: String, cause: Throwable? = null) : RuntimeException(message, cause)
