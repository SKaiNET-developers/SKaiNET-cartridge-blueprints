package sk.ainet.cartridge.blueprint.core

import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import sk.ainet.cartridge.blueprint.model.Blueprint
import sk.ainet.cartridge.blueprint.model.MaterializationException
import sk.ainet.cartridge.pack.SpecSchema

/**
 * What a blueprint's `descriptor_template` already makes invalid, before any profile exists.
 *
 * The blueprint schema treats the template as an open object, so a value the descriptor schema rejects (a
 * `modality` outside the enum, a malformed `io`) would otherwise surface only when a descriptor is resolved, which
 * takes a profile with measurements. Here the template is completed with placeholders for what only a
 * materialization knows and checked against the descriptor schema, once per target and per pack shape.
 */
object TemplateCheck {

    /** Set by the materializer or measured, never by the template: their violations say nothing about the recipe. */
    private val NOT_THE_TEMPLATES = listOf("/spec_version", "/id", "/version", "/license", "/performance", "/quality", "/measurements")

    private val PLACEHOLDER_PERFORMANCE = buildJsonObject { put("measured_on", JsonPrimitive("not measured: template check")) }

    /** One line per violation, `<which pack>: <json pointer>: <message>`; empty when the template is sound. */
    fun violations(blueprint: Blueprint): List<String> {
        val hasBaseModel = blueprint.outputs.any { it.flavor == null && it.role in DescriptorResolver.MODEL_ROLES }
        // Without a base model a lone flavor is the pack (see DescriptorResolver): the template is then complete
        // only together with that flavor's overrides.
        val shapes: List<Pair<String, JsonObject?>> =
            if (hasBaseModel || blueprint.flavors.isEmpty()) listOf("" to null)
            else blueprint.flavors.map { ", flavor '${it.id}'" to it.descriptorOverrides }
        val found = LinkedHashSet<String>()
        for (target in blueprint.targets) {
            for ((shape, flavorOverrides) in shapes) {
                val fields = LinkedHashMap<String, JsonElement>()
                fields["spec_version"] = JsonPrimitive(DescriptorResolver.SPEC_VERSION)
                fields["id"] = JsonPrimitive(target.cartridgeId ?: "${blueprint.id}-${target.id}")
                fields["version"] = JsonPrimitive("0.0.0")
                fields.putAll(blueprint.descriptorTemplate)
                fields["license"] = JsonPrimitive(blueprint.license)
                fields["target"] = target.target
                target.requirements?.let { fields["requirements"] = it }
                target.descriptorOverrides?.forEach { (k, v) -> fields[k] = DescriptorResolver.deepMerge(fields[k], v) }
                flavorOverrides?.forEach { (k, v) -> fields[k] = DescriptorResolver.deepMerge(fields[k], v) }
                // What the resolver writes when the profile measured nothing beyond the required minimum.
                fields["performance"] = PLACEHOLDER_PERFORMANCE
                fields["quality"] = DescriptorResolver.UNMEASURED_QUALITY
                fields.remove("measurements")
                SpecSchema.DESCRIPTOR.violations(JsonObject(fields))
                    .filter { line -> NOT_THE_TEMPLATES.none { line.startsWith("$it:") || line.startsWith("$it/") } }
                    .forEach { found += "target '${target.id}'$shape: $it" }
            }
        }
        return found.toList()
    }

    fun require(blueprint: Loaded<Blueprint>) {
        val v = violations(blueprint.value)
        if (v.isNotEmpty()) {
            throw MaterializationException(
                "Blueprint ${blueprint.file.name}: `descriptor_template` cannot produce a descriptor that conforms to " +
                    "cartridge-descriptor.schema.json:\n" + v.joinToString("\n") { "  - $it" },
            )
        }
    }
}
