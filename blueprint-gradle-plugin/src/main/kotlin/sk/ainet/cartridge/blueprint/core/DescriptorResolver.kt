package sk.ainet.cartridge.blueprint.core

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import sk.ainet.cartridge.blueprint.model.Blueprint
import sk.ainet.cartridge.blueprint.model.FlavorMeasurements
import sk.ainet.cartridge.blueprint.model.MaterializationException
import sk.ainet.cartridge.blueprint.model.Measurements
import sk.ainet.cartridge.blueprint.model.Profile
import sk.ainet.cartridge.pack.SpecSchema

/**
 * Step 7: template + what only a materialization knows = a schema-valid capability descriptor.
 * `measurements`, `performance` and `quality` come from the profile's measurements (or a `measure` step that
 * wrote them there) — never from the blueprint's `reference_measurements`. Where the first capability's task
 * profile has a KPI profile and the profile carries its baseline entry, `performance` and `quality` are derived
 * from that entry (ADR-020) and need not be written.
 */
object DescriptorResolver {
    const val SPEC_VERSION = "0.6"

    fun cartridgeId(blueprint: Blueprint, profile: Profile): String {
        val target = blueprint.target(profile.target)
        return profile.cartridge.id ?: target.cartridgeId ?: "${blueprint.id}-${target.id}"
    }

    /** Output roles that carry the model itself: a blueprint without a flavor-less one has no base model. */
    internal val MODEL_ROLES = setOf("model", "weights")

    /** [override] over [base]: objects merge key by key, recursively; anything else replaces. */
    internal fun deepMerge(base: JsonElement?, override: JsonElement): JsonElement =
        if (base is JsonObject && override is JsonObject) {
            JsonObject(LinkedHashMap<String, JsonElement>(base).apply { override.forEach { (k, v) -> put(k, deepMerge(base[k], v)) } })
        } else {
            override
        }

    /** The descriptor schema's explicit "not measured" form: `unmeasured` plus which harness would measure it. */
    internal val UNMEASURED_QUALITY: JsonObject = buildJsonObject {
        put("unmeasured", JsonPrimitive(true))
        put("harness", JsonPrimitive("none run at materialization — supply measurements.quality in the profile"))
    }

    fun resolve(blueprint: Blueprint, profile: Profile, effectiveLicense: String): JsonObject {
        val target = blueprint.target(profile.target)
        val measurements = profile.measurements ?: Measurements()

        val fields = LinkedHashMap<String, JsonElement>()
        fields["spec_version"] = JsonPrimitive(SPEC_VERSION)
        fields["id"] = JsonPrimitive(cartridgeId(blueprint, profile))
        fields["version"] = JsonPrimitive(profile.cartridge.version)
        fields.putAll(blueprint.descriptorTemplate)
        fields["license"] = JsonPrimitive(effectiveLicense)
        fields["target"] = target.target
        target.requirements?.let { fields["requirements"] = it }
        // A variant target's descriptor deltas (deep-merged, so attributes merge key by key); the
        // profile's overrides below still have the last word.
        target.descriptorOverrides?.forEach { (k, v) -> fields[k] = deepMerge(fields[k], v) }
        var entries = measurements.entries
        var performance = measurements.performance
        var quality = measurements.quality

        // A blueprint whose model and weights all belong to flavors has no base model: with exactly one flavor
        // selected, that flavor IS the pack, so it describes the top level (deep-merged over the template, its own
        // measurements over the profile's) instead of standing next to a template model the pack does not contain.
        val selected = blueprint.flavors.filter { it.id in profile.flavors }
        val hasBaseModel = blueprint.outputs.any { it.flavor == null && it.role in MODEL_ROLES }
        val packIsFlavor = selected.size == 1 && !hasBaseModel
        if (packIsFlavor) {
            val flavor = selected.single()
            flavor.descriptorOverrides?.forEach { (k, v) -> fields[k] = deepMerge(fields[k], v) }
            measurements.flavors[flavor.id]?.let { m ->
                if (m.entries.isNotEmpty()) entries = m.entries
                m.performance?.let { performance = it }
                m.quality?.let { quality = it }
            }
        }
        profile.descriptorOverrides?.forEach { (k, v) -> fields[k] = v }

        val id = (fields.getValue("id") as JsonPrimitive).content
        val capabilities = (fields["capabilities"] as? JsonArray)?.filterIsInstance<JsonObject>() ?: emptyList()
        val projected = MeasurementRules.project(capabilities, entries, performance, quality, "Descriptor $id")
        if (entries.isNotEmpty()) fields["measurements"] = JsonArray(entries)
        fields["performance"] = projected.performance ?: throw MaterializationException(
            "No `performance` for the descriptor. It must be MEASURED on the artifacts this materialization " +
                "produced, on the device `measured_on` names — supply a baseline entry with numbers under " +
                "`measurements.entries`, or `measurements.performance`, in the profile (or run the blueprint's " +
                "`measure` step). A blueprint's reference_measurements are an expectation and are never copied " +
                "into a descriptor.",
        )
        // The descriptor schema requires `quality`. Unmeasured is a legitimate, explicit state (the spec's honesty
        // rule) — what is never legitimate is a number that was not measured on these artifacts.
        fields["quality"] = projected.quality ?: UNMEASURED_QUALITY

        val flavors = if (packIsFlavor) emptyList() else selected.map { flavor ->
            val m = measurements.flavors[flavor.id] ?: FlavorMeasurements()
            val flavorId = "$id-${flavor.id}"
            val p = MeasurementRules.project(capabilities, m.entries, m.performance, m.quality, "Flavor $flavorId")
            buildJsonObject {
                put("id", JsonPrimitive(flavorId))
                flavor.descriptorOverrides?.forEach { (k, v) -> put(k, v) }
                if (m.entries.isNotEmpty()) put("measurements", JsonArray(m.entries))
                p.performance?.let { put("performance", it) }
                // A flavor with entries of its own does not inherit the base quality: it states its own, measured or not.
                (p.quality ?: UNMEASURED_QUALITY.takeIf { m.entries.isNotEmpty() })?.let { put("quality", it) }
            }
        }
        if (flavors.isNotEmpty()) {
            fields["flavors"] = JsonArray(flavors)
            // What the pack as a whole offers is the union of its flavors: attributes.languages at the top level
            // lists every selected flavor's languages, so a loader can pick a flavor without reading them all.
            val languages = flavors.flatMap { f ->
                (f["attributes"] as? JsonObject)?.get("languages")?.let { it as? JsonArray }?.map { it } ?: emptyList()
            }.distinct()
            if (languages.isNotEmpty()) {
                val attrs = (fields["attributes"] as? JsonObject)?.toMutableMap() ?: LinkedHashMap()
                val existing = (attrs["languages"] as? JsonArray)?.toList() ?: emptyList()
                attrs["languages"] = JsonArray((existing + languages).distinct())
                fields["attributes"] = JsonObject(attrs)
            }
        }

        val descriptor = JsonObject(fields)
        SpecSchema.DESCRIPTOR.require(descriptor, "The resolved descriptor for ${fields["id"]}")
        MeasurementRules.require(descriptor, "The resolved descriptor for ${fields["id"]}")
        return descriptor
    }
}
