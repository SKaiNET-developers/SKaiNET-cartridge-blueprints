package sk.ainet.cartridge.blueprint.core

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.doubleOrNull
import sk.ainet.cartridge.blueprint.model.MaterializationException

/**
 * A KPI profile of the spec (ADR-020), as far as the materializer needs it: which condition is the baseline and
 * which KPI each `performance` / `quality` field is a projection of. Names, conditions and required KPIs are
 * checked by the descriptor schema; the definitions stay in the bundled `kpis.json`.
 */
class KpiProfile(val taskProfile: String, val task: String, val baselineCondition: String, val projection: Map<String, String>) {
    companion object {
        /** Task profiles whose `kpis.json` is bundled, at the spec revision recorded in cartridge-pack's `schema/SOURCE.txt`. */
        private val BUNDLED = listOf("asr/v1")

        private val profiles: Map<String, KpiProfile> by lazy {
            BUNDLED.associateWith { id ->
                val text = KpiProfile::class.java.getResourceAsStream("/sk/ainet/cartridge/blueprint/kpis/$id/kpis.json")
                    ?.reader()?.use { it.readText() }
                    ?: error("Bundled KPI profile $id is missing from the plugin jar")
                val json = Json.parseToJsonElement(text) as JsonObject
                KpiProfile(
                    taskProfile = json.string("task_profile") ?: id,
                    task = json.string("task") ?: error("KPI profile $id names no task"),
                    baselineCondition = (json["baseline"] as JsonObject).string("condition") ?: error("KPI profile $id names no baseline condition"),
                    projection = (json["projection"] as? JsonObject)?.mapValues { (it.value as JsonPrimitive).content } ?: emptyMap(),
                )
            }
        }

        /** Null for a task profile without a KPI profile: its `performance` and `quality` stay written by hand. */
        fun of(taskProfile: String?): KpiProfile? = taskProfile?.let { profiles[it] }
    }
}

private fun JsonObject.string(key: String): String? = (this[key] as? JsonPrimitive)?.takeIf { it.isString }?.content
private fun JsonObject.obj(key: String): JsonObject? = this[key] as? JsonObject
private fun JsonObject.objects(key: String): List<JsonObject> = (this[key] as? JsonArray)?.filterIsInstance<JsonObject>() ?: emptyList()

/** Numbers are equal by value (300 and 300.0), everything else by structure. */
private fun same(a: JsonElement, b: JsonElement): Boolean {
    val x = (a as? JsonPrimitive)?.takeIf { !it.isString }?.doubleOrNull
    val y = (b as? JsonPrimitive)?.takeIf { !it.isString }?.doubleOrNull
    return if (x != null && y != null) x == y else a == b
}

/**
 * The ADR-020 rules a JSON Schema cannot express, for a resolved descriptor, and the derivation of `performance` and
 * `quality` from a baseline measurement entry. Everything a schema can express is left to the descriptor schema.
 */
object MeasurementRules {

    /** The baseline entry of the first capability, with its KPI profile; null when there is nothing to project. */
    private fun baseline(capabilities: List<JsonObject>, entries: List<JsonObject>): Pair<KpiProfile, JsonObject>? {
        val kpiProfile = KpiProfile.of(capabilities.firstOrNull()?.string("task_profile")) ?: return null
        val entry = entries.firstOrNull {
            it.string("task_profile") == kpiProfile.taskProfile && it.string("condition") == kpiProfile.baselineCondition
        } ?: return null
        return kpiProfile to entry
    }

    private fun kpis(entry: JsonObject): JsonObject = entry.obj("kpis") ?: JsonObject(emptyMap())

    /** `performance` and `quality` of one identity, as far as measurement entries decide them. */
    data class Projected(val performance: JsonObject?, val quality: JsonObject?)

    /**
     * Derives `performance` and `quality` from the baseline entry among [entries]. What the profile wrote by hand
     * ([performance], [quality]) is kept where the baseline does not decide a field, and refused where it states a
     * projected field differently, or states one the baseline did not measure. Without a baseline entry both are
     * returned unchanged.
     */
    fun project(capabilities: List<JsonObject>, entries: List<JsonObject>, performance: JsonObject?, quality: JsonObject?, what: String): Projected {
        val (kpiProfile, entry) = baseline(capabilities, entries) ?: return Projected(performance, quality)
        val measured = kpis(entry)
        val from = "the ${kpiProfile.taskProfile} baseline entry (condition ${kpiProfile.baselineCondition})"
        val out = mapOf("performance" to LinkedHashMap<String, JsonElement>(performance ?: emptyMap()), "quality" to LinkedHashMap<String, JsonElement>(quality ?: emptyMap()))
        val derived = mutableSetOf<String>()

        fun set(block: String, field: String, value: JsonElement) {
            val target = out.getValue(block)
            val written = target[field]
            if (written != null && !same(written, value)) {
                throw MaterializationException(
                    "$what: `$block.$field` is $written in the profile, but $from gives $value. " +
                        "`$block` is derived from that entry: remove the field from the profile, or correct the entry.",
                )
            }
            target[field] = value
        }

        for ((path, kpi) in kpiProfile.projection) {
            val (block, field) = path.split('.', limit = 2).let { it[0] to it[1] }
            val value = measured[kpi]
            if (value != null) {
                set(block, field, value)
                derived += block
            } else if (field in out.getValue(block)) {
                throw MaterializationException(
                    "$what: the profile states `$block.$field`, but $from does not measure `$kpi`. " +
                        "`$block.$field` is that KPI: measure it in the baseline entry, or remove the field.",
                )
            }
        }
        // What a derived block says about its run comes from the entry too: one run, stated once.
        for (block in derived) {
            entry["measured_on"]?.let { set(block, "measured_on", it) }
            entry["measured_with"]?.let { set(block, "measured_with", it) }
        }
        if ("performance" in derived) entry["methodology"]?.let { set("performance", "methodology", it) }
        if ("quality" in derived) {
            val pin = entry.obj("measured_with")
            val dataset = pin?.obj("dataset") ?: throw MaterializationException(
                "$what: $from states a quality KPI without `measured_with.dataset`. A quality number names the data it was measured on.",
            )
            dataset["id"]?.let { set("quality", "dataset", it) }
            dataset["digest"]?.let { set("quality", "dataset_digest", it) }
            pin.obj("run")?.get("harness")?.let { set("quality", "harness", it) }
        }
        return Projected(
            performance = out.getValue("performance").takeIf { it.isNotEmpty() }?.let(::JsonObject),
            quality = out.getValue("quality").takeIf { it.isNotEmpty() }?.let(::JsonObject),
        )
    }

    /**
     * One line per violation of the rules a schema cannot express; empty when the descriptor follows them. For a
     * finished descriptor, from whatever tool: the materializer runs it on what it resolved, a conformance check
     * on what it is given. The descriptor is expected to be schema-valid already.
     */
    fun violations(descriptor: JsonObject): List<String> {
        val out = mutableListOf<String>()
        val capabilities = descriptor.objects("capabilities")
        val task = descriptor.string("task")
        if (capabilities.isNotEmpty() && capabilities.first().string("task") != task) {
            out += "/capabilities/0/task: is '${capabilities.first().string("task")}', but the first capability names the top-level task '$task'"
        }
        capabilities.forEachIndexed { i, c ->
            val kpiProfile = KpiProfile.of(c.string("task_profile"))
            if (kpiProfile != null && kpiProfile.task != c.string("task")) {
                out += "/capabilities/$i: task profile ${kpiProfile.taskProfile} serves task '${kpiProfile.task}', not '${c.string("task")}'"
            }
        }
        val known = capabilities.mapNotNull { it.string("task_profile") }.toSet()

        fun entries(at: String, entries: List<JsonObject>) {
            val seen = mutableSetOf<Pair<String?, String?>>()
            entries.forEachIndexed { i, e ->
                val taskProfile = e.string("task_profile")
                val condition = e.string("condition")
                if (taskProfile !in known) {
                    out += "$at/$i/task_profile: '$taskProfile' is not a task profile of `capabilities` (${known.joinToString().ifEmpty { "none stated" }})"
                }
                if (!seen.add(taskProfile to condition)) {
                    out += "$at/$i: a second entry for $taskProfile under condition '$condition'; the latest measurement replaces the earlier one"
                }
                val unmeasured = (e["unmeasured"] as? JsonArray)?.mapNotNull { (it as? JsonPrimitive)?.content } ?: emptyList()
                (kpis(e).keys intersect unmeasured.toSet()).forEach { out += "$at/$i: KPI '$it' is both measured and listed as unmeasured" }
            }
        }

        fun agreement(at: String, entries: List<JsonObject>, blocks: Map<String, JsonObject?>) {
            val (kpiProfile, entry) = baseline(capabilities, entries) ?: return
            val measured = kpis(entry)
            for ((path, kpi) in kpiProfile.projection) {
                val (block, field) = path.split('.', limit = 2).let { it[0] to it[1] }
                if (block !in blocks) continue
                val stated = blocks.getValue(block)?.get(field)
                val value = measured[kpi]
                when {
                    value != null && stated == null -> out += "$at/$block/$field: absent, but the ${kpiProfile.taskProfile} baseline entry measures $kpi = $value"
                    value != null && !same(stated!!, value) -> out += "$at/$block/$field: is $stated, but the ${kpiProfile.taskProfile} baseline entry measures $kpi = $value"
                    value == null && stated != null -> out += "$at/$block/$field: is $stated, but the ${kpiProfile.taskProfile} baseline entry does not measure $kpi"
                }
            }
        }

        val rootEntries = descriptor.objects("measurements")
        entries("/measurements", rootEntries)
        val blockNames = listOf("performance", "quality")
        agreement("", rootEntries, blockNames.associateWith { descriptor.obj(it) })
        // A flavor's field replaces the base field in full (ADR-014). A flavor is checked on the blocks it states
        // itself, against its own entries when it has them: a block it leaves to the base was checked there, and
        // a flavor has no way to state "no performance" next to an unmeasured baseline of its own.
        descriptor.objects("flavors").forEachIndexed { i, flavor ->
            if ("measurements" in flavor) entries("/flavors/$i/measurements", flavor.objects("measurements"))
            agreement(
                "/flavors/$i",
                if ("measurements" in flavor) flavor.objects("measurements") else rootEntries,
                blockNames.filter { it in flavor }.associateWith { flavor.obj(it) },
            )
        }
        return out
    }

    fun require(descriptor: JsonObject, what: String) {
        val v = violations(descriptor)
        if (v.isNotEmpty()) {
            throw MaterializationException("$what breaks the measurement rules of the spec (ADR-020):\n" + v.joinToString("\n") { "  - $it" })
        }
    }
}
