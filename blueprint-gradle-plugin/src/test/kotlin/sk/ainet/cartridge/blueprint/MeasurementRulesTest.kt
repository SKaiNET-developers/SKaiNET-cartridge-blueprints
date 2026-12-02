package sk.ainet.cartridge.blueprint

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import sk.ainet.cartridge.blueprint.core.DescriptorResolver
import sk.ainet.cartridge.blueprint.core.Documents
import sk.ainet.cartridge.blueprint.core.MeasurementRules
import sk.ainet.cartridge.blueprint.core.SpecSchema
import sk.ainet.cartridge.blueprint.model.MaterializationException
import java.io.File
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** Spec 0.6, ADR-020: measurement entries in the profile, the derived `performance` / `quality`, and the rules a schema cannot express. */
class MeasurementRulesTest {

    private val pin = """{"cartridge_version":"1.2.3","device":"synthetic device","dataset":{"id":"toy-commands","version":"1.0.0","size":200,""" +
        """"digest":"sha256:${"0".repeat(63)}1"},"run":{"id":"run-1","date":"2026-12-01","harness":"toy-eval 1.0"}}"""

    private fun entry(kpis: String, unmeasured: String = "[]", condition: String = "pipeline", pinned: Boolean = true) =
        """{"task_profile":"asr/v1","condition":"$condition","kpis":$kpis,"unmeasured":$unmeasured""" +
            (if (pinned) ""","measured_on":"synthetic device, 2026-12-01","methodology":"toy run","measured_with":$pin""" else "") + "}"

    private val fullBaseline = entry("""{"wer":0.14,"stream_rtf":0.22,"eos_to_final_ms_p50":300,"eos_to_final_ms_p95":600}""")

    /** The fixture as a streaming speech recogniser with the capability `asr/v1`, and [measurements] as the profile's. */
    private fun asr(measurements: String, flavor: Boolean = false): Fixture {
        val f = Fixture(withGermanFlavor = flavor, selectFlavors = if (flavor) listOf("de") else emptyList())
        val bp = Json.parseToJsonElement(f.blueprintFile.readText()).jsonObject.toMutableMap()
        val template = bp.getValue("descriptor_template").jsonObject.toMutableMap()
        template["modality"] = JsonPrimitive("audio")
        template["task"] = JsonPrimitive("asr")
        template["capabilities"] = Json.parseToJsonElement("""[{"task":"asr","task_profile":"asr/v1"}]""")
        template["io"] = Json.parseToJsonElement(
            """{"mode":"streaming","input":{"dtype":"float32-pcm","shape":[null],"sample_rate_hz":16000},"output":{"dtype":"utf8","shape":[null]}}""",
        )
        bp["descriptor_template"] = JsonObject(template)
        f.blueprintFile.writeText(JsonObject(bp).toString())
        val plain = """"measurements":{"performance":{"latency_p50_ms":12.5,"measured_on":"synthetic test device"}}"""
        assertTrue(plain in f.profileFile.readText())
        f.profileFile.writeText(f.profileFile.readText().replace(plain, """"measurements":$measurements"""))
        return f
    }

    private fun resolve(f: Fixture): JsonObject =
        DescriptorResolver.resolve(Documents.blueprint(f.blueprintFile).value, Documents.profile(f.profileFile).value, "MIT")

    private fun JsonObject.number(block: String, field: String) = this[block]!!.jsonObject[field]!!.jsonPrimitive.content

    @Test
    fun `performance and quality are derived from the baseline entry`() {
        val d = resolve(asr("""{"entries":[$fullBaseline]}"""))
        assertEquals("0.6", d["spec_version"]!!.jsonPrimitive.content)
        assertEquals(1, d["measurements"]!!.jsonArray.size)
        assertEquals("0.22", d.number("performance", "rtf"))
        assertEquals("300", d.number("performance", "latency_p50_ms"))
        assertEquals("600", d.number("performance", "latency_p95_ms"))
        assertEquals("synthetic device, 2026-12-01", d.number("performance", "measured_on"))
        assertEquals("run-1", d["performance"]!!.jsonObject["measured_with"]!!.jsonObject["run"]!!.jsonObject["id"]!!.jsonPrimitive.content)
        assertEquals("0.14", d.number("quality", "wer"))
        assertEquals("toy-commands", d.number("quality", "dataset"))
        assertEquals("toy-eval 1.0", d.number("quality", "harness"))
        assertTrue(d.number("quality", "dataset_digest").startsWith("sha256:"))
    }

    @Test
    fun `a field the baseline does not decide is kept from the profile`() {
        val d = resolve(asr("""{"entries":[$fullBaseline],"performance":{"latency_scope":"end of speech to final transcript","rtf":0.22}}"""))
        assertEquals("end of speech to final transcript", d.number("performance", "latency_scope"))
        assertEquals("0.22", d.number("performance", "rtf"))
    }

    @Test
    fun `a hand-written number that disagrees with the baseline entry is refused`() {
        val e = assertFailsWith<MaterializationException> {
            resolve(asr("""{"entries":[$fullBaseline],"performance":{"rtf":0.6,"measured_on":"synthetic device, 2026-12-01"}}"""))
        }
        assertContains(e.message!!, "`performance.rtf` is 0.6")
    }

    @Test
    fun `a hand-written number for a KPI the baseline lists as unmeasured is refused`() {
        val baseline = entry("""{"wer":0.14,"eos_to_final_ms_p50":300,"eos_to_final_ms_p95":600}""", """["stream_rtf"]""")
        val e = assertFailsWith<MaterializationException> {
            resolve(asr("""{"entries":[$baseline],"performance":{"rtf":0.6,"measured_on":"synthetic device, 2026-12-01"}}"""))
        }
        assertContains(e.message!!, "does not measure `stream_rtf`")
    }

    @Test
    fun `a baseline that says nothing about a required KPI is refused`() {
        val e = assertFailsWith<MaterializationException> {
            resolve(asr("""{"entries":[${entry("""{"wer":0.14,"stream_rtf":0.22,"eos_to_final_ms_p50":300}""")}]}"""))
        }
        assertContains(e.message!!, "does not conform to cartridge-descriptor.schema.json")
    }

    @Test
    fun `a KPI name the profile does not define is refused`() {
        val baseline = entry("""{"wer":0.14,"stream_rtf":0.22,"eos_to_final_ms_p50":300,"eos_to_final_ms_p95":600,"speed":3}""")
        val e = assertFailsWith<MaterializationException> { resolve(asr("""{"entries":[$baseline]}""")) }
        assertContains(e.message!!, "does not conform to cartridge-descriptor.schema.json")
    }

    @Test
    fun `a baseline with every required KPI unmeasured is valid and leaves quality unmeasured`() {
        val baseline = entry("{}", """["wer","stream_rtf","eos_to_final_ms_p50","eos_to_final_ms_p95"]""", pinned = false)
        val d = resolve(asr("""{"entries":[$baseline],"performance":{"measured_on":"not measured"}}"""))
        assertEquals("true", d.number("quality", "unmeasured"))
        assertFalse("rtf" in d["performance"]!!.jsonObject)

        val e = assertFailsWith<MaterializationException> { resolve(asr("""{"entries":[$baseline]}""")) }
        assertContains(e.message!!, "No `performance`")
    }

    @Test
    fun `a flavor carries its own entries and what follows from them`() {
        val unmeasured = entry("{}", """["wer","stream_rtf","eos_to_final_ms_p50","eos_to_final_ms_p95"]""", pinned = false)
        val d = resolve(asr("""{"entries":[$fullBaseline],"flavors":{"de":{"entries":[$unmeasured]}}}""", flavor = true))
        val flavor = d["flavors"]!!.jsonArray.single().jsonObject
        assertEquals(1, flavor["measurements"]!!.jsonArray.size)
        assertEquals("true", flavor.number("quality", "unmeasured"))
        assertFalse("performance" in flavor)
        assertEquals("0.14", d.number("quality", "wer"))
    }

    @Test
    fun `two entries for one condition, and a KPI both measured and unmeasured, are refused`() {
        val twice = assertFailsWith<MaterializationException> { resolve(asr("""{"entries":[$fullBaseline,$fullBaseline]}""")) }
        assertContains(twice.message!!, "a second entry for asr/v1 under condition 'pipeline'")

        val both = entry("""{"wer":0.14,"stream_rtf":0.22,"eos_to_final_ms_p50":300,"eos_to_final_ms_p95":600}""", """["wer"]""")
        val e = assertFailsWith<MaterializationException> { resolve(asr("""{"entries":[$both]}""")) }
        assertContains(e.message!!, "KPI 'wer' is both measured and listed as unmeasured")
    }

    // --- a finished descriptor, as a conformance check sees it --------------------------------------------

    private fun example(): JsonObject =
        Json.parseToJsonElement(File(javaClass.getResource("/spec-examples/asr-measurements.descriptor.json")!!.toURI()).readText()).jsonObject

    private fun JsonObject.with(key: String, value: JsonElement) = JsonObject(this + (key to value))

    @Test
    fun `the spec's example descriptor follows the rules`() {
        val d = example()
        assertEquals(emptyList(), SpecSchema.DESCRIPTOR.violations(d))
        assertEquals(emptyList(), MeasurementRules.violations(d))
    }

    @Test
    fun `performance that disagrees with the baseline entry is a violation`() {
        val d = example()
        val v = MeasurementRules.violations(d.with("performance", d["performance"]!!.jsonObject.with("rtf", JsonPrimitive(0.9))))
        assertEquals(1, v.size)
        assertContains(v.single(), "/performance/rtf: is 0.9")

        val missing = MeasurementRules.violations(d.with("quality", Json.parseToJsonElement("""{"unmeasured":true,"harness":"x"}""")))
        assertContains(missing.single(), "/quality/wer: absent")
    }

    @Test
    fun `capabilities and entries have to fit each other`() {
        val d = example()
        val otherTask = MeasurementRules.violations(d.with("task", JsonPrimitive("nlu")))
        assertTrue(otherTask.any { "first capability names the top-level task" in it })

        val none = MeasurementRules.violations(JsonObject(d - "capabilities"))
        assertTrue(none.any { "is not a task profile of `capabilities`" in it })

        val wrongProfile = MeasurementRules.violations(d.with("capabilities", Json.parseToJsonElement("""[{"task":"nlu","task_profile":"asr/v1"}]""")))
        assertTrue(wrongProfile.any { "serves task 'asr'" in it })

        val entries = d["measurements"]!!.jsonArray
        val twice = MeasurementRules.violations(d.with("measurements", JsonArray(entries + entries.first())))
        assertTrue(twice.any { "a second entry" in it })
    }
}
