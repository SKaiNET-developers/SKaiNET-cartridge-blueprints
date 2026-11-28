package sk.ainet.cartridge.classification.smartturn

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** The spec's blueprint MUST NOTs, enforced on this module's own tree, and the pins this recipe depends on. */
class BlueprintBoundaryTest {
    private val dir = File(System.getProperty("blueprint.dir"))
    private val tracked = dir.walkTopDown().onEnter { it.name !in setOf("build", ".gradle", ".kotlin") }.filter { it.isFile }.toList()
    private val bp = Json.parseToJsonElement(File(dir, "blueprint.json").readText()).jsonObject
    private fun list(name: String): List<JsonObject> = bp.getValue(name).jsonArray.map { it.jsonObject }
    private fun JsonObject.text(name: String): String = getValue(name).jsonPrimitive.content

    @Test
    fun `no weights, compiled models, recordings, datasets or built runtimes in the tree`() {
        val forbidden = setOf("pt", "pth", "safetensors", "gguf", "onnx", "vmfb", "irpa", "mlir", "so", "dylib", "dll", "bin", "zip", "wav", "flac", "mp3", "parquet", "npy", "f32")
        val offenders = tracked.filter { it.extension.lowercase() in forbidden }
        assertTrue(offenders.isEmpty(), "a blueprint carries no model artifacts and no data: $offenders")
    }

    @Test
    fun `no C sources — the native runtime is a released artifact`() {
        val offenders = tracked.filter { it.extension.lowercase() in setOf("c", "cc", "cpp", "h", "cmake") || it.name == "CMakeLists.txt" }
        assertTrue(offenders.isEmpty(), "the runtime comes from SKaiNET-transformers, not from here: $offenders")
    }

    @Test
    fun `the library makes no turn decision`() {
        // ADR-003: a cartridge returns the signal. Thresholds and what to do about them are the host's.
        val terms = Regex("""(?i)\b(threshold|endOfTurn|shouldRespond|interrupt)\b""")
        val hits = File(dir, "src/commonMain").walkTopDown().filter { it.extension == "kt" }.flatMap { f ->
            f.readLines().mapIndexedNotNull { i, line -> if (terms.containsMatchIn(line) && !line.trim().startsWith("*") && !line.trim().startsWith("//")) "${f.name}:${i + 1}: ${line.trim()}" else null }
        }.toList()
        assertTrue(hits.isEmpty(), hits.joinToString("\n"))
    }

    @Test
    fun `the sources are pinned by revision and digest, with the license read at that revision`() {
        val sources = list("sources")
        assertEquals(listOf("smart-turn-onnx", "encoder-whisper-tiny"), sources.map { it.text("name") })
        assertEquals(listOf("BSD-2-Clause", "Apache-2.0"), sources.map { it.text("license") })
        for (s in sources) {
            val revision = s.text("revision")
            assertTrue(Regex("[0-9a-f]{40}").matches(revision), "revision must be a commit id, not a branch")
            assertTrue(s.text("license_url").contains(revision), "license_url pinned to the revision")
            for (f in s.getValue("files").jsonArray.map { it.jsonObject }) assertTrue(Regex("sha256:[0-9a-f]{64}").matches(f.text("digest")))
        }
    }

    @Test
    fun `the descriptor declares the contract the code implements`() {
        val template = bp.getValue("descriptor_template").jsonObject
        val io = template.getValue("io").jsonObject
        assertEquals("classification", template.text("task"))
        assertEquals("classification/v1", template.getValue("attributes").jsonObject.text("task_profile"))
        assertEquals(listOf(TurnWindow.MEL_BINS, TurnWindow.MEL_FRAMES), io.getValue("input").jsonObject.getValue("shape").jsonArray.map { it.jsonPrimitive.content.toInt() })
        assertEquals(listOf(TurnLogits.labels.size), io.getValue("output").jsonObject.getValue("shape").jsonArray.map { it.jsonPrimitive.content.toInt() })
        val frontend = template.getValue("attributes").jsonObject.getValue("frontend").jsonObject
        assertEquals(TurnWindow.SAMPLE_RATE_HZ, frontend.text("sample_rate_hz").toInt())
        assertEquals(TurnWindow.SECONDS, frontend.text("window_seconds").toInt())
        assertEquals(TurnWindow.MEL_FRAMES, frontend.text("frames").toInt())
    }

    @Test
    fun `the parity tolerance in the recipe is the one the test applies`() {
        val parity = list("verification").single { it.text("id") == "upstream-parity" }
        assertEquals(1e-3, parity.text("tolerance").toDouble())
    }

    @Test
    fun `the example profiles select what the recipe can build and carry no measurements`() {
        val targets = list("targets").map { it.text("id") }.toSet()
        val profiles = File(dir, "profiles").listFiles { f -> f.extension == "json" }!!.sortedBy { it.name }
        assertTrue(profiles.isNotEmpty())
        for (file in profiles) {
            val profile = Json.parseToJsonElement(file.readText()).jsonObject
            val blueprint = profile.getValue("blueprint").jsonObject
            assertEquals(bp.text("id"), blueprint.text("id"), file.name)
            assertEquals(bp.text("version"), blueprint.text("version"), file.name)
            assertTrue(profile.text("target") in targets, "${file.name}: unknown target")
            val flavor = profile.getValue("flavors").jsonArray.map { it.jsonPrimitive.content }.single()
            assertTrue(flavor in list("flavors").map { it.text("id") }, "${file.name}: unknown flavor $flavor")
            // A trained flavor is trained on the materializing party's data, named with its license.
            val dataset = profile["inputs"]?.jsonObject?.get("dataset")?.jsonObject
            if (flavor == "upstream-v3-2") assertTrue(dataset == null, "${file.name}: the upstream flavor needs no dataset")
            else assertTrue(dataset != null && "license" in dataset, "${file.name}: flavor $flavor needs the dataset input and its license")
            // Performance is measured on the materializing party's device; an example must not suggest numbers.
            assertTrue("measurements" !in profile, "${file.name}: an example profile carries no measurements")
        }
    }

    @Test
    fun `the weights are packed once, inside the compiled module`() {
        val outputs = list("outputs")
        assertTrue(outputs.none { it.text("role") == "weights" }, "the module folds the weights; a second copy would double the pack")
        for (flavor in list("flavors").map { it.text("id") }) {
            assertEquals(1, outputs.count { it.text("role") == "model" && it["flavor"]?.jsonPrimitive?.content == flavor }, flavor)
        }
        assertEquals(1, outputs.count { it.text("role") == "runtime" })
    }

    @Test
    fun `example data is pinned by revision and digest, and its license is one the blueprint names`() {
        val sources = File(dir, "samples").listFiles { f -> f.name.endsWith(".source.json") }!!.toList()
        assertTrue(sources.isNotEmpty(), "samples/ holds no data source")
        val dataset = list("inputs").single { it.text("name") == "dataset" }.text("description")
        for (file in sources) {
            val source = Json.parseToJsonElement(file.readText()).jsonObject
            assertTrue(Regex("[0-9a-f]{40}").matches(source.text("revision")), "${file.name}: revision is not a commit")
            assertTrue(source.text("license") in dataset, "${file.name}: license ${source.text("license")} is not what the dataset input describes")
            val files = source.getValue("files").jsonArray.map { it.jsonObject }
            assertTrue(files.isNotEmpty())
            for (f in files) {
                assertTrue(Regex("sha256:[0-9a-f]{64}").matches(f.text("digest")), "${file.name}: ${f.text("path")} has no SHA-256")
                assertTrue(f.text("split") in setOf("train", "dev", "test"))
            }
        }
    }
}
