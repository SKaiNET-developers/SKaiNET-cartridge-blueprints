package sk.ainet.cartridge.retrieval.turbovec

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The spec's blueprint MUST NOTs, enforced on this module's own tree and on its twin's recipe: the Rust blueprint
 * has no Kotlin of its own to hold a test, and the two recipes must keep describing the same pack.
 */
class BlueprintBoundaryTest {
    private val dir = File(System.getProperty("blueprint.dir"))
    private val twinDir = File(dir.parentFile, "retrieval-turbovec-rust")
    private fun tracked(root: File) =
        root.walkTopDown().onEnter { it.name !in setOf("build", ".gradle", ".kotlin", "target") }.filter { it.isFile }.toList()

    private fun recipe(root: File) = Json.parseToJsonElement(File(root, "blueprint.json").readText()).jsonObject

    @Test
    fun `no index, corpus, compiled model or built runtime in either tree`() {
        val forbidden = setOf("tvim", "f32", "safetensors", "gguf", "onnx", "vmfb", "so", "a", "dylib", "dll", "bin", "zip", "npy", "klib")
        val offenders = (tracked(dir) + tracked(twinDir)).filter { it.extension.lowercase() in forbidden }
        assertTrue(offenders.isEmpty(), "a blueprint carries no built artifacts: $offenders")
    }

    @Test
    fun `no application, device or organization vocabulary`() {
        val terms = Regex("""(?i)\b(intent|command|fleet|customer|tenant)\b""")
        val hits = File(dir, "src").walkTopDown().filter { it.extension == "kt" && it.path.contains("Main") }.flatMap { f ->
            f.readLines().mapIndexedNotNull { i, line -> if (terms.containsMatchIn(line)) "${f.name}:${i + 1}: ${line.trim()}" else null }
        }.toList()
        assertTrue(hits.isEmpty(), hits.joinToString("\n"))
    }

    @Test
    fun `sources are pinned and licensed, and the template states nothing materialization resolves`() {
        for (root in listOf(dir, twinDir)) {
            val bp = recipe(root)
            for (s in bp.getValue("sources").jsonArray.map { it.jsonObject }) {
                assertTrue(Regex("[0-9a-f]{40}").matches(s.getValue("revision").jsonPrimitive.content), "${root.name}: revision must be a commit id")
                assertTrue(s.containsKey("license_url"), "${root.name}: license_url says where the license was verified")
                assertEquals("allowed", s.getValue("redistribution").jsonPrimitive.content)
                for (f in s.getValue("files").jsonArray) assertTrue(f.jsonObject.getValue("digest").jsonPrimitive.content.startsWith("sha256:"))
            }
            val template = bp.getValue("descriptor_template").jsonObject
            for (k in listOf("performance", "quality", "target", "id", "version", "license")) {
                assertTrue(k !in template, "${root.name}: descriptor_template must not contain '$k'")
            }
            val roles = bp.getValue("outputs").jsonArray.map { it.jsonObject.getValue("role").jsonPrimitive.content }
            assertEquals(1, roles.count { it == "runtime" }, "${root.name}: one runtime library that implements the ABI")
        }
    }

    @Test
    fun `both recipes describe the same pack to a host`() {
        val mine = recipe(dir).getValue("descriptor_template").jsonObject
        val twin = recipe(twinDir).getValue("descriptor_template").jsonObject
        for (k in listOf("family", "modality", "task", "io", "execution_mode")) assertEquals(twin[k], mine[k], "descriptor_template.$k")
        val shared = listOf("top_k", "embedding_dimensions", "bit_width", "index_artifact")
        for (k in shared) assertEquals(twin.getValue("attributes").jsonObject[k], mine.getValue("attributes").jsonObject[k], "attributes.$k")
        fun checks(bp: kotlinx.serialization.json.JsonObject) =
            bp.getValue("verification").jsonArray.map { it.jsonObject.getValue("id").jsonPrimitive.content }
        assertEquals(checks(recipe(twinDir)), checks(recipe(dir)), "both packs are held to the same checks")
    }

    @Test
    fun `the example profiles claim nothing measured and accept nothing`() {
        for (root in listOf(dir, twinDir)) {
            val profile = Json.parseToJsonElement(File(root, "profiles/example.cpu-x86-64.json").readText()).jsonObject
            assertTrue("measurements" !in profile && "license_acceptance" !in profile, root.name)
            assertEquals("cpu-x86-64", profile.getValue("target").jsonPrimitive.content)
        }
    }
}
