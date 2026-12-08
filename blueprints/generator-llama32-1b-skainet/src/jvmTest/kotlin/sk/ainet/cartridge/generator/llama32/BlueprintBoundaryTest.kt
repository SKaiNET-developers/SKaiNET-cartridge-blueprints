package sk.ainet.cartridge.generator.llama32

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File
import kotlin.test.Test
import kotlin.test.assertTrue

/** The spec's blueprint MUST NOTs, enforced on this module's own tree. */
class BlueprintBoundaryTest {
    private val dir = File(System.getProperty("blueprint.dir"))
    private val tracked = dir.walkTopDown()
        .onEnter { it.name !in setOf("build", ".gradle", ".kotlin") }
        .filter { it.isFile }.toList()
    private val bp = Json.parseToJsonElement(File(dir, "blueprint.json").readText()).jsonObject

    @Test
    fun `no weights, compiled models or built runtimes in the tree`() {
        val forbidden = setOf("pt", "pth", "safetensors", "gguf", "onnx", "ort", "vmfb", "irpa", "mlir", "so", "dylib", "dll", "bin", "zip")
        val offenders = tracked.filter { it.extension.lowercase() in forbidden }
        assertTrue(offenders.isEmpty(), "a blueprint carries no model artifacts: $offenders")
    }

    @Test
    fun `no C sources`() {
        val offenders = tracked.filter { it.extension.lowercase() in setOf("c", "cc", "cpp", "h", "cmake") || it.name == "CMakeLists.txt" }
        assertTrue(offenders.isEmpty(), "the engine comes from SKaiNET releases, not from here: $offenders")
    }

    @Test
    fun `no application, device or organization vocabulary`() {
        val terms = Regex("""(?i)\b(intent|command|fleet|customer|tenant|router)\b""")
        val hits = File(dir, "src").walkTopDown().filter { it.extension == "kt" && it.path.contains("Main") }.flatMap { f ->
            f.readLines().mapIndexedNotNull { i, line -> if (terms.containsMatchIn(line)) "${f.name}:${i + 1}: ${line.trim()}" else null }
        }.toList()
        assertTrue(hits.isEmpty(), hits.joinToString("\n"))
    }

    @Test
    fun `every source is pinned, licensed and linked`() {
        for (s in bp.getValue("sources").jsonArray.map { it.jsonObject }) {
            val name = s.getValue("name").jsonPrimitive.content
            assertTrue(Regex("[0-9a-f]{40}").matches(s.getValue("revision").jsonPrimitive.content), "$name: revision must be a commit id, not a branch")
            assertTrue(s.containsKey("license_url"), "$name: license_url — where the license was verified")
            for (f in s.getValue("files").jsonArray) {
                assertTrue(Regex("sha256:[0-9a-f]{64}").matches(f.jsonObject.getValue("digest").jsonPrimitive.content), "$name: ${f.jsonObject["path"]}")
            }
        }
    }

    @Test
    fun `an eager blueprint exports and compiles nothing`() {
        val kinds = bp.getValue("steps").jsonArray.map { it.jsonObject.getValue("kind").jsonPrimitive.content }
        val compiled = kinds.filter { it in setOf("export", "compile", "build-runtime") }
        assertTrue(compiled.isEmpty(), "SKaiNET runs this model on the device; no step may produce a compiled graph: $compiled")
    }

    @Test
    fun `the descriptor template states nothing a materialization decides`() {
        val template = bp.getValue("descriptor_template").jsonObject
        for (k in listOf("performance", "quality", "target", "id", "version", "license")) {
            assertTrue(k !in template, "descriptor_template must not contain '$k'")
        }
    }

    @Test
    fun `the example profiles accept no license and claim no measurement`() {
        for (p in File(dir, "profiles").listFiles { f -> f.extension == "json" }!!) {
            val profile = Json.parseToJsonElement(p.readText()).jsonObject
            assertTrue("license_acceptance" !in profile, "${p.name}: acceptance is recorded by whoever builds, never shipped")
            assertTrue("measurements" !in profile, "${p.name}: measurements come from a device, never from the repository")
        }
    }
}
