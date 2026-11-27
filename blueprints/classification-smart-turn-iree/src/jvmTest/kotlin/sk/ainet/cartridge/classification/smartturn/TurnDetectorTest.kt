package sk.ainet.cartridge.classification.smartturn

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject
import sk.ainet.cartridge.classification.smartturn.recipe.EagerSmartTurn
import sk.ainet.cartridge.classification.smartturn.recipe.SmartTurnConfig
import sk.ainet.cartridge.classification.smartturn.recipe.SmartTurnModel
import sk.ainet.cartridge.classification.smartturn.recipe.SmartTurnWeights
import sk.ainet.cartridge.classification.smartturn.recipe.UpstreamOnnx
import sk.ainet.context.DirectCpuExecutionContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * The device-side API on the host: a pack laid out as `materializeCartridge` lays it out (the descriptor from
 * this blueprint's template, no compiled module), with the module runner replaced by a fixture.
 */
class TurnDetectorTest {
    private val blueprint = Json.parseToJsonElement(File(System.getProperty("blueprint.dir"), "blueprint.json").readText()).jsonObject

    private fun pack(labels: String = """{"labels": ["incomplete", "complete"]}""", edit: (JsonObject) -> JsonObject = { it }): PackDir {
        val dir = Files.createTempDirectory("smart-turn-pack").toFile().apply { deleteOnExit() }
        val descriptor = JsonObject(blueprint.getValue("descriptor_template").jsonObject + ("id" to JsonPrimitive("test-pack")))
        File(dir, "descriptor.json").writeText(edit(descriptor).toString())
        File(dir, "artifacts/other").mkdirs()
        File(dir, "artifacts/other/label-set.json").writeText(labels)
        return PackDir(dir.absolutePath)
    }

    private class Fixture(private val logits: FloatArray) : ModuleRunner {
        var received: FloatArray? = null
        var closed = false
        override fun run(mel: FloatArray): FloatArray { received = mel; return logits }
        override fun close() { closed = true }
    }

    @Test
    fun `audio of any length reaches the module as one log-mel`() {
        val runner = Fixture(floatArrayOf(0f, 2f))
        val detector = TurnDetector(pack(), runner)
        for (samples in listOf(1_600, TurnWindow.SAMPLES, 3 * TurnWindow.SAMPLES)) {
            val p = detector.probabilityComplete(FloatArray(samples) { kotlin.math.sin(it * 0.05f) * 0.3f })
            assertEquals(TurnFrontend.FEATURE_SIZE, runner.received!!.size)
            assertTrue(runner.received!!.all { it.isFinite() })
            assertEquals(0.880797f, p, 1e-6f)   // sigmoid(2)
        }
        detector.close()
        assertTrue(runner.closed)
    }

    @Test
    fun `no audio and a module with the wrong output are refused`() {
        assertFailsWith<IllegalArgumentException> { TurnDetector(pack(), Fixture(floatArrayOf(0f, 0f))).logits(FloatArray(0)) }
        assertFailsWith<IllegalStateException> { TurnDetector(pack(), Fixture(floatArrayOf(0f))).logits(FloatArray(100)) }
    }

    @Test
    fun `a pack built for another front end or other labels is refused`() {
        val otherFrames = pack { d ->
            val attributes = d.getValue("attributes").jsonObject
            val frontend = JsonObject(attributes.getValue("frontend").jsonObject + ("frames" to JsonPrimitive(3000)))
            JsonObject(d + ("attributes" to JsonObject(attributes + ("frontend" to frontend))))
        }
        assertFailsWith<IllegalArgumentException> { TurnDetector(otherFrames, Fixture(floatArrayOf(0f, 0f))) }
        assertFailsWith<IllegalArgumentException> { TurnDetector(pack("""{"labels": ["complete", "incomplete"]}"""), Fixture(floatArrayOf(0f, 0f))) }
    }

    @Test
    fun `the pack reader finds what the materializer wrote`() {
        val p = pack()
        assertEquals("test-pack", p.id)
        assertEquals("classify", p.function)
        assertEquals(TurnLogits.labels, p.labels)
        assertEquals(false, p.targetsAccelerator)
        assertFailsWith<IllegalArgumentException> { p.module }   // this fixture has no compiled module
    }

    /** The whole device path with the eager model standing in for the compiled module, against upstream. */
    @Test
    fun `the detector over the converted model matches upstream on recorded reference audio`() {
        val golden = System.getProperty("smartturn.golden")?.let(::File)?.takeIf { it.isDirectory }
        val onnx = System.getProperty("smartturn.onnx")?.let(::File)?.takeIf { it.isFile }
        if (golden == null || onnx == null) return println("TurnDetectorTest: skipped, needs -PsmartTurnGolden=<dir> and -PsmartTurnOnnx=<file>")
        val eager = EagerSmartTurn.of(SmartTurnWeights.fromUpstream(UpstreamOnnx.read(onnx), SmartTurnModel(SmartTurnConfig(), DirectCpuExecutionContext())))
        val runner = object : ModuleRunner {
            override fun run(mel: FloatArray): FloatArray = eager.logits(mel)
            override fun close() = Unit
        }
        val bytes = File(golden, "pcm.f32").readBytes()
        val pcm = FloatArray(bytes.size / 4).also { ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(it) }
        val expected = File(golden, "probability.txt").readText().trim().toFloat()
        val actual = TurnDetector(pack(), runner).probabilityComplete(pcm)
        println("detector: upstream %.6f  detector %.6f  |diff| %.2e".format(expected, actual, abs(expected - actual)))
        assertTrue(abs(expected - actual) <= 1e-3f, "upstream $expected, detector $actual")
    }
}
