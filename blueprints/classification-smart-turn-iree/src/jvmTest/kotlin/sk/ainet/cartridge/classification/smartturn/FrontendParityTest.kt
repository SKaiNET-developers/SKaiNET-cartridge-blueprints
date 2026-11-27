package sk.ainet.cartridge.classification.smartturn

import sk.ainet.cartridge.classification.smartturn.recipe.EagerSmartTurn
import sk.ainet.cartridge.classification.smartturn.recipe.Frontend
import sk.ainet.cartridge.classification.smartturn.recipe.SmartTurnConfig
import sk.ainet.cartridge.classification.smartturn.recipe.SmartTurnModel
import sk.ainet.cartridge.classification.smartturn.recipe.SmartTurnWeights
import sk.ainet.cartridge.classification.smartturn.recipe.UpstreamOnnx
import sk.ainet.context.DirectCpuExecutionContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The host's front end (window, waveform normalization, SKaiNET-audio's log-mel) against the upstream
 * preprocessing: `WhisperFeatureExtractor(chunk_length=8)` with `do_normalize=True` on audio padded at the front.
 *
 * Needs a directory written by the reference script, which is not in the tree (it holds audio):
 * `-PsmartTurnGolden=<dir>` with `pcm.f32` (16 kHz mono), `mel.f32` (`[80, 800]` row-major) and
 * `probability.txt` (onnxruntime on the upstream file for that log-mel). Skipped otherwise.
 */
class FrontendParityTest {
    private val golden: File? = System.getProperty("smartturn.golden")?.let(::File)?.takeIf { it.isDirectory }
    private val onnxFile: File? = System.getProperty("smartturn.onnx")?.let(::File)?.takeIf { it.isFile }

    private fun floats(name: String): FloatArray {
        val bytes = File(golden, name).readBytes()
        return FloatArray(bytes.size / 4).also { ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(it) }
    }

    @Test
    fun `the log-mel matches the upstream feature extractor`() {
        if (golden == null) return println("FrontendParityTest: skipped, no -PsmartTurnGolden=<dir>")
        val expected = floats("mel.f32")
        val actual = Frontend.features(floats("pcm.f32"))
        assertEquals(expected.size, actual.size)
        var worst = 0f
        var at = 0
        var sum = 0.0
        for (i in expected.indices) {
            val d = abs(expected[i] - actual[i])
            sum += d
            if (d > worst) { worst = d; at = i }
        }
        println("frontend-parity: log-mel largest |diff| %.2e at bin %d frame %d, mean |diff| %.2e".format(worst, at / TurnWindow.MEL_FRAMES, at % TurnWindow.MEL_FRAMES, sum / expected.size))
        assertTrue(worst <= MEL_TOLERANCE, "largest log-mel difference $worst exceeds $MEL_TOLERANCE")
    }

    @Test
    fun `audio to probability matches upstream end to end`() {
        if (golden == null || onnxFile == null) return println("FrontendParityTest: skipped, needs -PsmartTurnGolden=<dir> and -PsmartTurnOnnx=<file>")
        val expected = File(golden, "probability.txt").readText().trim().toFloat()
        val eager = EagerSmartTurn.of(SmartTurnWeights.fromUpstream(UpstreamOnnx.read(onnxFile), SmartTurnModel(SmartTurnConfig(), DirectCpuExecutionContext())))
        val actual = TurnLogits.probabilityComplete(eager.logits(Frontend.features(floats("pcm.f32"))))
        println("frontend-parity: audio to probability upstream %.6f  skainet %.6f  |diff| %.2e".format(expected, actual, abs(expected - actual)))
        assertTrue(abs(expected - actual) <= PROBABILITY_TOLERANCE, "upstream $expected, here $actual")
    }

    private companion object {
        /** On log-mel values, which span about two units. */
        const val MEL_TOLERANCE = 1e-3f
        const val PROBABILITY_TOLERANCE = 1e-3f
    }
}
