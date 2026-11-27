package sk.ainet.cartridge.classification.smartturn

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import sk.ainet.cartridge.classification.smartturn.recipe.EagerSmartTurn
import sk.ainet.cartridge.classification.smartturn.recipe.ParityInputs
import sk.ainet.cartridge.classification.smartturn.recipe.SmartTurnConfig
import sk.ainet.cartridge.classification.smartturn.recipe.SmartTurnModel
import sk.ainet.cartridge.classification.smartturn.recipe.SmartTurnWeights
import sk.ainet.cartridge.classification.smartturn.recipe.UpstreamOnnx
import sk.ainet.context.DirectCpuExecutionContext
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * blueprint.json verification `upstream-parity`: the Kotlin model with the converted weights against onnxruntime
 * on the upstream file, for the same log-mel.
 *
 * The upstream file is never in the tree. These tests run when the build is told where it is
 * (`-PsmartTurnOnnx=/path/to/smart-turn-v3.2-gpu.onnx`) and are skipped otherwise.
 */
class UpstreamParityTest {
    private val onnxFile: File? = System.getProperty("smartturn.onnx")?.let(::File)?.takeIf { it.isFile }

    private fun skipped(): Boolean {
        if (onnxFile != null) return false
        println("UpstreamParityTest: skipped, no -PsmartTurnOnnx=<file>")
        return true
    }

    @Test
    fun `every parameter of the model is filled from the upstream file`() {
        if (skipped()) return
        val model = SmartTurnModel(SmartTurnConfig(), DirectCpuExecutionContext())
        val weights = SmartTurnWeights.fromUpstream(UpstreamOnnx.read(onnxFile!!), model)
        assertEquals(model.parameters().map { it.name }.toSet(), weights.tensors.keys)
        // 8,000,386 upstream values, plus a zero bias for each of the four k_proj the encoder declares.
        assertEquals(8_000_386L + 4 * 384, weights.tensors.values.sumOf { it.values.size.toLong() })
        val zeros = weights.tensors.filterValues { t -> t.values.all { it == 0f } }.keys
        assertTrue(zeros.all { it.endsWith("k_proj.bias") }, "only k_proj biases may be all zero: $zeros")
    }

    @Test
    fun `the probability matches onnxruntime within the tolerance`() {
        if (skipped()) return
        val eager = EagerSmartTurn.of(SmartTurnWeights.fromUpstream(UpstreamOnnx.read(onnxFile!!), SmartTurnModel(SmartTurnConfig(), DirectCpuExecutionContext())))
        val env = OrtEnvironment.getEnvironment()
        env.createSession(onnxFile.absolutePath, OrtSession.SessionOptions()).use { session ->
            var worst = 0f
            for ((name, mel) in ParityInputs.all()) {
                val expected = reference(env, session, mel)
                val actual = TurnLogits.probabilityComplete(eager.logits(mel))
                val difference = abs(expected - actual)
                println("upstream-parity: %-22s onnxruntime %.6f  skainet %.6f  |diff| %.2e".format(name, expected, actual, difference))
                if (difference > worst) worst = difference
            }
            assertTrue(worst <= TOLERANCE, "largest difference $worst exceeds $TOLERANCE")
        }
    }

    /** The upstream graph ends in a sigmoid: its output named `logits` is the probability. */
    private fun reference(env: OrtEnvironment, session: OrtSession, mel: FloatArray): Float =
        OnnxTensor.createTensor(env, FloatBuffer.wrap(mel), longArrayOf(1, TurnWindow.MEL_BINS.toLong(), TurnWindow.MEL_FRAMES.toLong())).use { input ->
            session.run(mapOf(session.inputNames.single() to input)).use { result ->
                @Suppress("UNCHECKED_CAST")
                (result[0].value as Array<FloatArray>)[0][0]
            }
        }

    private companion object {
        /** blueprint.json `verification[upstream-parity].tolerance`, on the probability. */
        const val TOLERANCE = 1e-3f
    }
}
