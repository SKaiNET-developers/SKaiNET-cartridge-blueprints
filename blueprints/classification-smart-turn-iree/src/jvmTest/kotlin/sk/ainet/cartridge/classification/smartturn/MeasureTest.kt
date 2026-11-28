package sk.ainet.cartridge.classification.smartturn

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import sk.ainet.cartridge.classification.smartturn.recipe.DatasetManifest
import sk.ainet.cartridge.classification.smartturn.recipe.EagerSmartTurn
import sk.ainet.cartridge.classification.smartturn.recipe.SmartTurnConfig
import sk.ainet.cartridge.classification.smartturn.recipe.SmartTurnModel
import sk.ainet.cartridge.classification.smartturn.recipe.SmartTurnWeights
import sk.ainet.cartridge.classification.smartturn.recipe.TurnMetrics
import sk.ainet.cartridge.classification.smartturn.recipe.UpstreamOnnx
import sk.ainet.cartridge.classification.smartturn.recipe.Wav
import sk.ainet.context.DirectCpuExecutionContext
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

class MeasureTest {
    @Test
    fun `metrics count complete as the positive class`() {
        //                              predicted            labeled
        val m = TurnMetrics.of(intArrayOf(1, 1, 1, 0, 0, 0, 0, 1), intArrayOf(1, 1, 0, 0, 0, 1, 1, 1))
        assertEquals(3, m.trueComplete); assertEquals(1, m.falseComplete); assertEquals(2, m.falseIncomplete); assertEquals(2, m.trueIncomplete)
        assertEquals(5.0 / 8, m.accuracy)
        assertEquals(3.0 / 4, m.precision)
        assertEquals(3.0 / 5, m.recall)
        assertEquals(2 * 0.75 * 0.6 / (0.75 + 0.6), m.f1!!, 1e-12)
    }

    @Test
    fun `metrics leave out what is undefined`() {
        val m = TurnMetrics.of(intArrayOf(0, 0), intArrayOf(0, 0))
        assertEquals(1.0, m.accuracy)
        assertNull(m.precision); assertNull(m.recall); assertNull(m.f1)
        assertTrue("precision" !in m.json().keys)
        assertFailsWith<IllegalArgumentException> { TurnMetrics.of(intArrayOf(), intArrayOf()) }
    }

    @Test
    fun `a manifest label must be one of the model's labels`() {
        assertEquals(1, DatasetManifest.Entry("a.wav", "complete", "test").target)
        assertEquals(0, DatasetManifest.Entry("a.wav", "incomplete", "test").target)
        assertFailsWith<IllegalArgumentException> { DatasetManifest.Entry("a.wav", "done", "test").target }
    }

    /**
     * blueprint.json verification `upstream-parity`, on real speech: recordings spread evenly over a dataset's test
     * split, the Kotlin front end and model against onnxruntime on the upstream file fed the same log-mel.
     * Runs with `-PsmartTurnOnnx=<file> -PsmartTurnDataset=<dataset.json>`; skipped otherwise.
     */
    @Test
    fun `real recordings give the probability onnxruntime gives`() {
        val onnx = System.getProperty("smartturn.onnx")?.let(::File)?.takeIf { it.isFile }
        val manifestFile = System.getProperty("smartturn.dataset")?.let(::File)?.takeIf { it.isFile }
        if (onnx == null || manifestFile == null) {
            println("MeasureTest: real-speech parity skipped, needs -PsmartTurnOnnx=<file> and -PsmartTurnDataset=<dataset.json>")
            return
        }
        val test = DatasetManifest.read(manifestFile).entries.filter { it.split == "test" }
        val picked = List(minOf(SAMPLES, test.size)) { test[(it.toLong() * test.size / minOf(SAMPLES, test.size)).toInt()] }
        val eager = EagerSmartTurn.of(SmartTurnWeights.fromUpstream(UpstreamOnnx.read(onnx), SmartTurnModel(SmartTurnConfig(), DirectCpuExecutionContext())))
        val env = OrtEnvironment.getEnvironment()
        env.createSession(onnx.absolutePath, OrtSession.SessionOptions()).use { session ->
            var worst = 0f
            for (e in picked) {
                val mel = TurnFrontend.features(Wav.read(File(manifestFile.absoluteFile.parentFile, e.audio)))
                val expected = OnnxTensor.createTensor(env, FloatBuffer.wrap(mel), longArrayOf(1, TurnWindow.MEL_BINS.toLong(), TurnWindow.MEL_FRAMES.toLong())).use { input ->
                    session.run(mapOf(session.inputNames.single() to input)).use { result ->
                        @Suppress("UNCHECKED_CAST")
                        (result[0].value as Array<FloatArray>)[0][0]
                    }
                }
                val difference = abs(expected - TurnLogits.probabilityComplete(eager.logits(mel)))
                if (difference > worst) worst = difference
            }
            println("upstream-parity: ${picked.size} recordings of ${manifestFile.name}, max |probability difference| %.2e".format(worst))
            assertTrue(worst <= 1e-3f, "largest difference $worst exceeds 1e-3")
        }
    }

    private companion object {
        const val SAMPLES = 48
    }
}
