package sk.ainet.cartridge.classification.smartturn

import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class TurnWindowTest {

    @Test
    fun `short audio is padded with zeros at the front`() {
        val out = TurnWindow.last(floatArrayOf(1f, 2f, 3f))
        assertEquals(TurnWindow.SAMPLES, out.size)
        assertContentEquals(floatArrayOf(0f, 1f, 2f, 3f), out.copyOfRange(TurnWindow.SAMPLES - 4, TurnWindow.SAMPLES))
        assertTrue(out.take(TurnWindow.SAMPLES - 3).all { it == 0f })
    }

    @Test
    fun `long audio keeps its end`() {
        val pcm = FloatArray(TurnWindow.SAMPLES + 10) { it.toFloat() }
        val out = TurnWindow.last(pcm)
        assertEquals(TurnWindow.SAMPLES, out.size)
        assertEquals(10f, out.first())
        assertEquals(pcm.last(), out.last())
    }

    @Test
    fun `normalize gives zero mean and unit variance`() {
        val out = TurnWindow.normalize(FloatArray(1000) { (it % 7) * 0.1f - 0.2f })
        val mean = out.average()
        val variance = out.map { (it - mean) * (it - mean) }.average()
        assertTrue(abs(mean) < 1e-5, "mean $mean")
        assertTrue(abs(variance - 1.0) < 1e-4, "variance $variance")
    }

    @Test
    fun `silence stays finite`() {
        assertTrue(TurnWindow.normalize(FloatArray(100)).all { it == 0f })
    }

    @Test
    fun `padding takes part in the statistics`() {
        // One second of a constant: after padding to eight seconds the mean is 1/8 of it, not the constant.
        val out = TurnWindow.prepare(FloatArray(TurnWindow.SAMPLE_RATE_HZ) { 1f })
        assertTrue(out.first() < 0f, "padding sits below the mean")
        assertTrue(out.last() > 0f, "speech sits above the mean")
    }

    @Test
    fun `two logits read as a sigmoid of their difference`() {
        assertEquals(0.5f, TurnLogits.probabilityComplete(floatArrayOf(0f, 0f)))
        assertTrue(TurnLogits.probabilityComplete(floatArrayOf(0f, 4f)) > 0.98f)
        assertTrue(TurnLogits.probabilityComplete(floatArrayOf(0f, -4f)) < 0.02f)
    }
}
