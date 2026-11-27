package sk.ainet.cartridge.classification.smartturn

import kotlin.math.sqrt

/**
 * What a host does to audio before the log-mel: keep the last [SECONDS] of speech and normalize the waveform.
 *
 * Both steps are part of the model's input contract (`attributes.frontend` in the descriptor). They reproduce
 * what the model was trained on, in the same order: pad first, then normalize, so the padding takes part in the
 * mean and the variance.
 */
public object TurnWindow {
    public const val SAMPLE_RATE_HZ: Int = 16_000
    public const val SECONDS: Int = 8
    public const val SAMPLES: Int = SAMPLE_RATE_HZ * SECONDS

    /** Log-mel bins and frames the module takes: `[MEL_BINS, MEL_FRAMES]`, one frame per 10 ms. */
    public const val MEL_BINS: Int = 80
    public const val MEL_FRAMES: Int = 800

    private const val EPSILON = 1e-7

    /** The last [SAMPLES] samples of [pcm]; shorter audio is padded with zeros at the front. */
    public fun last(pcm: FloatArray): FloatArray {
        if (pcm.size >= SAMPLES) return pcm.copyOfRange(pcm.size - SAMPLES, pcm.size)
        val out = FloatArray(SAMPLES)
        pcm.copyInto(out, SAMPLES - pcm.size)
        return out
    }

    /** Zero mean and unit variance over the whole array: `(x − mean) / sqrt(var + 1e-7)`, population variance. */
    public fun normalize(samples: FloatArray): FloatArray {
        if (samples.isEmpty()) return samples
        var sum = 0.0
        for (v in samples) sum += v
        val mean = sum / samples.size
        var squares = 0.0
        for (v in samples) { val d = v - mean; squares += d * d }
        val scale = 1.0 / sqrt(squares / samples.size + EPSILON)
        return FloatArray(samples.size) { ((samples[it] - mean) * scale).toFloat() }
    }

    /** [last] then [normalize]: the waveform the log-mel is computed from. */
    public fun prepare(pcm: FloatArray): FloatArray = normalize(last(pcm))
}
