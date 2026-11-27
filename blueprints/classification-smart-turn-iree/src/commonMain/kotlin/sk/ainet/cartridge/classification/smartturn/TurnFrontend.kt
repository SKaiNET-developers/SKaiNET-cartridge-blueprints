package sk.ainet.cartridge.classification.smartturn

import sk.ainet.audio.mel.MelConfig
import sk.ainet.audio.mel.MelFilterbanks
import sk.ainet.audio.mel.MelSpectrogram

/**
 * The model's front end, the same code on the build machine and on the device: the last 8 seconds
 * ([TurnWindow.last]), waveform normalization ([TurnWindow.normalize]), then Whisper's log-mel.
 *
 * The model was trained on exactly these features. `FrontendParityTest` checks them against the upstream
 * feature extractor.
 */
public object TurnFrontend {
    private const val N_FFT = 400

    private val mel = MelSpectrogram(
        MelFilterbanks.slaney(TurnWindow.MEL_BINS, N_FFT, TurnWindow.SAMPLE_RATE_HZ),
        MelConfig.whisper(maxFrames = TurnWindow.MEL_FRAMES),
    )

    /** Floats in one module input: `[MEL_BINS, MEL_FRAMES]`. */
    public const val FEATURE_SIZE: Int = TurnWindow.MEL_BINS * TurnWindow.MEL_FRAMES

    /** The module's input for 16 kHz mono [pcm] in [-1, 1] of any length: log-mel `[80, 800]`, row-major. */
    public fun features(pcm: FloatArray): FloatArray = mel.logMel(TurnWindow.prepare(pcm)).data
}
