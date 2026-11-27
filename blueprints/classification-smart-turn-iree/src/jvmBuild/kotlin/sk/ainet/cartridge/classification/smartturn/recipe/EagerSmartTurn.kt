package sk.ainet.cartridge.classification.smartturn.recipe

import sk.ainet.audio.mel.MelConfig
import sk.ainet.audio.mel.MelFilterbanks
import sk.ainet.audio.mel.MelSpectrogram
import sk.ainet.cartridge.classification.smartturn.TurnWindow
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import java.io.File

/** The host's front end, as the recipe runs it: window, normalize, Whisper log-mel `[80, 800]` row-major. */
internal object Frontend {
    private const val N_FFT = 400
    private val mel = MelSpectrogram(
        MelFilterbanks.slaney(TurnWindow.MEL_BINS, N_FFT, TurnWindow.SAMPLE_RATE_HZ),
        MelConfig.whisper(maxFrames = TurnWindow.MEL_FRAMES),
    )

    fun features(pcm: FloatArray): FloatArray = mel.logMel(TurnWindow.prepare(pcm)).data
}

/**
 * [base] with every GELU computed exactly (erf).
 *
 * Whisper is trained with the exact GELU. SKaiNET-transformers' encoder calls `ops.gelu(x)`, whose default is the
 * tanh approximation; the two differ by up to 4.7e-4 per activation, which adds up to several 1e-3 on the
 * probability near 0.5. Until the encoder asks for the exact form itself, the model is run under this context.
 */
internal class ExactGelu(private val base: ExecutionContext) : ExecutionContext by base {
    private var wrapped: TensorOps? = null
    private var exact: TensorOps? = null

    // A context may hand out different ops while it records, so the wrapper follows whatever [base] returns now.
    override val ops: TensorOps
        get() {
            val current = base.ops
            if (current !== wrapped) {
                wrapped = current
                exact = object : TensorOps by current {
                    override fun <T : DType, V> gelu(tensor: Tensor<T, V>, approximate: Boolean): Tensor<T, V> = current.gelu(tensor, false)
                }
            }
            return exact!!
        }
}

/** The model run eagerly on the CPU: what parity, calibration and measurement are computed with. */
internal class EagerSmartTurn(private val model: SmartTurnModel, private val cpu: DirectCpuExecutionContext, exactGelu: Boolean = true) {
    private val ctx: ExecutionContext = if (exactGelu) ExactGelu(cpu) else cpu

    /** The two logits for one log-mel `[80, 800]`, row-major. */
    fun logits(mel: FloatArray): FloatArray {
        require(mel.size == TurnWindow.MEL_BINS * TurnWindow.MEL_FRAMES) { "expected a [80, 800] log-mel, got ${mel.size} values" }
        val out = model.forward(cpu.fromFloatArray(Shape(1, TurnWindow.MEL_BINS, TurnWindow.MEL_FRAMES), FP32::class, mel), ctx)
        return floatArrayOf(out.data.get(0, 0), out.data.get(0, 1))
    }

    companion object {
        fun of(weights: SmartTurnWeights, config: SmartTurnConfig = SmartTurnConfig()): EagerSmartTurn {
            val cpu = DirectCpuExecutionContext()
            val model = SmartTurnModel(config, cpu)
            weights.applyTo(model, cpu)
            return EagerSmartTurn(model, cpu)
        }

        fun of(weights: File): EagerSmartTurn = of(SmartTurnWeights.read(weights))
    }
}
