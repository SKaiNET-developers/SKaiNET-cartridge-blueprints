package sk.ainet.cartridge.classification.smartturn.recipe

import sk.ainet.cartridge.classification.smartturn.TurnWindow
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import java.io.File

/**
 * [base] with the two fixes the pinned SKaiNET versions need, until a release carries them.
 *
 * Exact GELU: Whisper is trained with the exact (erf) GELU. SKaiNET-transformers' encoder calls `ops.gelu(x)`,
 * whose default is the tanh approximation; the two differ by up to 4.7e-4 per activation, which adds up to several
 * 1e-3 on the probability near 0.5 (SKaiNET-transformers#555).
 *
 * Flat projections ([flattenProjections]): SKaiNET 0.63.0's fast JVM matmul takes rank-2 operands only. The
 * encoder projects `[1, 400, 384]` activations, which fall back to the per-element loop. Flattening the leading
 * dimensions around each projection gives the same numbers through the fast kernel; the reshapes are recorded
 * like any op, so it trains. The export leaves it off: it changes nothing the compiler does not undo, and the
 * exported graph stays the one verified against upstream.
 */
internal class PinnedFixes(private val base: ExecutionContext, private val flattenProjections: Boolean = true) : ExecutionContext by base {
    private var wrapped: TensorOps? = null
    private var fixed: TensorOps? = null

    // A context may hand out different ops while it records, so the wrapper follows whatever [base] returns now.
    override val ops: TensorOps
        get() {
            val current = base.ops
            if (current !== wrapped) {
                wrapped = current
                fixed = object : TensorOps by current {
                    override fun <T : DType, V> gelu(tensor: Tensor<T, V>, approximate: Boolean): Tensor<T, V> = current.gelu(tensor, false)

                    override fun <T : DType, V> matmulWeightTransposed(x: Tensor<T, V>, weight: Tensor<T, V>): Tensor<T, V> {
                        val dims = x.shape.dimensions
                        if (!flattenProjections || dims.size <= 2 || weight.shape.rank != 2) return current.matmulWeightTransposed(x, weight)
                        val rows = dims.copyOf(dims.size - 1).fold(1) { acc, d -> acc * d }
                        val out = current.matmulWeightTransposed(current.reshape(x, Shape(rows, dims.last())), weight)
                        return current.reshape(out, Shape(*dims.copyOf().also { it[it.size - 1] = weight.shape.dimensions[0] }))
                    }
                }
            }
            return fixed!!
        }
}

/** The model run eagerly on the CPU: what parity, calibration and measurement are computed with. */
internal class EagerSmartTurn(private val model: SmartTurnModel, private val cpu: DirectCpuExecutionContext, exactGelu: Boolean = true) {
    private val ctx: ExecutionContext = if (exactGelu) PinnedFixes(cpu) else cpu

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
