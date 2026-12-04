package sk.ainet.cartridge.classification.smartturn.recipe

import sk.ainet.cartridge.classification.smartturn.TurnWindow
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import java.io.File

/** The model run eagerly on the CPU: what parity, calibration and measurement are computed with. */
internal class EagerSmartTurn(private val model: SmartTurnModel, private val cpu: DirectCpuExecutionContext) {
    /** The two logits for one log-mel `[80, 800]`, row-major. */
    fun logits(mel: FloatArray): FloatArray {
        require(mel.size == TurnWindow.MEL_BINS * TurnWindow.MEL_FRAMES) { "expected a [80, 800] log-mel, got ${mel.size} values" }
        val out = model.forward(cpu.fromFloatArray(Shape(1, TurnWindow.MEL_BINS, TurnWindow.MEL_FRAMES), FP32::class, mel), cpu)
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
