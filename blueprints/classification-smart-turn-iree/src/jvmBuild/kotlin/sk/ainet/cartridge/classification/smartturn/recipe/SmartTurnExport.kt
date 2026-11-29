package sk.ainet.cartridge.classification.smartturn.recipe

import sk.ainet.cartridge.classification.smartturn.TurnLogits
import sk.ainet.cartridge.classification.smartturn.TurnWindow
import sk.ainet.compile.hlo.StableHloConverterFactory
import sk.ainet.context.ExecutionContext
import sk.ainet.lang.graph.ComputeGraph
import sk.ainet.lang.graph.DefaultExecutionTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.VoidOpsTensor
import sk.ainet.lang.tensor.data.TensorData
import sk.ainet.lang.tensor.ops.VoidTensorOps
import sk.ainet.lang.types.FP32
import sk.ainet.tape.Execution

/**
 * The model traced, not computed: the same [SmartTurnModel] definition runs under a tracing context with the
 * weights, and the tape becomes one StableHLO function `mel[1, 80, 800] -> logits[1, 2]` with the weights folded
 * in as constants.
 */
internal object SmartTurnExport {
    const val FUNCTION = "classify"

    fun stableHlo(weights: SmartTurnWeights, config: SmartTurnConfig = SmartTurnConfig()): String {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = VoidTensorOps())
        val model = SmartTurnModel(config, ctx)
        weights.applyTo(model, ctx)
        val graph = trace(ctx) { model.forward(void(Shape(1, TurnWindow.MEL_BINS, TurnWindow.MEL_FRAMES)), PinnedFixes(it, flattenProjections = false)) }
        val mlir = StableHloConverterFactory.createExtended().convert(graph, FUNCTION).content
        check("stablehlo.constant" in mlir) { "the weights did not fold into constants" }
        check("tensor<?" !in mlir && "x?x" !in mlir) { "the exported function has a dynamic shape" }
        val input = "tensor<1x${TurnWindow.MEL_BINS}x${TurnWindow.MEL_FRAMES}xf32>"
        val output = "tensor<1x${TurnLogits.labels.size}xf32>"
        check(input in mlir) { "the exported function does not take $input" }
        check(output in mlir) { "the exported function does not return $output" }
        return mlir
    }

    private fun trace(ctx: DefaultGraphExecutionContext, body: (ExecutionContext) -> Unit): ComputeGraph {
        val tape = ctx.record {
            val current = (this as DefaultGraphExecutionContext).currentTape ?: error("no tape")
            Execution.tapeStack.pushTape(current)
            try { body(this as ExecutionContext) } finally { Execution.tapeStack.popTape() }
        }.first
        return (tape as DefaultExecutionTape).toComputeGraph(synthesizeExternalInputs = true, embedConstants = true)
    }

    private fun void(shape: Shape): VoidOpsTensor<FP32, Float> = VoidOpsTensor(
        object : TensorData<FP32, Float> {
            override val shape: Shape = shape
            override fun get(vararg indices: Int): Float = 0.0f
            override fun set(vararg indices: Int, value: Float) {}
        },
        FP32::class,
    )
}
