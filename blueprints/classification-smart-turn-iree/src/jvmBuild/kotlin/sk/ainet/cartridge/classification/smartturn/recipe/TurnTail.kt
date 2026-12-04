package sk.ainet.cartridge.classification.smartturn.recipe

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.layers.Dropout
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import sk.ainet.models.whisper.WhisperEncoderModel
import kotlin.random.Random

/**
 * The pieces of a Whisper encoder, for running it up to a split point: the convolution stem with the positional
 * table, the layers, and the final norm.
 *
 * SKaiNET-transformers runs the encoder only as a whole. Its modules are, in order, the two convolutions, the
 * layers and the final norm; [stem] repeats what its forward does before the first layer. `TailTest` holds stem,
 * layers and norm to the encoder's own forward.
 */
internal class EncoderParts(private val encoder: WhisperEncoderModel<FP32, Float>, private val config: SmartTurnConfig) {
    private val layerCount = config.whisper.encoderLayers
    private val conv1: Module<FP32, Float>
    private val conv2: Module<FP32, Float>

    val layers: List<Module<FP32, Float>>
    val finalNorm: Module<FP32, Float>

    init {
        val modules = encoder.modules
        require(modules.size == layerCount + 3) { "expected the encoder's modules to be 2 convolutions, $layerCount layers and a norm; got ${modules.map { it.name }}" }
        conv1 = modules[0]
        conv2 = modules[1]
        layers = modules.subList(2, 2 + layerCount)
        finalNorm = modules.last()
    }

    /** mel `[1, nMels, melFrames]` → rows `[1, audioCtx, dim]` before the first layer, with the exact GELU as the encoder computes it. */
    fun stem(mel: Tensor<FP32, Float>, ctx: ExecutionContext): Tensor<FP32, Float> {
        val ops = ctx.ops
        var x = ops.gelu(conv1.forward(mel, ctx), false)
        x = ops.gelu(conv2.forward(x, ctx), false)
        x = ops.permute(x, intArrayOf(0, 2, 1))
        val positions = ops.reshape(encoder.params.single().value, Shape(1, config.rows, config.dim))
        return ops.add(x, positions)
    }

    /**
     * The rows after the stem and every layer but the last [skipLast]. With [skipLast] 0, the final norm too: the
     * encoder's output.
     */
    fun prefix(mel: Tensor<FP32, Float>, ctx: ExecutionContext, skipLast: Int): Tensor<FP32, Float> {
        require(skipLast in 0..layerCount) { "the encoder has $layerCount layers; cannot leave out $skipLast" }
        var x = stem(mel, ctx)
        for (layer in layers.subList(0, layerCount - skipLast)) x = layer.forward(x, ctx)
        return if (skipLast == 0) finalNorm.forward(x, ctx) else x
    }
}

/** What the training loop needs from the part it trains. */
internal interface TrainablePart {
    val dropout: Dropout<FP32, Float>
    fun forward(input: Tensor<FP32, Float>, ctx: ExecutionContext, batched: Boolean): Tensor<FP32, Float>
}

/**
 * The trained end of the model when the last [unfrozen] encoder layers learn too: those layers, the encoder's
 * final norm, and the [TurnHead]. It takes the rows the frozen part leaves, `[batch, rows, dim]`.
 *
 * The encoder layers take the batch as it is (SKaiNET-transformers 0.66.0).
 */
internal class TurnTail(
    private val config: SmartTurnConfig,
    ctx: ExecutionContext,
    val unfrozen: Int,
    random: Random? = null,
    dropout: Float = 0f,
) : Module<FP32, Float>(), TrainablePart {
    override val name: String = "tail"

    // Only its last layers and its final norm are used; the rest keeps its placeholders and is never run.
    private val parts = EncoderParts(WhisperEncoderModel(config.whisper, FP32::class), config)
    private val layers: List<Module<FP32, Float>> = parts.layers.takeLast(unfrozen)
    private val finalNorm: Module<FP32, Float> = parts.finalNorm
    val head: TurnHead = TurnHead(config, ctx, random, dropout)

    override val dropout: Dropout<FP32, Float> get() = head.dropout

    init {
        require(unfrozen in 1..config.whisper.encoderLayers) { "unfrozen must be 1 to ${config.whisper.encoderLayers}, got $unfrozen" }
    }

    override val modules: List<Module<FP32, Float>> = layers + finalNorm + head

    override fun onForward(input: Tensor<FP32, Float>, ctx: ExecutionContext): Tensor<FP32, Float> = forward(input, ctx, batched = input.shape.dimensions[0] > 1)

    override fun forward(input: Tensor<FP32, Float>, ctx: ExecutionContext, batched: Boolean): Tensor<FP32, Float> {
        var rows = input
        for (layer in layers) rows = layer.forward(rows, ctx)
        return head.forward(finalNorm.forward(rows, ctx), ctx, batched)
    }
}
