package sk.ainet.cartridge.classification.smartturn.recipe

import sk.ainet.cartridge.classification.smartturn.TurnWindow
import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Linear
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.layers.Dropout
import sk.ainet.lang.nn.normalization.LayerNormalization
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import sk.ainet.models.whisper.WhisperConfig
import sk.ainet.models.whisper.WhisperEncoderModel
import kotlin.math.sqrt
import kotlin.random.Random

/** Geometry of the model. The defaults are smart-turn v3: Whisper-tiny at 8 seconds, pooling 256, head 256 → 64 → 1. */
internal data class SmartTurnConfig(
    val whisper: WhisperConfig = WhisperConfig(audioCtx = TurnWindow.MEL_FRAMES / 2),
    val poolHidden: Int = 256,
    val hidden: Int = 256,
    val bottleneck: Int = 64,
) {
    val dim: Int get() = whisper.dim
    val rows: Int get() = whisper.audioCtx

    init { require(whisper.melFrames == TurnWindow.MEL_FRAMES && whisper.nMels == TurnWindow.MEL_BINS) { "the encoder must take the host's log-mel" } }
}

/**
 * The part of the turn detector that is trained here: attention pooling over the encoder's rows, and a small
 * classifier.
 *
 *   rows `[batch, rows, dim]`
 *   pooling: `Linear(384, 256)` → tanh → `Linear(256, 1)` → softmax over the rows → weighted sum of the rows
 *   classifier: `Linear(384, 256)` → LayerNorm → GELU → dropout → `Linear(256, 64)` → GELU → `Linear(64, 1)` → z
 *   output `[batch, 2]` = `[0, z]`: one logit per label (`classification/v1`); softmax over the pair is `sigmoid(z)`
 *
 * Parameter names follow the upstream module (`pool_attention.N`, `classifier.N`), so the indices skip the
 * activations and the dropout that sit between the layers there.
 *
 * The weighted sum is written twice. One window is a single matrix product, which is what the exported graph
 * holds. A batch spreads each row's weight across the row's features through a row of ones and sums over the
 * rows: no broadcast, only products of equal shapes, which is what the autograd tape differentiates.
 * `HeadTest` holds the two to the same result.
 */
internal class TurnHead(private val config: SmartTurnConfig, ctx: ExecutionContext, random: Random? = null, dropout: Float = 0f) : Module<FP32, Float>(), TrainablePart {
    override val name: String = "head"

    private val poolHidden = linear(ctx, "pool_attention.0", config.dim, config.poolHidden, random)
    private val poolScore = linear(ctx, "pool_attention.2", config.poolHidden, 1, random)
    private val project = linear(ctx, "classifier.0", config.dim, config.hidden, random)
    // Real tensors for scale and shift: left to its defaults, the layer holds read-only placeholders no optimizer can move.
    private val norm = LayerNormalization<FP32, Float>(
        normalizedShape = intArrayOf(config.hidden), eps = 1e-5, name = "classifier.1", dtype = FP32::class,
        initGamma = ctx.fromFloatArray(Shape(config.hidden), FP32::class, FloatArray(config.hidden) { 1f }),
        initBeta = ctx.fromFloatArray(Shape(config.hidden), FP32::class, FloatArray(config.hidden)),
    )
    private val narrow = linear(ctx, "classifier.4", config.hidden, config.bottleneck, random)
    private val logit = linear(ctx, "classifier.6", config.bottleneck, 1, random)

    /** Off unless a trainer turns it on; it has no parameters and is not part of what is exported. */
    override val dropout: Dropout<FP32, Float> = Dropout(p = dropout, training = false, name = "classifier.3", random = random ?: Random(0))

    override val modules: List<Module<FP32, Float>> = listOf(poolHidden, poolScore, project, norm, narrow, logit)

    override fun onForward(input: Tensor<FP32, Float>, ctx: ExecutionContext): Tensor<FP32, Float> = forward(input, ctx, batched = input.shape.dimensions[0] > 1)

    override fun forward(input: Tensor<FP32, Float>, ctx: ExecutionContext, batched: Boolean): Tensor<FP32, Float> {
        val ops = ctx.ops
        val (batch, count, dim) = input.shape.dimensions
        require(dim == config.dim) { "the head takes rows of ${config.dim} features, got $dim" }
        val rows = ops.reshape(input, Shape(batch * count, dim))                                       // [b·t, dim]
        val scores = poolScore.forward(ops.tanh(poolHidden.forward(rows, ctx)), ctx)                   // [b·t, 1]
        val weights = ops.softmax(ops.reshape(scores, Shape(batch, count)), 1)                         // [b, t]
        val pooled = if (!batched) {
            require(batch == 1) { "the single-window form takes one window, got $batch" }
            ops.matmul(weights, rows)                                                                  // [1, dim]
        } else {
            val ones = ctx.fromFloatArray<FP32, Float>(Shape(1, dim), FP32::class, FloatArray(dim) { 1f })
            val spread = ops.matmul(ops.reshape(weights, Shape(batch * count, 1)), ones)               // [b·t, dim]
            ops.sum(ops.reshape(ops.multiply(rows, spread), Shape(batch, count, dim)), 1)              // [b, dim]
        }
        // The exact GELU (erf), as PyTorch's `nn.GELU()` computes it.
        var hidden = ops.gelu(norm.forward(project.forward(pooled, ctx), ctx), false)
        if (dropout.training) hidden = dropout.forward(hidden, ctx)
        val z = logit.forward(ops.gelu(narrow.forward(hidden, ctx), false), ctx)                       // [b, 1]
        val pair = ctx.fromFloatArray<FP32, Float>(Shape(1, 2), FP32::class, floatArrayOf(0f, 1f))
        return ops.matmul(z, pair)                                                                     // [b, 2] = [0, z]
    }

    private companion object {
        /** Zeros when [random] is null (a converter fills them); otherwise a small uniform start for a trainer. */
        fun linear(ctx: ExecutionContext, name: String, inFeatures: Int, outFeatures: Int, random: Random?): Linear<FP32, Float> {
            val bound = 1f / sqrt(inFeatures.toFloat())
            return Linear(
                inFeatures = inFeatures,
                outFeatures = outFeatures,
                name = name,
                initWeights = ctx.fromFloatArray(Shape(outFeatures, inFeatures), FP32::class, FloatArray(outFeatures * inFeatures) { random?.let { (it.nextFloat() * 2 - 1) * bound } ?: 0f }),
                initBias = ctx.fromFloatArray(Shape(outFeatures), FP32::class, FloatArray(outFeatures)),
            )
        }
    }
}

/**
 * The turn detector: a Whisper encoder and the [TurnHead] over its rows.
 *
 *   mel `[1, 80, 800]` → encoder → rows `[400, 384]` → head → `[1, 2]`
 *
 * One definition for every execution: eager on the CPU and traced for export. The encoder runs one window at a
 * time (SKaiNET-transformers builds it for batch 1); training fits the head on rows the frozen encoder produced.
 */
internal class SmartTurnModel(val config: SmartTurnConfig, ctx: ExecutionContext) : Module<FP32, Float>() {
    override val name: String = "smart-turn"

    val encoder = WhisperEncoderModel<FP32, Float>(config.whisper, FP32::class)

    val head = TurnHead(config, ctx)

    override val modules: List<Module<FP32, Float>> = listOf<Module<FP32, Float>>(encoder) + head.modules

    override fun onForward(input: Tensor<FP32, Float>, ctx: ExecutionContext): Tensor<FP32, Float> =
        head.forward(ctx.ops.reshape(encoder.forward(input, ctx), Shape(1, config.rows, config.dim)), ctx, batched = false)

    /** Every parameter of the model, encoder first, in a stable order. */
    fun parameters(): List<ModuleParameter<FP32, Float>> = parametersOf(this)
}

/** Every parameter under [module], in a stable order. */
internal fun parametersOf(module: Module<FP32, Float>, out: MutableList<ModuleParameter<FP32, Float>> = mutableListOf()): List<ModuleParameter<FP32, Float>> {
    @Suppress("UNCHECKED_CAST")
    for (p in module.params) out += p as ModuleParameter<FP32, Float>
    for (child in module.modules) parametersOf(child, out)
    return out
}
