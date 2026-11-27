package sk.ainet.cartridge.classification.smartturn.recipe

import sk.ainet.cartridge.classification.smartturn.TurnWindow
import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Linear
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.normalization.LayerNormalization
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import sk.ainet.models.whisper.WhisperConfig
import sk.ainet.models.whisper.WhisperEncoderModel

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
 * The turn detector: a Whisper encoder, attention pooling over its rows, and a small classifier.
 *
 *   mel `[1, 80, 800]` → encoder → rows `[400, 384]`
 *   pooling: `Linear(384, 256)` → tanh → `Linear(256, 1)` → softmax over the rows → weighted sum of the rows
 *   classifier: `Linear(384, 256)` → LayerNorm → GELU → `Linear(256, 64)` → GELU → `Linear(64, 1)` → z
 *   output `[1, 2]` = `[0, z]`: one logit per label (`classification/v1`); softmax over the pair is `sigmoid(z)`
 *
 * One definition for every execution: eager on the CPU, traced for export, and later trained. The encoder runs
 * one window at a time (SKaiNET-transformers builds it for batch 1).
 *
 * Parameter names of the head follow the upstream module (`pool_attention.N`, `classifier.N`), so the indices
 * skip the activations and the dropout that sit between the layers there.
 */
internal class SmartTurnModel(val config: SmartTurnConfig, ctx: ExecutionContext) : Module<FP32, Float>() {
    override val name: String = "smart-turn"

    val encoder = WhisperEncoderModel<FP32, Float>(config.whisper, FP32::class)

    private val poolHidden = linear(ctx, "pool_attention.0", config.dim, config.poolHidden)
    private val poolScore = linear(ctx, "pool_attention.2", config.poolHidden, 1)
    private val project = linear(ctx, "classifier.0", config.dim, config.hidden)
    private val norm = LayerNormalization<FP32, Float>(normalizedShape = intArrayOf(config.hidden), eps = 1e-5, name = "classifier.1", dtype = FP32::class)
    private val narrow = linear(ctx, "classifier.4", config.hidden, config.bottleneck)
    private val logit = linear(ctx, "classifier.6", config.bottleneck, 1)

    /** The head's layers by their upstream names: what a converter fills and a trainer fits. */
    val head: List<Module<FP32, Float>> = listOf(poolHidden, poolScore, project, norm, narrow, logit)

    override val modules: List<Module<FP32, Float>> = listOf<Module<FP32, Float>>(encoder) + head

    override fun onForward(input: Tensor<FP32, Float>, ctx: ExecutionContext): Tensor<FP32, Float> {
        val ops = ctx.ops
        val rows = ops.reshape(encoder.forward(input, ctx), Shape(config.rows, config.dim))            // [rows, dim]
        val scores = poolScore.forward(ops.tanh(poolHidden.forward(rows, ctx)), ctx)                   // [rows, 1]
        val weights = ops.softmax(ops.reshape(scores, Shape(1, config.rows)), 1)                       // [1, rows]
        val pooled = ops.matmul(weights, rows)                                                         // [1, dim]
        // The exact GELU (erf), as PyTorch's `nn.GELU()` computes it.
        val hidden = ops.gelu(norm.forward(project.forward(pooled, ctx), ctx), false)
        val z = logit.forward(ops.gelu(narrow.forward(hidden, ctx), false), ctx)                       // [1, 1]
        val pair = ctx.fromFloatArray<FP32, Float>(Shape(1, 2), FP32::class, floatArrayOf(0f, 1f))
        return ops.matmul(z, pair)                                                                     // [1, 2] = [0, z]
    }

    /** Every parameter of the model, encoder first, in a stable order. */
    fun parameters(): List<ModuleParameter<FP32, Float>> = collect(this, mutableListOf())

    private fun collect(module: Module<FP32, Float>, out: MutableList<ModuleParameter<FP32, Float>>): List<ModuleParameter<FP32, Float>> {
        @Suppress("UNCHECKED_CAST")
        for (p in module.params) out += p as ModuleParameter<FP32, Float>
        for (child in module.modules) collect(child, out)
        return out
    }

    private companion object {
        fun linear(ctx: ExecutionContext, name: String, inFeatures: Int, outFeatures: Int) = Linear<FP32, Float>(
            inFeatures = inFeatures,
            outFeatures = outFeatures,
            name = name,
            initWeights = ctx.fromFloatArray(Shape(outFeatures, inFeatures), FP32::class, FloatArray(outFeatures * inFeatures)),
            initBias = ctx.fromFloatArray(Shape(outFeatures), FP32::class, FloatArray(outFeatures)),
        )
    }
}
