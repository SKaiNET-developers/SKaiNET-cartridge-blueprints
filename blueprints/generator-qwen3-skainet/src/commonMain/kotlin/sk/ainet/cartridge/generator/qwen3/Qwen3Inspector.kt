package sk.ainet.cartridge.generator.qwen3

import kotlin.math.exp
import kotlin.random.Random
import kotlin.time.TimeSource
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import sk.ainet.context.CpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.hooks.ForwardHooks
import sk.ainet.lang.nn.topology.ModuleNode
import sk.ainet.lang.tensor.Tensor

/** The loaded network's shape. */
public class Qwen3Architecture(
    public val layers: Int,
    public val hiddenSize: Int,
    public val vocabSize: Int,
    public val contextWindowTokens: Int,
)

/** A candidate next token and its probability after softmax. */
public class Qwen3TokenProbability(public val token: Qwen3Token, public val probability: Float)

/**
 * The residual stream leaving one decoder block, averaged down to at most
 * [Qwen3Inspector.RESIDUAL_BUCKETS] buckets. [originalSize] is the number of values before
 * downsampling.
 */
public class Qwen3Residual(
    public val block: Int,
    public val originalSize: Int,
    public val values: FloatArray,
)

/** Everything observed while the decoder consumed one token. */
public class Qwen3Step(
    /** The token that was fed in. */
    public val input: Qwen3Token,
    /** The token chosen from the resulting distribution. */
    public val next: Qwen3Token,
    /** The most probable next tokens, most probable first. */
    public val topTokens: List<Qwen3TokenProbability>,
    /** One entry per decoder block, in block order. */
    public val residuals: List<Qwen3Residual>,
    public val elapsedMillis: Long,
)

/**
 * A step-by-step view into the forward pass, for hosts that explain what the model is doing:
 * feed one token, get back the next-token distribution together with the residual stream
 * leaving each block.
 *
 * Attention weights are not part of a step: the decoder computes attention inside its own
 * fused kernel and exposes no tap for the weights.
 *
 * The inspector drives the engine's own decoder, so it shares its KV cache with generation:
 * call [reset] before a new sequence, and do not interleave steps with a running session.
 */
public class Qwen3Inspector internal constructor(private val engine: Qwen3Engine) {

    /** Clear the decoder's KV cache and position; the next [step] starts a new sequence. */
    public fun reset() {
        engine.runtime.reset()
        engine.instrumentation.clear()
    }

    /**
     * Feed [tokenId] as the next token of the sequence and capture the forward pass.
     *
     * @param temperature 0 picks the most probable next token; above 0 samples from the
     *   distribution at that temperature
     * @param topTokens how many candidates to report in [Qwen3Step.topTokens]
     */
    public suspend fun step(
        tokenId: Int,
        temperature: Float = 0f,
        topTokens: Int = 10,
        random: Random = Random.Default,
    ): Qwen3Step = withContext(Dispatchers.Default) {
        require(tokenId in 0 until engine.runtime.vocabSize) { "token id $tokenId is outside the vocabulary" }
        val instrumentation = engine.instrumentation
        instrumentation.clear()
        instrumentation.capturing = true
        val start = TimeSource.Monotonic.markNow()
        val logits = try {
            engine.runtime.forward(tokenId).data.copyToFloatArray()
        } finally {
            instrumentation.capturing = false
        }
        val elapsed = start.elapsedNow().inWholeMilliseconds

        val greedy = temperature <= GREEDY_BELOW
        val probabilities = softmax(logits, if (greedy) 1f else temperature)
        val nextId = if (greedy) argmax(logits) else sample(probabilities, random)
        val ranked = probabilities.indices.sortedByDescending { probabilities[it] }.take(topTokens)

        Qwen3Step(
            input = engine.token(tokenId),
            next = engine.token(nextId),
            topTokens = ranked.map { Qwen3TokenProbability(engine.token(it), probabilities[it]) },
            residuals = instrumentation.residuals.toList(),
            elapsedMillis = elapsed,
        )
    }

    public companion object {
        /** Upper bound on [Qwen3Residual.values] per block. */
        public const val RESIDUAL_BUCKETS: Int = 64

        private const val GREEDY_BELOW = 1e-6f
    }
}

/**
 * The execution context the cartridge runs on, with a capture tap for the inspector: a forward
 * hook that records the output tensor of every module named `blk.N`. The hook returns
 * immediately unless [capturing] is set, so ordinary generation does not pay for it.
 */
internal class Instrumentation {
    var capturing: Boolean = false
    val residuals: MutableList<Qwen3Residual> = mutableListOf()

    val ctx: ExecutionContext = CpuExecutionContext(_hooks = Hooks())

    fun clear() = residuals.clear()

    private inner class Hooks : ForwardHooks {
        override fun onForwardBegin(module: ModuleNode, input: Any) = Unit

        override fun onForwardEnd(module: ModuleNode, input: Any, output: Any) {
            if (!capturing) return
            val block = module.name.takeIf { it.startsWith("blk.") }?.removePrefix("blk.")?.toIntOrNull() ?: return
            val values = (output as? Tensor<*, *>)?.data?.copyToFloatArray() ?: return
            residuals += Qwen3Residual(block, values.size, downsample(values, Qwen3Inspector.RESIDUAL_BUCKETS))
        }
    }
}

/** Mean of each of [buckets] equal slices of [values]; a copy when it is already that small. */
internal fun downsample(values: FloatArray, buckets: Int): FloatArray {
    if (values.size <= buckets) return values.copyOf()
    val ratio = values.size.toDouble() / buckets
    return FloatArray(buckets) { bucket ->
        val from = (bucket * ratio).toInt()
        val to = ((bucket + 1) * ratio).toInt().coerceAtMost(values.size)
        var sum = 0f
        for (i in from until to) sum += values[i]
        if (to > from) sum / (to - from) else 0f
    }
}

internal fun softmax(logits: FloatArray, temperature: Float): FloatArray {
    val max = logits.max()
    val out = FloatArray(logits.size) { exp(((logits[it] - max) / temperature).toDouble()).toFloat() }
    val sum = out.sum()
    if (sum > 0f) for (i in out.indices) out[i] /= sum
    return out
}

internal fun argmax(values: FloatArray): Int {
    var best = 0
    for (i in 1 until values.size) if (values[i] > values[best]) best = i
    return best
}

private fun sample(probabilities: FloatArray, random: Random): Int {
    val threshold = random.nextFloat()
    var cumulative = 0f
    for (i in probabilities.indices) {
        cumulative += probabilities[i]
        if (threshold <= cumulative) return i
    }
    return probabilities.lastIndex
}
