package sk.ainet.cartridge.classification.smartturn

import sk.ainet.cartridge.classification.smartturn.recipe.EncoderParts
import sk.ainet.cartridge.classification.smartturn.recipe.PinnedFixes
import sk.ainet.cartridge.classification.smartturn.recipe.SmartTurnConfig
import sk.ainet.cartridge.classification.smartturn.recipe.SmartTurnModel
import sk.ainet.cartridge.classification.smartturn.recipe.TurnTail
import sk.ainet.cartridge.classification.smartturn.recipe.parametersOf
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.context.Phase
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.training
import sk.ainet.lang.nn.loss.CrossEntropyLoss
import sk.ainet.lang.nn.optim.sgd
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import sk.ainet.models.whisper.WhisperConfig
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The split point: the encoder run up to its last layer plus [TurnTail] is the whole model, the tail's batched
 * form is its per-window form, and the gradients the tape gives through the unfrozen layer are the loss's.
 * A small encoder (dim 16, two layers) at the real window, so the stem and the 400 rows are the real ones.
 */
class TailTest {
    private val config = SmartTurnConfig(
        whisper = WhisperConfig(nMels = 80, dim = 16, nHeads = 2, headDim = 8, encoderLayers = 2, decoderLayers = 1, ffnDim = 32, audioCtx = 400),
        poolHidden = 6, hidden = 8, bottleneck = 5,
    )
    private val cpu = DirectCpuExecutionContext()

    /** Deterministic values for every parameter name: norm scales near one, everything else near zero. */
    private fun valueOf(name: String, size: Int): FloatArray {
        val seed = name.hashCode()
        val base = if (name.endsWith("norm.weight") || name.endsWith("ln_post.weight") || name == "classifier.1.weight") 1f else 0f
        return FloatArray(size) { base + ((Math.floorMod(seed + it * 31, 17)) - 8) * 0.03f }
    }

    private fun fill(module: Module<FP32, Float>, ctx: ExecutionContext, params: List<sk.ainet.lang.nn.topology.ModuleParameter<FP32, Float>> = parametersOf(module)) {
        for (p in params) p.value = ctx.fromFloatArray(p.value.shape, FP32::class, valueOf(p.name, p.value.shape.volume))
    }

    private fun model(): SmartTurnModel = SmartTurnModel(config, cpu).also { fill(it, cpu, it.parameters()) }

    private fun mels(n: Int) = List(n) { w -> FloatArray(80 * 800) { ((it * (w + 3)) % 13) * 0.08f - 0.5f } }

    private fun tensor(shape: Shape, values: FloatArray, on: ExecutionContext = cpu): Tensor<FP32, Float> = on.fromFloatArray(shape, FP32::class, values)

    @Test
    fun `the encoder run in parts is the encoder`() {
        val m = model()
        val parts = EncoderParts(m.encoder, config)
        val mel = tensor(Shape(1, 80, 800), mels(1)[0])
        val exact = PinnedFixes(cpu)
        val whole = m.encoder.forward(mel, exact).data.copyToFloatArray()
        val split = parts.prefix(mel, exact, skipLast = 0).data.copyToFloatArray()
        assertEquals(whole.size, split.size)
        val worst = whole.indices.maxOf { abs(whole[it] - split[it]) }
        assertTrue(worst < 1e-5f, "stem, layers and norm differ from the encoder by $worst")
    }

    @Test
    fun `the frozen prefix and the tail give the whole model's logits, batched or window by window`() {
        val m = model()
        val parts = EncoderParts(m.encoder, config)
        val tail = TurnTail(config, cpu, unfrozen = 1)
        fill(tail, cpu)
        val exact = PinnedFixes(cpu)
        val windows = mels(3)
        val rows = windows.map { parts.prefix(tensor(Shape(1, 80, 800), it), exact, skipLast = 1).data.copyToFloatArray() }
        val batch = tail.forward(tensor(Shape(3, config.rows, config.dim), rows.reduce { x, y -> x + y }), cpu, batched = true)
        var worst = 0f
        for ((i, w) in windows.withIndex()) {
            val whole = m.forward(tensor(Shape(1, 80, 800), w), exact)
            val alone = tail.forward(tensor(Shape(1, config.rows, config.dim), rows[i]), cpu, batched = false)
            for (c in 0..1) {
                worst = maxOf(worst, abs(whole.data.get(0, c) - alone.data.get(0, c)), abs(whole.data.get(0, c) - batch.data.get(i, c)))
            }
        }
        assertTrue(worst < 1e-4f, "prefix + tail differs from the whole model by $worst")
    }

    @Test
    fun `the tape's gradients through the unfrozen layer match finite differences`() {
        val m = model()
        val parts = EncoderParts(m.encoder, config)
        val exact = PinnedFixes(cpu)
        val rows = mels(2).map { parts.prefix(tensor(Shape(1, 80, 800), it), exact, skipLast = 1).data.copyToFloatArray() }.reduce { x, y -> x + y }
        val labels = intArrayOf(1, 0)

        fun loss(override: Pair<String, FloatArray>? = null): Double {
            val tail = TurnTail(config, cpu, unfrozen = 1)
            for (p in parametersOf(tail)) {
                val v = if (override?.first == p.name) override.second else valueOf(p.name, p.value.shape.volume)
                p.value = cpu.fromFloatArray(p.value.shape, FP32::class, v)
            }
            val out = tail.forward(tensor(Shape(2, config.rows, config.dim), rows), cpu, batched = true)
            return (0 until 2).sumOf { i ->
                val z = (out.data.get(i, 1) - out.data.get(i, 0)).toDouble()
                if (labels[i] == 1) ln(1 + exp(-z)) else ln(1 + exp(z))
            } / 2
        }

        val ctx = DefaultGraphExecutionContext(baseOps = cpu.ops, phase = Phase.TRAIN, createTapeFactory = { _ -> DefaultGradientTape() })
        val trained = TurnTail(config, ctx, unfrozen = 1)
        fill(trained, ctx)
        val runner = training<FP32, Float> {
            model { trained }
            loss { CrossEntropyLoss() }
            optimizer { sgd(lr = 1.0).apply { trained.trainableParameters().forEach { addParameter(it) } } }
        }
        val reported = runner.step(ctx, ctx.fromFloatArray(Shape(2, config.rows, config.dim), FP32::class, rows), ctx.fromIntArray<Int32, Int>(Shape(2), Int32::class, labels)).data.get()
        assertTrue(abs(reported - loss()) < 1e-4, "the training loss $reported is not the cross entropy ${loss()}")

        // The encoder layer's and the final norm's parameters; the head's are covered by HeadTest.
        val checked = parametersOf(trained).filter { it.name.startsWith("enc") && !it.name.endsWith("k_proj.bias") }
        assertTrue(checked.size >= 10, "expected the layer's and the norm's parameters, got ${checked.map { it.name }}")
        val wrong = ArrayList<String>()
        var entries = 0
        for (p in checked) {
            val before = valueOf(p.name, p.value.shape.volume)
            val after = p.value.data.copyToFloatArray()
            for (i in before.indices step maxOf(1, before.size / 4)) {
                val gradient = (before[i] - after[i]).toDouble()
                val h = 1e-2f
                val numeric = (loss(p.name to before.copyOf().also { it[i] += h }) - loss(p.name to before.copyOf().also { it[i] -= h })) / (2 * h)
                if (abs(gradient - numeric) > 2e-3 + 0.05 * abs(numeric)) wrong += "${p.name}[$i]: tape $gradient, finite difference $numeric"
                entries++
            }
        }
        assertTrue(wrong.isEmpty(), wrong.joinToString("\n"))
        println("TailTest: $entries gradient entries of ${checked.size} encoder parameters match finite differences")
    }
}
