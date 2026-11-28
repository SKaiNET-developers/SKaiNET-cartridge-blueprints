package sk.ainet.cartridge.classification.smartturn

import sk.ainet.cartridge.classification.smartturn.recipe.SmartTurnConfig
import sk.ainet.cartridge.classification.smartturn.recipe.TurnHead
import sk.ainet.cartridge.classification.smartturn.recipe.parametersOf
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.Phase
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.dsl.training
import sk.ainet.lang.nn.loss.CrossEntropyLoss
import sk.ainet.lang.nn.optim.sgd
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import sk.ainet.models.whisper.WhisperConfig
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue

class HeadTest {
    private val cpu = DirectCpuExecutionContext()

    @Test
    fun `the batched form gives what the single-window form gives`() {
        val config = SmartTurnConfig()
        val head = TurnHead(config, cpu, Random(1))
        val random = Random(2)
        val windows = List(3) { FloatArray(config.rows * config.dim) { random.nextFloat() * 2 - 1 } }
        val batch = head.forward(cpu.fromFloatArray(Shape(3, config.rows, config.dim), FP32::class, windows.reduce { a, b -> a + b }), cpu)
        for ((i, w) in windows.withIndex()) {
            val one = head.forward(cpu.fromFloatArray(Shape(1, config.rows, config.dim), FP32::class, w), cpu, batched = false)
            val alone = head.forward(cpu.fromFloatArray(Shape(1, config.rows, config.dim), FP32::class, w), cpu, batched = true)
            for (c in 0..1) {
                assertTrue(abs(one.data.get(0, c) - batch.data.get(i, c)) < 1e-5f, "window $i, logit $c: ${one.data.get(0, c)} vs ${batch.data.get(i, c)}")
                assertTrue(abs(one.data.get(0, c) - alone.data.get(0, c)) < 1e-5f)
            }
        }
    }

    /**
     * One step of plain gradient descent moves every parameter by −lr · gradient. The gradient the tape produced is
     * read back from that move and compared with a central difference of the loss, for a sample of entries of
     * every parameter.
     */
    @Test
    fun `the tape's gradients match finite differences`() {
        val config = SmartTurnConfig(whisper = WhisperConfig(audioCtx = 400), poolHidden = 6, hidden = 8, bottleneck = 5).let { it }
        val small = Small(rows = 7, dim = config.dim)
        val random = Random(3)
        val x = FloatArray(4 * small.rows * small.dim) { random.nextFloat() * 2 - 1 }
        val y = intArrayOf(1, 0, 0, 1)
        val start = TurnHead(config, cpu, Random(4))
        val values = parametersOf(start).associate { p -> p.name to FloatArray(p.value.shape.dimensions.fold(1) { a, b -> a * b }).also { out -> p.value.data.copyToFloatArray().copyInto(out) } }

        fun loss(override: Pair<String, FloatArray>? = null): Double {
            val head = TurnHead(config, cpu, Random(4))
            for (p in parametersOf(head)) {
                val v = if (override?.first == p.name) override.second else values.getValue(p.name)
                p.value = cpu.fromFloatArray(p.value.shape, FP32::class, v)
            }
            val out = head.forward(cpu.fromFloatArray(Shape(4, small.rows, small.dim), FP32::class, x), cpu)
            return (0 until 4).sumOf { i ->
                val z = (out.data.get(i, 1) - out.data.get(i, 0)).toDouble()
                if (y[i] == 1) ln(1 + exp(-z)) else ln(1 + exp(z))
            } / 4
        }

        val lr = 1.0
        val ctx = DefaultGraphExecutionContext(baseOps = cpu.ops, phase = Phase.TRAIN, createTapeFactory = { _ -> DefaultGradientTape() })
        val trained = TurnHead(config, ctx, Random(4))
        val runner = training<FP32, Float> {
            model { trained }
            loss { CrossEntropyLoss() }
            optimizer { sgd(lr = lr).apply { trained.trainableParameters().forEach { addParameter(it) } } }
        }
        val reported = runner.step(ctx, ctx.fromFloatArray(Shape(4, small.rows, small.dim), FP32::class, x), ctx.fromIntArray<Int32, Int>(Shape(4), Int32::class, y)).data.get()
        assertTrue(abs(reported - loss()) < 1e-4, "the training loss $reported is not the cross entropy ${loss()}")

        var checked = 0
        val wrong = ArrayList<String>()
        for (p in parametersOf(trained)) {
            val before = values.getValue(p.name)
            val after = p.value.data.copyToFloatArray()
            for (i in before.indices step maxOf(1, before.size / 6)) {
                val gradient = (before[i] - after[i]) / lr
                val h = 1e-2f
                val up = loss(p.name to before.copyOf().also { it[i] += h })
                val down = loss(p.name to before.copyOf().also { it[i] -= h })
                val numeric = (up - down) / (2 * h)
                if (abs(gradient - numeric) > 2e-3 + 0.05 * abs(numeric)) wrong += "${p.name}[$i]: tape $gradient, finite difference $numeric"
                checked++
            }
        }
        assertTrue(wrong.isEmpty(), wrong.joinToString("\n"))
        println("HeadTest: $checked gradient entries of ${parametersOf(trained).size} parameters match finite differences")
    }

    private class Small(val rows: Int, val dim: Int)
}
