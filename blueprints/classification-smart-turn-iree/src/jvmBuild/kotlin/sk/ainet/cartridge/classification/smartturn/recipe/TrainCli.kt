package sk.ainet.cartridge.classification.smartturn.recipe

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import sk.ainet.cartridge.classification.smartturn.TurnLogits
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.Phase
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.training
import sk.ainet.lang.nn.loss.CrossEntropyLoss
import sk.ainet.lang.nn.optim.adam
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import java.io.File
import kotlin.random.Random

@Serializable
internal data class TrainReport(
    val seed: Long,
    val train: Int,
    val dev: Int,
    val epochs: Int,
    val bestEpoch: Int,
    val devAccuracy: Double,
    val devAccuracyByLanguage: Map<String, Double>,
    val history: List<Epoch>,
    /** Encoder layers trained with the head; 0 is the head alone. */
    val unfrozen: Int = 0,
    val learningRate: Double? = null,
    /** The weights training started from, when not the checkpoint and a fresh head. */
    val init: String? = null,
) {
    @Serializable
    data class Epoch(val epoch: Int, val loss: Double, val devAccuracy: Double, val seconds: Double, val secondsPerStep: Double? = null)
}

/**
 * Step `train` (ADR-018): the head ([TurnHead]) fitted on the rows the frozen encoder produced, with the SKaiNET
 * training DSL. The encoder is not touched. The epoch with the best `dev` accuracy is kept.
 *
 *   --features <dir> --encoder <model.safetensors of the pinned Whisper checkpoint> --out <dir> --seed <n>
 *   [--learning-rate 0.001] [--dropout 0.1] [--batch 32] [--max-epochs 12] [--patience 3]
 *   [--init <smart-turn.safetensors>] [--max-steps <n>] [--eval-workers <n>]
 *
 * What is trained follows the features: with rows cached before the encoder's last k layers
 * (`features --unfreeze-last k`), those layers and the encoder's final norm train with the head ([TurnTail]);
 * otherwise the head alone ([TurnHead]). `--init` starts from an earlier run's weights (a head-only run, say)
 * instead of the checkpoint and a fresh head. `--max-steps` ends each epoch after that many steps, for timing.
 *
 * The loss is the cross entropy over the two logits `[0, z]`, which is the binary cross entropy of `z` with the
 * label. Everything random comes from `--seed`: the initial weights, dropout, and the order of the recordings.
 *
 * The rows of a training set do not fit in memory, so an epoch walks the shards in a shuffled order, a few at a
 * time, and shuffles the recordings within those. `dev` is held in memory.
 *
 * Writes `smart-turn.safetensors` (the encoder's weights and the fitted head: the whole model, as `convert`
 * writes it for the upstream flavor), `label-set.json` and `train-report.json`.
 */
public fun main(args: Array<String>) {
    val a = Args(args)
    val seed = a.optional("seed")?.toLong() ?: error("missing --seed: a train step states its seed (ADR-018)")
    val store = FeatureStore(File(a.required("features")))
    val encoderFile = File(a.required("encoder"))
    val out = File(a.required("out")).apply { mkdirs() }
    val batch = a.optional("batch")?.toInt() ?: 32
    val maxEpochs = a.optional("max-epochs")?.toInt() ?: 12
    val patience = a.optional("patience")?.toInt() ?: 3
    val dropout = a.optional("dropout")?.toFloat() ?: 0.1f
    val learningRate = a.optional("learning-rate")?.toDouble() ?: 1e-3
    val maxSteps = a.optional("max-steps")?.toInt() ?: Int.MAX_VALUE
    val evalWorkers = a.optional("eval-workers")?.toInt() ?: maxOf(1, Runtime.getRuntime().availableProcessors() / 2)
    val initFile = a.optional("init")?.let(::File)
    val unfrozen = store.header()?.unfrozen ?: error("no features in ${a.required("features")}")

    val shards = store.shards()
    val trainShards = shards.indices.filter { s -> shards[s].any { it.split == "train" } }
    val trainCount = shards.sumOf { s -> s.count { it.split == "train" } }
    val dev = shards.indices.flatMap { store.load(it, shards[it], "dev") }
    require(trainCount >= batch) { "the features hold $trainCount `train` recordings, fewer than one batch" }
    require(dev.isNotEmpty()) { "the features hold no `dev` recordings: the epoch is picked on dev" }

    val config = SmartTurnConfig()
    val random = Random(seed)
    val cpu = DirectCpuExecutionContext()
    val ctx = DefaultGraphExecutionContext(baseOps = cpu.ops, phase = Phase.TRAIN, createTapeFactory = { _ -> DefaultGradientTape() })
    fun build(on: sk.ainet.context.ExecutionContext, random: Random?, dropout: Float): Module<FP32, Float> =
        if (unfrozen == 0) TurnHead(config, on, random, dropout) else TurnTail(config, on, unfrozen, random, dropout)
    val model = build(ctx, random, dropout)
    val part = model as TrainablePart

    // Starting values: an earlier run's, or the checkpoint's for the encoder layers and a fresh head.
    val whisper = SmartTurnWeights.read(encoderFile)
    val init = initFile?.let { SmartTurnWeights.read(it) }
    val headNames = parametersOf(if (model is TurnTail) model.head else model).map { it.name }.toSet()
    for (p in parametersOf(model)) {
        val shape = p.value.shape.dimensions
        val values = init?.tensors?.get(p.name)?.values
            ?: if (p.name in headNames) continue else SmartTurnWeights.encoderValue(whisper, p.name, shape)
        require(values.size == p.value.shape.volume) { "'${p.name}': ${values.size} starting values for ${shape.toList()}" }
        p.value = ctx.fromFloatArray(Shape(*shape), FP32::class, values.copyOf())
    }

    val runner = training<FP32, Float> {
        model { model }
        loss { CrossEntropyLoss() }
        optimizer { adam(lr = learningRate).apply { model.trainableParameters().forEach { addParameter(it) } } }
    }

    fun snapshot(): Map<String, Floats> = parametersOf(model).associate { p -> p.name to Floats(p.value.shape.dimensions.copyOf(), p.value.data.copyToFloatArray().copyOf()) }

    // dev runs on copies, one per worker, each on its own CPU context: an encoder layer costs a second per window.
    fun devCorrect(): BooleanArray {
        val weights = snapshot()
        val result = BooleanArray(dev.size)
        val pool = java.util.concurrent.Executors.newFixedThreadPool(evalWorkers)
        val copies = ThreadLocal.withInitial {
            val own = DirectCpuExecutionContext()
            val copy = build(own, null, 0f)
            for (p in parametersOf(copy)) p.value = own.fromFloatArray(p.value.shape, FP32::class, weights.getValue(p.name).values)
            own to copy
        }
        try {
            dev.indices.chunked(16).map { chunk ->
                pool.submit {
                    val (own, copy) = copies.get()
                    val logits = (copy as TrainablePart).forward(own.fromFloatArray(Shape(chunk.size, config.rows, config.dim), FP32::class, pack(chunk.map { dev[it] })), own, batched = true)
                    for ((i, at) in chunk.withIndex()) result[at] = (if (logits.data.get(i, 1) > logits.data.get(i, 0)) 1 else 0) == dev[at].target
                }
            }.forEach { it.get() }
        } finally {
            pool.shutdown()
        }
        return result
    }

    val what = if (unfrozen == 0) "the head" else "the last $unfrozen encoder layer(s), the final norm and the head"
    println("train: $what; $trainCount train, ${dev.size} dev, seed $seed, batch $batch, learning rate $learningRate, dropout $dropout" + (initFile?.let { ", from ${it.name}" } ?: ""))
    val start = devCorrect().count { it }.toDouble() / dev.size
    println("train: dev accuracy before training %.4f".format(start))
    val history = ArrayList<TrainReport.Epoch>()
    // With a starting point that is already trained, a run must beat it to replace it.
    var best = if (initFile != null) start else -1.0; var bestEpoch = 0; var bestHead = snapshot(); var bestByLanguage = emptyMap<String, Double>()
    for (epoch in 1..maxEpochs) {
        val started = System.nanoTime()
        var loss = 0.0; var steps = 0
        part.dropout.training = dropout > 0f
        val carry = ArrayList<Example>()
        var stepSeconds = 0.0
        epochLoop@ for (group in trainShards.shuffled(random).chunked(GROUP)) {
            val examples = (carry + group.flatMap { store.load(it, shards[it], "train") }).shuffled(random)
            carry.clear()
            for (chunk in examples.chunked(batch)) {
                if (chunk.size < batch) { carry += chunk; continue }   // a short batch waits for the next group
                if (steps >= maxSteps) break@epochLoop
                val stepStarted = System.nanoTime()
                loss += runner.step(
                    ctx,
                    ctx.fromFloatArray(Shape(batch, config.rows, config.dim), FP32::class, pack(chunk)),
                    ctx.fromIntArray<Int32, Int>(Shape(batch), Int32::class, IntArray(batch) { chunk[it].target }),
                ).data.get()
                ctx.clearSession()   // the trace session keeps every tensor of a step alive until it is cleared
                steps++
                stepSeconds += (System.nanoTime() - stepStarted) / 1e9
                if (unfrozen > 0 && steps % 10 == 0) println("train: epoch $epoch, step $steps, loss %.4f, %.1f s per step".format(loss / steps, stepSeconds / steps))
            }
        }
        val correct = devCorrect()
        val accuracy = correct.count { it }.toDouble() / dev.size
        val seconds = (System.nanoTime() - started) / 1e9
        history += TrainReport.Epoch(epoch, loss / steps, accuracy, seconds, stepSeconds / steps)
        println("train: epoch $epoch  loss %.4f  dev accuracy %.4f  (%d steps, %.1f s per step, %.0f s)".format(loss / steps, accuracy, steps, stepSeconds / steps, seconds))
        if (accuracy > best) {
            best = accuracy; bestEpoch = epoch; bestHead = snapshot()
            bestByLanguage = dev.indices.groupBy { dev[it].language ?: "-" }.mapValues { (_, at) -> at.count { correct[it] }.toDouble() / at.size }.toSortedMap()
        }
        if (epoch - bestEpoch >= patience) break
    }

    SmartTurnWeights.fromWhisper(
        whisper, bestHead, SmartTurnModel(config, cpu),
        metadata = mapOf("encoder" to encoderFile.name, "encoder_sha256" to sha256(encoderFile), "seed" to seed.toString(), "epoch" to bestEpoch.toString()),
    ).write(out.resolve("smart-turn.safetensors"))
    val labels: JsonObject = buildJsonObject { putJsonArray("labels") { TurnLogits.labels.forEach { add(kotlinx.serialization.json.JsonPrimitive(it)) } } }
    out.resolve("label-set.json").writeText(json.encodeToString(JsonObject.serializer(), labels) + "\n")
    out.resolve("train-report.json").writeText(
        json.encodeToString(TrainReport.serializer(), TrainReport(seed, trainCount, dev.size, history.size, bestEpoch, best, bestByLanguage, history, unfrozen, learningRate, initFile?.let { "${it.name}, sha256:${sha256(it)}" })) + "\n",
    )
    println("train: kept epoch $bestEpoch, dev accuracy %.4f %s".format(best, bestByLanguage.map { (k, v) -> "$k %.4f".format(v) }))
}

/** Shards read together and shuffled as one: 8 x 64 recordings, about 315 MB of rows. */
private const val GROUP = 8
