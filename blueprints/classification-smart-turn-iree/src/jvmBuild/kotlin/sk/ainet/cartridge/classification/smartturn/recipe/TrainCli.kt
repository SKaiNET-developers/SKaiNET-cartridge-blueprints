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
) {
    @Serializable
    data class Epoch(val epoch: Int, val loss: Double, val devAccuracy: Double, val seconds: Double)
}

/**
 * Step `train` (ADR-018): the head ([TurnHead]) fitted on the rows the frozen encoder produced, with the SKaiNET
 * training DSL. The encoder is not touched. The epoch with the best `dev` accuracy is kept.
 *
 *   --features <dir> --encoder <model.safetensors of the pinned Whisper checkpoint> --out <dir> --seed <n>
 *   [--learning-rate 0.001] [--dropout 0.1] [--batch 32] [--max-epochs 12] [--patience 3]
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
    val head = TurnHead(config, ctx, random, dropout)
    val runner = training<FP32, Float> {
        model { head }
        loss { CrossEntropyLoss() }
        optimizer { adam(lr = learningRate).apply { head.trainableParameters().forEach { addParameter(it) } } }
    }

    fun snapshot(): Map<String, Floats> = parametersOf(head).associate { p -> p.name to Floats(p.value.shape.dimensions.copyOf(), p.value.data.copyToFloatArray().copyOf()) }
    fun devCorrect(): BooleanArray {
        head.dropout.training = false
        val result = BooleanArray(dev.size)
        for (chunk in dev.indices.chunked(64)) {
            val logits = head.forward(cpu.fromFloatArray(Shape(chunk.size, config.rows, config.dim), FP32::class, pack(chunk.map { dev[it] })), cpu, batched = true)
            for ((i, at) in chunk.withIndex()) result[at] = (if (logits.data.get(i, 1) > logits.data.get(i, 0)) 1 else 0) == dev[at].target
        }
        return result
    }

    println("train: $trainCount train, ${dev.size} dev, seed $seed, batch $batch, learning rate $learningRate, dropout $dropout")
    val history = ArrayList<TrainReport.Epoch>()
    var best = -1.0; var bestEpoch = 0; var bestHead = snapshot(); var bestByLanguage = emptyMap<String, Double>()
    for (epoch in 1..maxEpochs) {
        val started = System.nanoTime()
        var loss = 0.0; var steps = 0
        head.dropout.training = dropout > 0f
        val carry = ArrayList<Example>()
        for (group in trainShards.shuffled(random).chunked(GROUP)) {
            val examples = (carry + group.flatMap { store.load(it, shards[it], "train") }).shuffled(random)
            carry.clear()
            for (chunk in examples.chunked(batch)) {
                if (chunk.size < batch) { carry += chunk; continue }   // a short batch waits for the next group
                loss += runner.step(
                    ctx,
                    ctx.fromFloatArray(Shape(batch, config.rows, config.dim), FP32::class, pack(chunk)),
                    ctx.fromIntArray<Int32, Int>(Shape(batch), Int32::class, IntArray(batch) { chunk[it].target }),
                ).data.get()
                ctx.clearSession()   // the trace session keeps every tensor of a step alive until it is cleared
                steps++
            }
        }
        val correct = devCorrect()
        val accuracy = correct.count { it }.toDouble() / dev.size
        val seconds = (System.nanoTime() - started) / 1e9
        history += TrainReport.Epoch(epoch, loss / steps, accuracy, seconds)
        println("train: epoch $epoch  loss %.4f  dev accuracy %.4f  (%d steps, %.0f s)".format(loss / steps, accuracy, steps, seconds))
        if (accuracy > best) {
            best = accuracy; bestEpoch = epoch; bestHead = snapshot()
            bestByLanguage = dev.indices.groupBy { dev[it].language ?: "-" }.mapValues { (_, at) -> at.count { correct[it] }.toDouble() / at.size }.toSortedMap()
        }
        if (epoch - bestEpoch >= patience) break
    }

    val model = SmartTurnModel(config, cpu)
    SmartTurnWeights.fromWhisper(
        SmartTurnWeights.read(encoderFile), bestHead, model,
        metadata = mapOf("encoder" to encoderFile.name, "encoder_sha256" to sha256(encoderFile), "seed" to seed.toString(), "epoch" to bestEpoch.toString()),
    ).write(out.resolve("smart-turn.safetensors"))
    val labels: JsonObject = buildJsonObject { putJsonArray("labels") { TurnLogits.labels.forEach { add(kotlinx.serialization.json.JsonPrimitive(it)) } } }
    out.resolve("label-set.json").writeText(json.encodeToString(JsonObject.serializer(), labels) + "\n")
    out.resolve("train-report.json").writeText(
        json.encodeToString(TrainReport.serializer(), TrainReport(seed, trainCount, dev.size, history.size, bestEpoch, best, bestByLanguage, history)) + "\n",
    )
    println("train: kept epoch $bestEpoch, dev accuracy %.4f %s".format(best, bestByLanguage.map { (k, v) -> "$k %.4f".format(v) }))
}

/** Shards read together and shuffled as one: 8 x 64 recordings, about 315 MB of rows. */
private const val GROUP = 8
