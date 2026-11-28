package sk.ainet.cartridge.classification.smartturn.recipe

import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonObjectBuilder
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonObject
import sk.ainet.cartridge.classification.smartturn.TurnFrontend
import sk.ainet.cartridge.classification.smartturn.TurnLogits
import java.io.File
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger

/**
 * Step `measure`: the `test` split, once, with the weights fixed.
 *
 *   --weights <smart-turn.safetensors> --manifest <dataset.json> --out <quality-report.json>
 *   [--predictions <predictions.tsv>] [--split test] [--workers <n>]
 *
 * Every recording goes through the cartridge's own front end ([TurnFrontend]) and the eager model. A recording
 * counts as predicted `complete` when that is the top class, which is a probability above 0.5: the rule upstream's
 * benchmark uses. That rule belongs to this measurement; a pack makes no decision.
 *
 * `quality` in the report has the shape of a descriptor's `quality` (metric `accuracy`): copy it into the profile's
 * `measurements.quality`. The materializer never copies it for you.
 */
public fun main(args: Array<String>) {
    val a = Args(args)
    val manifestFile = File(a.required("manifest"))
    val manifest = DatasetManifest.read(manifestFile)
    val split = a.optional("split") ?: "test"
    val entries = manifest.entries.filter { it.split == split }
    require(entries.isNotEmpty()) { "the dataset has no `$split` recordings to measure" }
    val workers = a.optional("workers")?.toInt() ?: maxOf(1, Runtime.getRuntime().availableProcessors() / 2)

    val weights = SmartTurnWeights.read(File(a.required("weights")))
    val models = ThreadLocal.withInitial { EagerSmartTurn.of(weights) }
    val root = manifestFile.absoluteFile.parentFile
    val done = AtomicInteger()
    val started = System.nanoTime()
    println("measure: ${entries.size} recordings of split `$split`, $workers workers")
    val pool = Executors.newFixedThreadPool(workers)
    val logits: List<FloatArray> = try {
        pool.invokeAll(entries.map { e ->
            Callable {
                val out = models.get().logits(TurnFrontend.features(Wav.read(File(root, e.audio))))
                val n = done.incrementAndGet()
                if (n % 250 == 0) println("measure: $n / ${entries.size}, %.2f s per recording per worker".format((System.nanoTime() - started) / 1e9 * workers / n))
                out
            }
        }).map { it.get() }
    } finally {
        pool.shutdown()
    }

    val targets = IntArray(entries.size) { entries[it].target }
    val predicted = IntArray(entries.size) { if (logits[it][1] > logits[it][0]) 1 else 0 }
    val all = TurnMetrics.of(predicted, targets)

    fun JsonObjectBuilder.groups(name: String, key: (DatasetManifest.Entry) -> String?) {
        val byKey = entries.indices.filter { key(entries[it]) != null }.groupBy { key(entries[it])!! }.toSortedMap()
        if (byKey.isEmpty()) return
        putJsonObject(name) {
            for ((k, indices) in byKey) put(k, TurnMetrics.of(IntArray(indices.size) { predicted[indices[it]] }, IntArray(indices.size) { targets[indices[it]] }).json())
        }
    }
    val report = buildJsonObject {
        putJsonObject("quality") {
            put("metric", "accuracy")
            put("value", all.accuracy)
            put("dataset", "${manifest.name ?: manifestFile.name}, $split split")
            put("dataset_digest", "sha256:" + sha256(manifestFile))
            put("harness", "MeasureCli (classification-smart-turn-iree), eager SKaiNET forward on the host, top class")
            put("samples", all.samples)
            number("precision", all.precision)
            number("recall", all.recall)
            number("f1", all.f1)
        }
        put("overall", all.json())
        groups("by_language") { it.language }
        groups("by_source") { it.source }
        putJsonObject("definitions") {
            put("accuracy", "share of recordings whose top class is their label")
            put("precision", "of the recordings predicted complete, the share labeled complete")
            put("recall", "of the recordings labeled complete, the share predicted complete")
            put("false_complete", "labeled incomplete, predicted complete: the detector would cut the speaker off")
            put("false_incomplete", "labeled complete, predicted incomplete: the detector would keep waiting")
        }
    }
    File(a.required("out")).apply { absoluteFile.parentFile.mkdirs() }.writeText(json.encodeToString(JsonObject.serializer(), report) + "\n")
    a.optional("predictions")?.let { path ->
        File(path).apply { absoluteFile.parentFile.mkdirs() }.bufferedWriter().use { w ->
            w.write("audio\tlanguage\tlabel\tlogit_incomplete\tlogit_complete\tprobability_complete\n")
            for ((i, e) in entries.withIndex()) {
                w.write("${e.audio}\t${e.language ?: ""}\t${e.label}\t${logits[i][0]}\t${logits[i][1]}\t${TurnLogits.probabilityComplete(logits[i])}\n")
            }
        }
    }
    println("measure: " + report.getValue("quality"))
    (report["by_language"] as? JsonObject)?.forEach { (k, v) -> println("measure: $k $v") }
}

/** Counts of a two-class result with `complete` as the positive class, and what follows from them. */
internal class TurnMetrics(val trueComplete: Int, val falseComplete: Int, val falseIncomplete: Int, val trueIncomplete: Int) {
    val samples: Int get() = trueComplete + falseComplete + falseIncomplete + trueIncomplete
    val accuracy: Double get() = (trueComplete + trueIncomplete).toDouble() / samples
    /** Null when nothing was predicted complete. */
    val precision: Double? get() = (trueComplete + falseComplete).takeIf { it > 0 }?.let { trueComplete.toDouble() / it }
    /** Null when nothing is labeled complete. */
    val recall: Double? get() = (trueComplete + falseIncomplete).takeIf { it > 0 }?.let { trueComplete.toDouble() / it }
    val f1: Double? get() {
        val p = precision ?: return null
        val r = recall ?: return null
        return if (p + r == 0.0) 0.0 else 2 * p * r / (p + r)
    }

    fun json(): JsonObject = buildJsonObject {
        put("samples", samples)
        put("accuracy", accuracy)
        number("precision", precision)
        number("recall", recall)
        number("f1", f1)
        put("true_complete", trueComplete)
        put("false_complete", falseComplete)
        put("false_incomplete", falseIncomplete)
        put("true_incomplete", trueIncomplete)
    }

    companion object {
        /** [predicted] and [targets] hold output indices: 0 incomplete, 1 complete. */
        fun of(predicted: IntArray, targets: IntArray): TurnMetrics {
            require(predicted.size == targets.size && predicted.isNotEmpty()) { "need one prediction per target, and at least one" }
            var tc = 0; var fc = 0; var fi = 0; var ti = 0
            for (i in predicted.indices) when {
                predicted[i] == 1 && targets[i] == 1 -> tc++
                predicted[i] == 1 -> fc++
                targets[i] == 1 -> fi++
                else -> ti++
            }
            return TurnMetrics(tc, fc, fi, ti)
        }
    }
}

private fun JsonObjectBuilder.number(name: String, value: Double?) {
    if (value != null && !value.isNaN()) put(name, JsonPrimitive(value))
}
