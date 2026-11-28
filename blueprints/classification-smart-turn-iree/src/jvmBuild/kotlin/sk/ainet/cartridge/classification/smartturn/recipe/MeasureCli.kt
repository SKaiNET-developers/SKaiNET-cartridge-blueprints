package sk.ainet.cartridge.classification.smartturn.recipe

import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonObjectBuilder
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonObject
import sk.ainet.cartridge.classification.smartturn.TurnFrontend
import sk.ainet.cartridge.classification.smartturn.TurnLogits
import sk.ainet.cartridge.classification.smartturn.TurnWindow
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
 * The same measurement of the compiled module, in two more runs around `iree-run-module` (task `measureModule`):
 *
 *   --manifest <dataset.json> --write-inputs <dir>                       one `input-<i>.npy` log-mel per recording
 *   --manifest <dataset.json> --module-outputs <dir> --out <report.json> [--compare <predictions.tsv> --tolerance 0.001]
 *
 * With `--module-outputs` the logits are read from `output-<i>.npy` instead of computed, and `--compare` checks them
 * against the predictions an eager run wrote: the largest logit difference within the tolerance, the same top class.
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
    val digest = "sha256:" + sha256(manifestFile)
    println("measure: dataset ${manifest.name ?: manifestFile.name}")
    println("measure:   manifest ${manifestFile.path}, $digest")
    manifest.provenance?.let { p ->
        println("measure:   source ${p.url} at revision ${p.revision}, ${p.files.size} files")
        println("measure:   license ${p.license}" + (p.terms?.let { " ($it)" } ?: ""))
        p.selection?.let { println("measure:   selection: $it") }
    } ?: println("measure:   the manifest states no provenance")
    for ((group, n) in entries.groupingBy { "${it.language ?: "-"} / ${it.label}" }.eachCount().toSortedMap()) println("measure:   %-18s %6d".format(group, n))
    if (entries.all { it.synthetic != null }) println("measure:   ${entries.count { it.synthetic == false }} recorded from people, ${entries.count { it.synthetic == true }} synthesized")
    val seconds = entries.mapNotNull { it.seconds }.sorted()
    if (seconds.size == entries.size) {
        println("measure:   %.1f hours of audio; shortest %.2f s, median %.2f s, longest %.2f s; %d longer than the 8 s the model hears".format(
            seconds.sum() / 3600, seconds.first(), seconds[seconds.size / 2], seconds.last(), seconds.count { it > 8f }))
    }
    val workers = a.optional("workers")?.toInt() ?: maxOf(1, Runtime.getRuntime().availableProcessors() / 2)

    val root = manifestFile.absoluteFile.parentFile
    val done = AtomicInteger()
    val started = System.nanoTime()
    fun <T> each(what: String, work: (Int, DatasetManifest.Entry) -> T): List<T> {
        println("measure: $what, ${entries.size} recordings of split `$split`, $workers workers")
        val pool = Executors.newFixedThreadPool(workers)
        try {
            return pool.invokeAll(entries.mapIndexed { i, e ->
                Callable {
                    val out = work(i, e)
                    val n = done.incrementAndGet()
                    if (n % 250 == 0) println("measure: $n / ${entries.size}, %.2f s per recording per worker".format((System.nanoTime() - started) / 1e9 * workers / n))
                    out
                }
            }).map { it.get() }
        } finally {
            pool.shutdown()
        }
    }

    a.optional("write-inputs")?.let { path ->
        val dir = File(path).apply { mkdirs() }
        dir.listFiles { f -> f.extension == "npy" }?.forEach { it.delete() }
        each("log-mels for the compiled module") { i, e ->
            Npy.write(File(dir, "input-$i.npy"), intArrayOf(1, TurnWindow.MEL_BINS, TurnWindow.MEL_FRAMES), TurnFrontend.features(Wav.read(File(root, e.audio))))
        }
        println("measure: ${entries.size} inputs in $dir")
        return
    }
    val moduleOutputs = a.optional("module-outputs")?.let(::File)
    val logits: List<FloatArray> = if (moduleOutputs != null) {
        entries.indices.map { i ->
            val file = File(moduleOutputs, "output-$i.npy")
            check(file.isFile) { "the module left no output for recording $i (${entries[i].audio}): ${file.path}" }
            Npy.read(file).also { check(it.size == TurnLogits.labels.size) { "${file.name}: ${it.size} values, expected ${TurnLogits.labels.size} logits" } }
        }
    } else {
        val weights = SmartTurnWeights.read(File(a.required("weights")))
        val models = ThreadLocal.withInitial { EagerSmartTurn.of(weights) }
        each("eager model") { _, e -> models.get().logits(TurnFrontend.features(Wav.read(File(root, e.audio)))) }
    }
    val harness = if (moduleOutputs != null) "IREE module compiled for the host CPU, run with iree-run-module" else "eager SKaiNET forward on the host"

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
            put("dataset_digest", digest)
            put("harness", "MeasureCli (classification-smart-turn-iree), $harness, top class")
            put("samples", all.samples)
            number("precision", all.precision)
            number("recall", all.recall)
            number("f1", all.f1)
        }
        putJsonObject("dataset") {
            put("name", manifest.name ?: manifestFile.name)
            put("manifest_digest", digest)
            put("split", split)
            manifest.provenance?.let { put("provenance", json.encodeToJsonElement(DatasetManifest.Provenance.serializer(), it)) }
            putJsonObject("recordings") {
                put("total", entries.size)
                putJsonObject("by_language_and_label") {
                    for ((group, n) in entries.groupingBy { "${it.language ?: "-"}/${it.label}" }.eachCount().toSortedMap()) put(group, n)
                }
                putJsonObject("by_source") {
                    for ((group, n) in entries.groupingBy { it.source ?: "-" }.eachCount().toSortedMap()) put(group, n)
                }
                if (entries.all { it.synthetic != null }) {
                    put("recorded", entries.count { it.synthetic == false })
                    put("synthesized", entries.count { it.synthetic == true })
                }
            }
            if (seconds.size == entries.size) putJsonObject("audio") {
                put("hours", seconds.sum().toDouble() / 3600)
                put("shortest_seconds", seconds.first())
                put("median_seconds", seconds[seconds.size / 2])
                put("longest_seconds", seconds.last())
                put("longer_than_window", seconds.count { it > 8f })
            }
        }
        put("overall", all.json())
        groups("by_language") { it.language }
        groups("by_source") { it.source }
        groups("by_origin") { e -> e.synthetic?.let { if (it) "synthesized" else "recorded" } }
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
    a.optional("compare")?.let { path ->
        val tolerance = a.optional("tolerance")?.toFloat() ?: 1e-3f
        val rows = File(path).readLines().drop(1).map { it.split('\t') }
        check(rows.size == entries.size) { "$path holds ${rows.size} recordings, the dataset's `$split` split ${entries.size}" }
        var worst = 0f
        var flipped = 0
        for ((i, row) in rows.withIndex()) {
            check(row[0] == entries[i].audio) { "$path, row ${i + 1}: ${row[0]}, expected ${entries[i].audio}" }
            val other = floatArrayOf(row[3].toFloat(), row[4].toFloat())
            worst = maxOf(worst, kotlin.math.abs(other[0] - logits[i][0]), kotlin.math.abs(other[1] - logits[i][1]))
            if ((other[1] > other[0]) != (logits[i][1] > logits[i][0])) flipped++
        }
        println("measure: against $path: max |logit difference| %.2e, top class differs on $flipped of ${rows.size}".format(worst))
        check(flipped == 0) { "the top class differs on $flipped recordings" }
        check(worst <= tolerance) { "largest logit difference $worst exceeds $tolerance" }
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
