package sk.ainet.cartridge.classification.smartturn.example

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import sk.ainet.audio.core.Resampler
import sk.ainet.cartridge.classification.smartturn.TurnLogits
import sk.ainet.cartridge.classification.smartturn.TurnWindow
import sk.ainet.cartridge.classification.smartturn.recipe.Args
import sk.ainet.cartridge.classification.smartturn.recipe.DatasetManifest
import sk.ainet.cartridge.classification.smartturn.recipe.Wav
import sk.ainet.cartridge.classification.smartturn.recipe.sha256
import java.io.File
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.sql.DriverManager
import kotlin.math.roundToInt

/** `samples/<name>.source.json`: where the example data is published, pinned. */
@Serializable
internal data class ExampleSource(val name: String, val url: String, val revision: String, val license: String, val terms: String, val files: List<SourceFile>) {
    @Serializable
    data class SourceFile(val path: String, val digest: String, val size: Long, val split: String)
}

/**
 * Not a recipe step: the example's data adapter. Turns the parquet files upstream publishes its smart-turn data in
 * into what the recipe's `dataset` input is: a manifest and 16 kHz mono WAV files. The only code here that knows
 * parquet (DuckDB) and FLAC; nothing of it reaches a cartridge.
 *
 *   --source <samples/smart-turn-test.source.json>[,<another>] --out <dir> --cache <dir> --accept-license <the sources' license>
 *   [--languages eng,deu] [--only <regex over file paths>] [--dev-every 10]
 *
 * The data has a license. Nothing is downloaded until `--accept-license` names it exactly: the choice is yours,
 * and it goes into your profile as the `dataset` input's license.
 *
 * A row becomes a recording labeled `complete` when its `endpoint_bool` is true and `incomplete` otherwise, in the
 * split the source file names; of a `train` file, every `--dev-every`-th recording (by its id) goes to `dev`. `language`, `dataset` and `synthetic` are carried into the manifest as `language`, `source` and `synthetic`.
 */
public fun main(args: Array<String>) {
    val a = Args(args)
    val sources = a.required("source").split(',').map { Json { ignoreUnknownKeys = true }.decodeFromString(ExampleSource.serializer(), File(it.trim()).readText()) }
    val devEvery = a.optional("dev-every")?.toInt() ?: 10
    val out = File(a.required("out")).apply { mkdirs() }
    val cache = File(a.required("cache")).apply { mkdirs() }
    for (source in sources) require(a.optional("accept-license") == source.license) {
        "${source.name} is published under ${source.license} (${source.terms}). Read the terms; if you accept them, " +
            "pass --accept-license ${source.license} (Gradle: -PacceptDatasetLicense=${source.license})."
    }
    val languages = (a.optional("languages") ?: "eng,deu").split(',').map { it.trim() }.filter { it.isNotEmpty() }
    require(languages.all { l -> l.all { it.isLetter() } }) { "--languages takes the dataset's codes, comma-separated: $languages" }
    val only = a.optional("only")?.let(::Regex)
    val taken = sources.associateWith { source -> source.files.filter { only == null || only.containsMatchIn(it.path) } }.filterValues { it.isNotEmpty() }
    require(taken.isNotEmpty()) { "--only matches no file of ${sources.map { it.name }}" }

    val http = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).build()
    val local = taken.flatMap { (source, files) -> files.map { source to it } }.associateWith { (source, f) ->
        val file = File(cache, f.path.substringAfterLast('/'))
        if (!file.isFile || "sha256:" + sha256(file) != f.digest) {
            println("prepare: fetching ${f.path} (${f.size / 1_000_000} MB)")
            val request = HttpRequest.newBuilder(URI("${source.url}/resolve/${source.revision}/${f.path}"))
            System.getenv("HF_TOKEN")?.let { request.header("Authorization", "Bearer $it") }
            val response = http.send(request.build(), HttpResponse.BodyHandlers.ofFile(file.toPath()))
            check(response.statusCode() == 200) { "${f.path}: HTTP ${response.statusCode()}" }
            check("sha256:" + sha256(file) == f.digest) { "${f.path}: digest mismatch, expected ${f.digest}. The publisher changed a pinned file; do not proceed." }
        }
        file
    }

    val entries = ArrayList<DatasetManifest.Entry>()
    val seen = HashSet<String>()
    var unverified = 0
    var resampled = 0
    DriverManager.getConnection("jdbc:duckdb:").use { db ->
        for ((sourceAndFile, file) in local) {
            val (source, f) = sourceAndFile
            val wanted = languages.joinToString(", ") { "'$it'" }
            db.createStatement().use { s ->
                s.executeQuery("SELECT id, language, endpoint_bool, dataset, audio.bytes, synthetic FROM read_parquet('${file.path}') WHERE language IN ($wanted)").use { r ->
                    while (r.next()) {
                        val id = r.getString(1); val language = r.getString(2)
                        val label = if (r.getBoolean(3)) TurnLogits.COMPLETE else TurnLogits.INCOMPLETE
                        val name = id.map { if (it.isLetterOrDigit() || it in "-_.") it else '_' }.joinToString("")
                        // No speakers are named, so `dev` is every [devEvery]-th training recording by its id.
                        val split = if (f.split == "train" && Math.floorMod(id.hashCode(), devEvery) == 0) "dev" else f.split
                        val relative = "wav/$split/$language/$name.wav"
                        check(seen.add(relative)) { "two rows of ${source.name} would be written to $relative" }
                        val wav = File(out, relative)
                        var frames = if (wav.isFile) ((wav.length() - 44) / 2).toInt() else -1   // Wav.write's own layout
                        if (frames < 0) {
                            val blob = r.getBlob(5)
                            val audio = Flac.decode(blob.getBytes(1, blob.length().toInt()), "$id in ${f.path}")
                            if (!audio.verified) unverified++
                            val pcm = if (audio.sampleRate == TurnWindow.SAMPLE_RATE_HZ && audio.bitsPerSample == 16 && audio.channels.size == 1) {
                                ShortArray(audio.frames) { audio.channels[0][it].toShort() }   // as published, bit for bit
                            } else {
                                resampled++
                                val mono = Resampler.to16k(audio.mono(), audio.sampleRate)
                                ShortArray(mono.size) { (mono[it] * 32768f).roundToInt().coerceIn(-32768, 32767).toShort() }
                            }
                            wav.parentFile.mkdirs()
                            Wav.write(wav, pcm, TurnWindow.SAMPLE_RATE_HZ)
                            frames = pcm.size
                        }
                        entries += DatasetManifest.Entry(relative, label, split, language, r.getString(4), frames.toFloat() / TurnWindow.SAMPLE_RATE_HZ, r.getBoolean(6))
                    }
                }
            }
            println("prepare: ${source.name} ${f.path} done, ${entries.size} recordings so far")
        }
    }
    entries.sortBy { it.audio }
    val manifest = File(out, "dataset.json")
    val revisions = taken.keys.joinToString(", ") { "${it.name} @ ${it.revision.take(8)}" }
    manifest.writeText(Json.encodeToString(DatasetManifest.serializer(), DatasetManifest(
        name = "$revisions, ${languages.joinToString(" + ")}",
        provenance = taken.map { (source, files) ->
            DatasetManifest.Provenance(
                name = source.name, url = source.url, revision = source.revision, license = source.license, terms = source.terms,
                selection = "${files.size} of ${source.files.size} files; rows with language in ${languages}; label complete when endpoint_bool is true; " +
                    "audio decoded from FLAC to 16 kHz mono 16-bit WAV" + (if (files.any { it.split == "train" }) "; every ${devEvery}th training recording by id is dev" else ""),
                preparedBy = "PrepareTurnDataCli (classification-smart-turn-iree)",
                files = files.map { DatasetManifest.SourceFile(it.path, it.digest) },
            )
        },
        entries = entries,
    )) + "\n")
    println("prepare: ${manifest.path}: " + entries.groupingBy { "${it.split}/${it.language}/${it.label}" }.eachCount().toSortedMap())
    if (resampled > 0) println("prepare: $resampled recordings were not 16 kHz 16-bit mono and were converted")
    if (unverified > 0) println("prepare: $unverified recordings carry no MD5 and could not be verified after decoding")
    println("prepare: %.1f hours of audio".format(entries.sumOf { (it.seconds ?: 0f).toDouble() } / 3600))
    for (source in taken.keys) println("prepare: source ${source.url} at revision ${source.revision}, license ${source.license} (${source.terms})")
}
