package sk.ainet.cartridge.classification.smartturn.recipe

import kotlinx.io.asSink
import kotlinx.io.buffered
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import sk.ainet.cartridge.classification.smartturn.TurnFrontend
import sk.ainet.cartridge.classification.smartturn.TurnWindow
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.io.JvmRandomAccessSource
import sk.ainet.io.safetensors.SafeTensorsWriter
import sk.ainet.io.safetensors.StreamingSafeTensorsReader
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger

/** A recording as the head sees it: the frozen encoder's rows `[rows, dim]`, and its label's output index. */
internal class Example(val rows: FloatArray, val target: Int, val language: String?)

/** Rows of [examples] as one `[batch, rows, dim]` block. */
internal fun pack(examples: List<Example>): FloatArray {
    val size = examples[0].rows.size
    return FloatArray(examples.size * size).also { x -> for ((i, e) in examples.withIndex()) e.rows.copyInto(x, i * size) }
}

/** The frozen encoder: 16 kHz audio of any length → the rows the head is trained on, through the cartridge's own front end. */
internal class EncoderRows(private val model: SmartTurnModel, private val cpu: DirectCpuExecutionContext, private val skipLast: Int = 0) {
    private val ctx = PinnedFixes(cpu)
    private val parts = EncoderParts(model.encoder, model.config)

    /** The rows the frozen part leaves: the encoder's output, or with [skipLast] the rows before its last layers. */
    fun rows(pcm: FloatArray): FloatArray {
        val mel = cpu.fromFloatArray<FP32, Float>(Shape(1, TurnWindow.MEL_BINS, TurnWindow.MEL_FRAMES), FP32::class, TurnFrontend.features(pcm))
        val out = parts.prefix(mel, ctx, skipLast)
        check(out.shape.volume == model.config.rows * model.config.dim) { "the encoder returned ${out.shape}, expected ${model.config.rows} x ${model.config.dim}" }
        return out.data.copyToFloatArray()
    }

    companion object {
        /** [whisper] is a Hugging Face Whisper checkpoint; the head stays zero and is never run. */
        fun of(whisper: SmartTurnWeights, config: SmartTurnConfig = SmartTurnConfig(), skipLast: Int = 0): EncoderRows {
            val cpu = DirectCpuExecutionContext()
            val model = SmartTurnModel(config, cpu)
            val zeroHead = parametersOf(model.head).associate { p -> p.name to Floats(p.value.shape.dimensions.copyOf(), FloatArray(p.value.shape.volume)) }
            SmartTurnWeights.fromWhisper(whisper, zeroHead, model).applyTo(model, cpu)
            return EncoderRows(model, cpu, skipLast)
        }
    }
}

/**
 * The `features` product: the encoder rows of every `train` and `dev` recording of a manifest, in shards of
 * [SHARD] recordings. `shard-NNNNN.safetensors` holds `rows` `[n, rows, dim]`; `shard-NNNNN.json` says which
 * recordings. A shard is complete when its json exists (written last), which is what makes the step resumable.
 */
internal class FeatureStore(private val dir: File) {
    @Serializable
    data class Header(
        val manifest: String,
        val encoder: String,
        val rows: Int,
        val dim: Int,
        val entries: Int,
        /** How many of the encoder's last layers are left out of the rows, to be trained; 0 is the whole encoder. */
        val unfrozen: Int = 0,
    )

    @Serializable
    data class Shard(val entries: List<Item>)

    @Serializable
    data class Item(val audio: String, val label: String, val split: String, val language: String? = null)

    private val headerFile = File(dir, "features.json")

    fun header(): Header? = headerFile.takeIf { it.isFile }?.let { json.decodeFromString(Header.serializer(), it.readText()) }

    /** Starts over unless the directory already holds features for exactly this [header]. */
    fun open(header: Header) {
        if (header() != header) {
            dir.deleteRecursively()
            dir.mkdirs()
            headerFile.writeText(json.encodeToString(Header.serializer(), header))
        }
    }

    fun has(shard: Int): Boolean = meta(shard).isFile

    fun write(shard: Int, items: List<Item>, rows: List<FloatArray>, header: Header) {
        val size = header.rows * header.dim
        val all = FloatArray(items.size * size)
        for ((i, r) in rows.withIndex()) r.copyInto(all, i * size)
        val tmp = File(dir, "shard-%05d.tmp".format(shard))
        tmp.outputStream().asSink().buffered().use { sink -> SafeTensorsWriter.write(sink) { tensorF32("rows", intArrayOf(items.size, header.rows, header.dim), all) } }
        check(tmp.renameTo(data(shard))) { "could not move ${tmp.name} into place" }
        meta(shard).writeText(json.encodeToString(Shard.serializer(), Shard(items)))
    }

    /** What each shard holds, in order. Fails when a shard is missing. */
    fun shards(): List<List<Item>> {
        val header = header() ?: error("no features in $dir")
        val out = ArrayList<List<Item>>()
        var seen = 0
        while (seen < header.entries) {
            check(has(out.size)) { "features are incomplete: shard ${out.size} is missing in $dir" }
            out += json.decodeFromString(Shard.serializer(), meta(out.size).readText()).entries
            seen += out.last().size
        }
        return out
    }

    /** The examples of [split] in shard [shard]. */
    fun load(shard: Int, items: List<Item>, split: String): List<Example> {
        if (items.none { it.split == split }) return emptyList()
        val header = header()!!
        val size = header.rows * header.dim
        val all = StreamingSafeTensorsReader.open(JvmRandomAccessSource.open(data(shard))).use { reader ->
            val bytes = reader.loadTensorData(reader.tensors.single())
            FloatArray(bytes.size / 4).also { ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(it) }
        }
        return items.mapIndexedNotNull { i, item ->
            if (item.split != split) null
            else Example(all.copyOfRange(i * size, (i + 1) * size), DatasetManifest.Entry(item.audio, item.label, item.split).target, item.language)
        }
    }

    private fun data(shard: Int) = File(dir, "shard-%05d.safetensors".format(shard))
    private fun meta(shard: Int) = File(dir, "shard-%05d.json".format(shard))

    companion object {
        const val SHARD = 64
    }
}

/**
 * Step `features`: every `train` and `dev` recording of the dataset manifest through the frozen encoder, cached.
 * The `test` split is left out: it is measured end to end by `measure`.
 *
 *   --manifest <dataset.json> --encoder <model.safetensors of the pinned Whisper checkpoint> --out <dir> [--workers <n>]
 *   [--unfreeze-last <k>]
 *
 * With `--unfreeze-last k` the rows are cached before the encoder's last k layers, which `train` then fits too.
 *
 * Resumable: a finished shard is never recomputed, so an interrupted run continues where it stopped.
 * A recording takes 400 x 384 float32 values, 0.6 MB: plan about 10 GB per 16,000 recordings.
 */
public fun main(args: Array<String>) {
    val a = Args(args)
    val manifestFile = File(a.required("manifest"))
    val encoderFile = File(a.required("encoder"))
    val workers = a.optional("workers")?.toInt() ?: maxOf(1, Runtime.getRuntime().availableProcessors() / 2)
    val manifest = DatasetManifest.read(manifestFile)
    val entries = manifest.entries.filter { it.split == "train" || it.split == "dev" }
    require(entries.isNotEmpty()) { "the dataset has no `train` or `dev` recordings" }
    entries.forEach { it.target }   // every label is one of the model's, before hours of work
    val config = SmartTurnConfig()
    val unfrozen = a.optional("unfreeze-last")?.toInt() ?: 0
    require(unfrozen in 0..config.whisper.encoderLayers) { "--unfreeze-last must be 0 to ${config.whisper.encoderLayers}, got $unfrozen" }
    val store = FeatureStore(File(a.required("out")))
    val header = FeatureStore.Header("sha256:" + sha256(manifestFile), "sha256:" + sha256(encoderFile), config.rows, config.dim, entries.size, unfrozen)
    store.open(header)

    println("features: dataset ${manifest.name ?: manifestFile.name}, ${header.manifest}")
    manifest.describe("features")
    val shards = entries.chunked(FeatureStore.SHARD)
    val todo = shards.indices.filter { !store.has(it) }
    println("features: ${entries.size} recordings (${entries.count { it.split == "train" }} train, ${entries.count { it.split == "dev" }} dev), ${shards.size} shards, ${todo.size} to compute, $workers workers")

    val whisper = SmartTurnWeights.read(encoderFile)
    if (unfrozen > 0) println("features: rows before the encoder's last $unfrozen layer(s), which train fits")
    val encoders = ThreadLocal.withInitial { EncoderRows.of(whisper, config, unfrozen) }
    val pool = Executors.newFixedThreadPool(workers)
    val done = AtomicInteger(shards.size - todo.size)
    val started = System.nanoTime()
    val root = manifestFile.absoluteFile.parentFile
    try {
        todo.map { shard ->
            pool.submit {
                val encoder = encoders.get()
                val rows = shards[shard].map { encoder.rows(Wav.read(File(root, it.audio))) }
                store.write(shard, shards[shard].map { FeatureStore.Item(it.audio, it.label, it.split, it.language) }, rows, header)
                val n = done.incrementAndGet()
                if (n % 10 == 0 || n == shards.size) {
                    val perShard = (System.nanoTime() - started) / 1e9 / (n - (shards.size - todo.size))
                    println("features: shard $n/${shards.size}, about %.0f minutes left".format(perShard * (shards.size - n) / 60))
                }
            }
        }.forEach { it.get() }
    } finally {
        pool.shutdown()
    }
    println("features: ${shards.size} shards in ${a.required("out")}")
}
