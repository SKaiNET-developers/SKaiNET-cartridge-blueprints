package sk.ainet.cartridge.classification.smartturn.recipe

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import sk.ainet.cartridge.classification.smartturn.TurnLogits
import sk.ainet.cartridge.classification.smartturn.TurnWindow
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

@OptIn(kotlinx.serialization.ExperimentalSerializationApi::class)
internal val json = Json { prettyPrint = true; ignoreUnknownKeys = true; encodeDefaults = true; explicitNulls = false }

/** The `dataset` input (schema/dataset-manifest.schema.json). Audio paths are relative to the manifest. */
@Serializable
internal data class DatasetManifest(val name: String? = null, val provenance: List<Provenance> = emptyList(), val entries: List<Entry>) {
    /** Where the recordings come from and under what terms. Reports and logs repeat it. */
    @Serializable
    data class Provenance(
        val name: String? = null,
        val url: String,
        val revision: String,
        val license: String,
        val terms: String? = null,
        val selection: String? = null,
        @kotlinx.serialization.SerialName("prepared_by") val preparedBy: String? = null,
        val files: List<SourceFile> = emptyList(),
    )

    @Serializable
    data class SourceFile(val path: String, val digest: String)

    @Serializable
    data class Entry(val audio: String, val label: String, val split: String, val language: String? = null, val source: String? = null, val seconds: Float? = null, val synthetic: Boolean? = null) {
        /** The index of [label] in the model's output. */
        val target: Int get() = TurnLogits.labels.indexOf(label).also { require(it >= 0) { "$audio: label '$label' is not one of ${TurnLogits.labels}" } }
    }

    /** Where the data comes from, for a step's log. */
    fun describe(step: String) {
        if (provenance.isEmpty()) println("$step:   the manifest states no provenance")
        for (p in provenance) {
            println("$step:   source ${p.url} at revision ${p.revision}, ${p.files.size} files")
            println("$step:   license ${p.license}" + (p.terms?.let { " ($it)" } ?: ""))
            p.selection?.let { println("$step:   selection: $it") }
        }
    }

    companion object {
        fun read(file: File): DatasetManifest = json.decodeFromString(serializer(), file.readText())
    }
}

/** 16 kHz mono PCM as floats in [-1, 1]: WAV files of 16-bit integer or 32-bit float samples. */
internal object Wav {
    fun read(file: File): FloatArray {
        val bytes = file.readBytes()
        val name = file.path
        val b = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        require(bytes.size >= 12 && String(bytes, 0, 4) == "RIFF" && String(bytes, 8, 4) == "WAVE") { "$name is not a WAV file" }
        var at = 12
        var format = 0; var channels = 0; var rate = 0; var bits = 0
        while (at + 8 <= bytes.size) {
            val id = String(bytes, at, 4)
            val size = b.getInt(at + 4)
            val body = at + 8
            if (id == "fmt ") {
                format = b.getShort(body).toInt() and 0xffff
                channels = b.getShort(body + 2).toInt()
                rate = b.getInt(body + 4)
                bits = b.getShort(body + 14).toInt()
                if (format == 0xfffe) format = b.getShort(body + 24).toInt() and 0xffff   // WAVE_FORMAT_EXTENSIBLE
            } else if (id == "data") {
                require(channels >= 1) { "$name: the data chunk comes before the format" }
                require((format == 1 && bits == 16) || (format == 3 && bits == 32)) { "$name: format $format with $bits bits; expected 16-bit PCM or 32-bit float" }
                require(rate == TurnWindow.SAMPLE_RATE_HZ) { "$name is $rate Hz; expected ${TurnWindow.SAMPLE_RATE_HZ} Hz. Resample it first." }
                val width = bits / 8
                val frames = minOf(size, bytes.size - body) / (width * channels)
                return FloatArray(frames) { i ->
                    var sum = 0f
                    for (c in 0 until channels) {
                        val p = body + (i * channels + c) * width
                        sum += if (format == 1) b.getShort(p) / 32768f else b.getFloat(p)
                    }
                    sum / channels
                }
            }
            at = body + size + (size and 1)
        }
        error("$name has no data chunk")
    }

    /** 16-bit mono. */
    fun write(file: File, pcm: ShortArray, rate: Int) {
        val data = ByteBuffer.allocate(44 + pcm.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        data.put("RIFF".toByteArray()).putInt(36 + pcm.size * 2).put("WAVE".toByteArray())
        data.put("fmt ".toByteArray()).putInt(16).putShort(1).putShort(1).putInt(rate).putInt(rate * 2).putShort(2).putShort(16)
        data.put("data".toByteArray()).putInt(pcm.size * 2)
        for (s in pcm) data.putShort(s)
        file.writeBytes(data.array())
    }
}
