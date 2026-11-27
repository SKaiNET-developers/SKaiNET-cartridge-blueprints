package sk.ainet.cartridge.classification.smartturn.recipe

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import sk.ainet.cartridge.classification.smartturn.TurnLogits
import sk.ainet.context.DirectCpuExecutionContext
import java.io.File
import java.security.MessageDigest

/** `--name value` pairs. */
internal class Args(args: Array<String>) {
    private val values: Map<String, String> = args.toList().chunked(2).associate { pair ->
        require(pair.size == 2 && pair[0].startsWith("--")) { "expected --name value pairs, got ${args.toList()}" }
        pair[0].removePrefix("--") to pair[1]
    }

    fun optional(name: String): String? = values[name]
    fun required(name: String): String = values[name] ?: error("missing --$name")
}

/**
 * Step `convert` (flavor `upstream-v3-2`): the upstream ONNX file's weights under the Kotlin model's parameter
 * names, as safetensors. No arithmetic besides transposing the matrices ONNX stores as `[in, out]`.
 * With `--label-set`, also the pack's label set: the labels in the order of the module's output.
 *
 *   --onnx <smart-turn-v3.2-gpu.onnx> --out <smart-turn.safetensors> [--label-set <label-set.json>]
 */
public fun main(args: Array<String>) {
    val a = Args(args)
    val onnxFile = File(a.required("onnx"))
    val out = File(a.required("out"))

    val model = SmartTurnModel(SmartTurnConfig(), DirectCpuExecutionContext())
    val weights = SmartTurnWeights.fromUpstream(
        UpstreamOnnx.read(onnxFile),
        model,
        metadata = mapOf("converted_from" to onnxFile.name, "source_sha256" to sha256(onnxFile)),
    )
    weights.write(out)

    val count = weights.tensors.values.sumOf { it.values.size.toLong() }
    println("convert: ${weights.tensors.size} tensors, $count values -> $out")

    a.optional("label-set")?.let { path ->
        val labels = buildJsonObject { put("labels", JsonArray(TurnLogits.labels.map(::JsonPrimitive))) }
        File(path).apply { absoluteFile.parentFile.mkdirs() }.writeText(Json { prettyPrint = true }.encodeToString(JsonObject.serializer(), labels) + "\n")
        println("convert: label set ${TurnLogits.labels} -> $path")
    }
}

internal fun sha256(file: File): String {
    val digest = MessageDigest.getInstance("SHA-256")
    file.inputStream().use { input ->
        val buffer = ByteArray(1 shl 16)
        while (true) { val n = input.read(buffer); if (n < 0) break; digest.update(buffer, 0, n) }
    }
    return digest.digest().joinToString("") { "%02x".format(it) }
}
