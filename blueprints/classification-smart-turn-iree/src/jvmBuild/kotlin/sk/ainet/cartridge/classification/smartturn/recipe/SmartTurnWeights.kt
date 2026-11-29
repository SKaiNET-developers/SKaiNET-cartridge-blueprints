package sk.ainet.cartridge.classification.smartturn.recipe

import kotlinx.io.asSink
import kotlinx.io.buffered
import sk.ainet.context.ExecutionContext
import sk.ainet.io.JvmRandomAccessSource
import sk.ainet.io.safetensors.SafeTensorsWriter
import sk.ainet.io.safetensors.StreamingSafeTensorsReader
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import sk.ainet.models.whisper.whisperHfNameFor
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** The model's parameters by name, as float32 — what `smart-turn.safetensors` holds. */
internal class SmartTurnWeights(val tensors: Map<String, Floats>, val metadata: Map<String, String> = emptyMap()) {

    /** Overwrites every parameter of [model]; names and shapes must match exactly, in both directions. */
    fun applyTo(model: SmartTurnModel, ctx: ExecutionContext) {
        val parameters = model.parameters()
        val names = parameters.map { it.name }.toSet()
        require(names == tensors.keys) { "the weights and the model disagree: file only ${tensors.keys - names}, model only ${names - tensors.keys}" }
        for (p in parameters) {
            val t = tensors.getValue(p.name)
            val expected = p.value.shape.dimensions
            require(t.shape.contentEquals(expected)) { "'${p.name}': file ${t.shape.toList()}, model ${expected.toList()}" }
            p.value = ctx.fromFloatArray(Shape(*t.shape), FP32::class, t.values)
        }
    }

    fun write(file: File) {
        file.absoluteFile.parentFile.mkdirs()
        file.outputStream().asSink().buffered().use { sink ->
            SafeTensorsWriter.write(sink) {
                metadata("model", "smart-turn")
                for ((k, v) in metadata) metadata(k, v)
                for ((name, t) in tensors.toSortedMap()) tensorF32(name, t.shape, t.values)
            }
        }
    }

    companion object {
        fun read(file: File): SmartTurnWeights = StreamingSafeTensorsReader.open(JvmRandomAccessSource.open(file)).use { reader ->
            SmartTurnWeights(
                reader.tensors.associate { t ->
                    require(t.dtype == "F32") { "${file.name}: '${t.name}' is ${t.dtype}, expected F32" }
                    val bytes = reader.loadTensorData(t)
                    val values = FloatArray(bytes.size / 4).also { ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(it) }
                    t.name to Floats(t.shape.map(Long::toInt).toIntArray(), values)
                },
                reader.metadata.toMap(),
            )
        }

        /**
         * The upstream weights under the Kotlin model's parameter names. [model] is only asked for its parameter
         * names and shapes; every tensor is checked against them.
         *
         * Encoder parameters go through SKaiNET-transformers' own name mapping to the Hugging Face name, minus its
         * `model.` prefix. Whisper's `k_proj` has no bias; the encoder still declares one, and zeros are exact.
         * The head's parameters carry the upstream names already.
         */
        fun fromUpstream(onnx: UpstreamOnnx, model: SmartTurnModel, metadata: Map<String, String> = emptyMap()): SmartTurnWeights {
            val encoderNames = model.encoder.let { e -> mutableListOf<String>().also { names -> walk(e) { names += it } } }.toSet()
            val tensors = model.parameters().associate { p ->
                val shape = p.value.shape.dimensions
                val size = shape.fold(1) { a, b -> a * b }
                val source: Floats = when {
                    p.name in encoderNames && p.name.endsWith("k_proj.bias") -> Floats(shape.copyOf(), FloatArray(size))
                    p.name in encoderNames -> {
                        val hf = whisperHfNameFor(p.name) ?: error("SKaiNET-transformers has no Hugging Face name for '${p.name}'")
                        onnx.tensor(hf.removePrefix("model."))
                    }
                    else -> onnx.tensor(p.name)
                }
                require(source.values.size == size) { "'${p.name}': upstream ${source.shape.toList()}, model ${shape.toList()}" }
                // Same values, the model's shape: a bias of one element is `[1]` on both sides, a matrix `[out, in]`.
                p.name to Floats(shape.copyOf(), source.values)
            }
            return SmartTurnWeights(tensors, metadata)
        }

        /**
         * A pretrained Whisper encoder (a Hugging Face `model.safetensors`, read into [whisper]) with the
         * parameters fitted here ([head]: the head's, and any encoder layer that was trained too), under the Kotlin
         * model's parameter names. A parameter in [head] wins over the checkpoint.
         *
         * The checkpoint holds 1,500 positions for 30 seconds; the model takes the first `audioCtx` of them, as
         * upstream does for its 8-second window. `k_proj` has no bias in Whisper; zeros are exact.
         */
        fun fromWhisper(whisper: SmartTurnWeights, head: Map<String, Floats>, model: SmartTurnModel, metadata: Map<String, String> = emptyMap()): SmartTurnWeights {
            val encoderNames = mutableSetOf<String>().also { names -> walk(model.encoder) { names += it } }
            val tensors = model.parameters().associate { p ->
                val shape = p.value.shape.dimensions
                val size = shape.fold(1) { a, b -> a * b }
                val values: FloatArray = when {
                    p.name !in encoderNames -> (head[p.name] ?: error("the head has no '${p.name}'")).values
                    head[p.name] != null -> head.getValue(p.name).values
                    p.name.endsWith("k_proj.bias") -> FloatArray(size)
                    else -> {
                        val hf = whisperHfNameFor(p.name) ?: error("SKaiNET-transformers has no Hugging Face name for '${p.name}'")
                        val source = whisper.tensors[hf] ?: whisper.tensors[hf.removePrefix("model.")] ?: error("the Whisper checkpoint has no '$hf'")
                        if (hf.endsWith("embed_positions.weight") && source.values.size > size) {
                            require(source.shape.size == 2 && source.shape[1] == shape.last()) { "'$hf': ${source.shape.toList()} does not hold rows of ${shape.last()}" }
                            source.values.copyOf(size)   // row-major: the first audioCtx positions
                        } else source.values
                    }
                }
                require(values.size == size) { "'${p.name}': source holds ${values.size} values, the model ${shape.toList()}" }
                p.name to Floats(shape.copyOf(), values)
            }
            return SmartTurnWeights(tensors, metadata)
        }

        /** The value [whisper] holds for the encoder parameter [name] of shape [shape], as [fromWhisper] maps it. */
        fun encoderValue(whisper: SmartTurnWeights, name: String, shape: IntArray): FloatArray {
            val size = shape.fold(1) { a, b -> a * b }
            if (name.endsWith("k_proj.bias")) return FloatArray(size)
            val hf = whisperHfNameFor(name) ?: error("SKaiNET-transformers has no Hugging Face name for '$name'")
            val source = whisper.tensors[hf] ?: whisper.tensors[hf.removePrefix("model.")] ?: error("the Whisper checkpoint has no '$hf'")
            val values = if (hf.endsWith("embed_positions.weight") && source.values.size > size) source.values.copyOf(size) else source.values
            require(values.size == size) { "'$name': the checkpoint holds ${values.size} values, the model ${shape.toList()}" }
            return values
        }

        private fun walk(module: sk.ainet.lang.nn.Module<FP32, Float>, visit: (String) -> Unit) {
            module.params.forEach { visit(it.name) }
            module.modules.forEach { walk(it, visit) }
        }
    }
}
