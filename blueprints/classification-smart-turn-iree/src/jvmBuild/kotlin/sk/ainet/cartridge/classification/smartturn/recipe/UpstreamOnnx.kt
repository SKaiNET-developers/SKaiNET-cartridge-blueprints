package sk.ainet.cartridge.classification.smartturn.recipe

import onnx.ModelProto
import onnx.NodeProto
import onnx.TensorProto
import pbandk.decodeFromByteArray
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** A float tensor as the recipe passes it around: its shape and its values, row-major. */
internal class Floats(val shape: IntArray, val values: FloatArray) {
    init { require(shape.fold(1) { a, b -> a * b } == values.size) { "shape ${shape.toList()} does not hold ${values.size} values" } }

    /** `[a, b]` → `[b, a]`. */
    fun transposed(): Floats {
        require(shape.size == 2) { "transpose needs a matrix, got ${shape.toList()}" }
        val (rows, cols) = shape
        val out = FloatArray(values.size)
        for (r in 0 until rows) for (c in 0 until cols) out[c * rows + r] = values[r * cols + c]
        return Floats(intArrayOf(cols, rows), out)
    }
}

/**
 * The upstream smart-turn ONNX file, read with SKaiNET's ONNX reader, as a source of weights by their PyTorch
 * names (`encoder.conv1.weight`, `classifier.0.bias`, …).
 *
 * The exporter kept the PyTorch name of every bias, normalization and convolution tensor and of the classifier's
 * weights. The weight of a `Linear` applied to a sequence became an anonymous `MatMul` operand (`val_17`), stored
 * transposed as `[in, out]`. Those are found through the graph, not by position:
 *
 *  - a weight with a bias is the matrix of the `MatMul` whose result the bias is added to;
 *  - `k_proj` has no bias: it is the third square `MatMul` on the input that `q_proj` and `v_proj` also read.
 */
internal class UpstreamOnnx(private val model: ModelProto) {
    private val graph = model.graph ?: error("the ONNX file has no graph")
    private val initializers: Map<String, TensorProto> = graph.initializer.associateBy { it.name }
    private val producer: Map<String, NodeProto> = graph.node.flatMap { n -> n.output.map { it to n } }.toMap()

    val initializerNames: Set<String> get() = initializers.keys
    val nodes: List<NodeProto> get() = graph.node
    val opset: Map<String, Long> get() = model.opsetImport.associate { it.domain to it.version }

    fun shape(name: String): IntArray = initializers.getValue(name).dims.map(Long::toInt).toIntArray()

    fun floats(name: String): Floats {
        val t = initializers[name] ?: error("the ONNX file has no initializer '$name'")
        require(t.dataType == TensorProto.DataType.FLOAT.value) { "'$name' is ONNX data type ${t.dataType}, expected FLOAT" }
        val values = when {
            t.rawData.array.isNotEmpty() ->
                FloatArray(t.rawData.array.size / 4).also { ByteBuffer.wrap(t.rawData.array).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(it) }
            else -> t.floatData.toFloatArray()
        }
        return Floats(shape(name), values)
    }

    /**
     * The tensor PyTorch calls [name] (without the exporter's `inner.` prefix), in PyTorch's layout: a `Linear`
     * weight is `[out, in]`.
     */
    fun tensor(name: String): Floats {
        val direct = "$PREFIX$name"
        if (direct in initializers) return floats(direct)
        require(name.endsWith(".weight")) { "the ONNX file has no tensor for '$name'" }
        val module = name.removeSuffix(".weight")
        val matrix = if (module.endsWith(".k_proj")) keyProjection(module) else operandOf(matMulBefore("$PREFIX$module.bias"))
        return floats(matrix).transposed()
    }

    /** The `MatMul` whose result the bias [biasName] is added to. */
    private fun matMulBefore(biasName: String): NodeProto {
        require(biasName in initializers) { "the ONNX file has no '$biasName' to find its weight by" }
        val adds = graph.node.filter { it.opType == "Add" && biasName in it.input }
        val add = adds.singleOrNull() ?: error("'$biasName' is added in ${adds.size} places, expected one")
        val other = add.input.single { it != biasName }
        val matMul = producer[other] ?: error("nothing produces '$other', the value '$biasName' is added to")
        require(matMul.opType == "MatMul") { "'$biasName' is added to the result of ${matMul.opType}, expected MatMul" }
        return matMul
    }

    /** The one initializer among a `MatMul`'s inputs. */
    private fun operandOf(matMul: NodeProto): String =
        matMul.input.singleOrNull { it in initializers } ?: error("MatMul '${matMul.name}' does not have exactly one constant operand")

    private fun keyProjection(module: String): String {
        val attention = module.removeSuffix(".k_proj")
        val query = matMulBefore("$PREFIX$attention.q_proj.bias")
        val value = matMulBefore("$PREFIX$attention.v_proj.bias")
        val source = query.input.single { it !in initializers }
        require(source in value.input) { "q_proj and v_proj of '$attention' do not read the same value" }
        val third = graph.node.filter { n ->
            n.opType == "MatMul" && source in n.input && n !== query && n !== value && n.input.any { it in initializers && shape(it).size == 2 }
        }
        return operandOf(third.singleOrNull() ?: error("'$attention' has ${third.size} candidates for k_proj, expected one"))
    }

    companion object {
        /** The exporter wrapped the model in a module called `inner`. */
        const val PREFIX = "inner."

        fun read(file: File): UpstreamOnnx = UpstreamOnnx(ModelProto.decodeFromByteArray(file.readBytes()))
    }
}
