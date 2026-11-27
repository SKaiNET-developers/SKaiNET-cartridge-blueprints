package sk.ainet.cartridge.classification.smartturn.recipe

import java.io.File

/**
 * What SKaiNET's ONNX reader finds in a file, one line per fact, sorted — so the listing can be compared line by
 * line with the same listing from another ONNX reader.
 *
 *   opset <domain> <version>
 *   node <op type> <count>
 *   init <name> <dims> <sum> <sum of absolute values>
 *
 * Sums are accumulated in double precision and printed with six significant digits.
 *
 *   --onnx <model.onnx> [--out <listing.txt>]
 */
public fun main(args: Array<String>) {
    val a = Args(args)
    val listing = inventory(UpstreamOnnx.read(File(a.required("onnx"))))
    val out = a.optional("out")
    if (out == null) listing.forEach(::println) else File(out).writeText(listing.joinToString("\n", postfix = "\n"))
}

internal fun inventory(onnx: UpstreamOnnx): List<String> {
    val lines = mutableListOf<String>()
    for ((domain, version) in onnx.opset) lines += "opset ${domain.ifEmpty { "ai.onnx" }} $version"
    for ((op, nodes) in onnx.nodes.groupBy { it.opType }) lines += "node $op ${nodes.size}"
    for (name in onnx.initializerNames) {
        val dims = onnx.shape(name).joinToString("x").ifEmpty { "scalar" }
        val t = runCatching { onnx.floats(name) }.getOrNull()
        lines += if (t == null) "init $name $dims non-float" else {
            var sum = 0.0
            var absolute = 0.0
            for (v in t.values) { sum += v; absolute += kotlin.math.abs(v) }
            "init $name $dims ${"%.6g".format(sum)} ${"%.6g".format(absolute)}"
        }
    }
    return lines.sorted()
}
