package sk.ainet.cartridge.classification.smartturn.recipe

import java.io.File

/**
 * Step `export`: the model definition traced with the weights -> one static StableHLO function.
 *
 *   --weights <smart-turn.safetensors> --out <smart-turn.mlir>
 */
public fun main(args: Array<String>) {
    val a = Args(args)
    val out = File(a.required("out"))
    val mlir = SmartTurnExport.stableHlo(SmartTurnWeights.read(File(a.required("weights"))))
    out.absoluteFile.parentFile.mkdirs()
    out.writeText(mlir)
    println("export: ${SmartTurnExport.FUNCTION}, ${mlir.length / (1024 * 1024)} MiB of StableHLO -> $out")
}
