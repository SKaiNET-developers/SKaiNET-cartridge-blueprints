package sk.ainet.cartridge.retrieval.turbovec

import java.io.File
import kotlin.system.exitProcess

/**
 * The blueprint's `quantize` step as a command: raw embeddings in, frozen index file out.
 *
 * `BuildIndex <vectors.f32> <dim> <bit_width> <out.tvim>`; the input is row-major little-endian float32 and row
 * `i` gets id `i`. Same arguments and same output bytes as the Rust tool `build_index`.
 */
public fun main(args: Array<String>) {
    if (args.size != 4) {
        System.err.println("usage: BuildIndex <vectors.f32> <dim> <bit_width> <out.tvim>")
        exitProcess(2)
    }
    val dim = args[1].toInt()
    val bits = args[2].toInt()
    val vectors = floatsFromLittleEndian(File(args[0]).readBytes())
    val image = TurbovecRetriever.buildIndex(vectors, dim, bits)
    File(args[3]).apply { parentFile?.mkdirs() }.writeBytes(image)
    println("wrote ${args[3]} (${vectors.size / dim} vectors, dim $dim, $bits-bit)")
}
