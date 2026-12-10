import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import sk.ainet.cartridge.host.Cartridge
import sk.ainet.cartridge.pack.PackVerifier
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.system.exitProcess

/**
 * Verifies a retrieval pack against one trusted key, loads it and asks for the neighbours of one query.
 *
 * The host knows the Runtime ABI (through cartridge-host-jvm) and reads the meaning of the bytes from the
 * descriptor: `io.input` is float32 `[n, attributes.embedding_dimensions]`, `io.output` is `topk-record-le`,
 * `attributes.top_k` 12-byte records per query of uint64 id + float32 score, little-endian. It does not know which language the runtime is written in.
 */
fun main(args: Array<String>) {
    if (args.size != 2 || '=' !in args[1]) {
        System.err.println("usage: retrieval-host-sample <pack_dir> <keyid>=<public key .pem>")
        exitProcess(2)
    }
    val (keyId, keyFile) = args[1].split('=', limit = 2)
    val trusted = mapOf(keyId to PackVerifier.parsePublicKey(File(keyFile).readText()))

    Cartridge.open(File(args[0]).toPath(), trusted).use { cartridge ->
        val io = cartridge.descriptor.getValue("io").jsonObject
        val input = io.getValue("input").jsonObject
        val output = io.getValue("output").jsonObject
        require(input.string("dtype") == "float32" && output.string("dtype") == "topk-record-le") {
            "${cartridge.id} is not a retrieval pack: ${input.string("dtype")} in, ${output.string("dtype")} out"
        }
        // The two numbers a retrieval pack fixes when it is built.
        val attributes = cartridge.descriptor.getValue("attributes").jsonObject
        val dim = attributes.getValue("embedding_dimensions").jsonPrimitive.int
        val topK = attributes.getValue("top_k").jsonPrimitive.int

        // The query of host_example.c.
        val query = ByteBuffer.allocate(4 * dim).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until dim) query.putFloat(((i * 37) % 17).toFloat() - 8.0f)

        val records = cartridge.session().use { it.infer(query.array()) }
        val view = ByteBuffer.wrap(records).order(ByteOrder.LITTLE_ENDIAN)
        for (rank in 0 until minOf(topK, records.size / 12)) {
            val id = java.lang.Long.toUnsignedString(view.getLong(12 * rank))
            val score = view.getFloat(12 * rank + 8)
            println("%2d  id %s  score %.4f".format(java.util.Locale.ROOT, rank + 1, id, score))
        }
    }
}

private fun JsonObject.string(key: String): String? = (this[key] as? JsonPrimitive)?.content
