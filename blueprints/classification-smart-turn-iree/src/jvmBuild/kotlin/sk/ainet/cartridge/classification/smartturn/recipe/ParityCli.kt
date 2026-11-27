package sk.ainet.cartridge.classification.smartturn.recipe

import sk.ainet.cartridge.classification.smartturn.TurnFrontend
import sk.ainet.cartridge.classification.smartturn.TurnLogits
import sk.ainet.cartridge.classification.smartturn.TurnWindow
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlin.random.Random

/**
 * Verification `host-parity`: the compiled module against the eager model, on this machine. Two runs around one
 * `iree-run-module` call per input (the `parityHost` task runs all three):
 *
 *   --mode write   --weights <smart-turn.safetensors> --dir <io>
 *   --mode compare --dir <io> --tolerance 0.001
 *
 * `write` leaves `input-<i>.npy` (`[1, 80, 800]`) and `expected-<i>.npy` (the eager logits); `compare` reads
 * `output-<i>.npy`.
 */
public fun main(args: Array<String>) {
    val a = Args(args)
    val dir = File(a.required("dir"))
    when (val mode = a.required("mode")) {
        "write" -> {
            dir.mkdirs()
            dir.listFiles { f -> f.extension == "npy" }?.forEach { it.delete() }
            val eager = EagerSmartTurn.of(File(a.required("weights")))
            val inputs = ParityInputs.all()
            for ((i, input) in inputs.withIndex()) {
                Npy.write(File(dir, "input-$i.npy"), intArrayOf(1, TurnWindow.MEL_BINS, TurnWindow.MEL_FRAMES), input.second)
                Npy.write(File(dir, "expected-$i.npy"), intArrayOf(1, TurnLogits.labels.size), eager.logits(input.second))
            }
            println("parity: ${inputs.size} inputs in $dir")
        }
        "compare" -> {
            val tolerance = a.required("tolerance").toFloat()
            val names = ParityInputs.all().map { it.first }
            var worst = 0f
            for ((i, name) in names.withIndex()) {
                val expected = Npy.read(File(dir, "expected-$i.npy"))
                val got = Npy.read(File(dir, "output-$i.npy"))
                check(got.size == expected.size) { "input $i: ${got.size} logits from the module, ${expected.size} from the eager model" }
                val difference = expected.indices.maxOf { abs(expected[it] - got[it]) }
                println("host-parity: %-22s eager %.6f  module %.6f  |logit diff| %.2e".format(name, TurnLogits.probabilityComplete(expected), TurnLogits.probabilityComplete(got), difference))
                check((got[1] > got[0]) == (expected[1] > expected[0])) { "input $i: the compiled module and the eager model disagree on the top class" }
                if (difference > worst) worst = difference
            }
            check(worst <= tolerance) { "largest logit difference $worst exceeds $tolerance" }
            println("parity: ${names.size} inputs, max |difference| $worst (tolerance $tolerance)")
        }
        else -> error("unknown --mode '$mode': write or compare")
    }
}

/** Log-mels the parity checks run on: synthetic audio through the real front end, and one random block. Seeded. */
internal object ParityInputs {
    fun all(): List<Pair<String, FloatArray>> {
        val rate = TurnWindow.SAMPLE_RATE_HZ
        val random = Random(20261127)
        fun tone(seconds: Float, hz: Double) = FloatArray((seconds * rate).toInt()) { (0.3 * sin(2 * PI * hz * it / rate)).toFloat() }
        fun noise(seconds: Float, level: Float) = FloatArray((seconds * rate).toInt()) { (random.nextFloat() * 2 - 1) * level }
        val sweep = FloatArray(6 * rate) { i -> (0.4 * sin(2 * PI * (120.0 + 40.0 * i / rate) * i / rate) * (0.5 + 0.5 * sin(2 * PI * 3.0 * i / rate))).toFloat() }
        return listOf(
            "tone 2 s, padded" to TurnFrontend.features(tone(2f, 220.0)),
            "noise 8 s" to TurnFrontend.features(noise(8f, 0.1f)),
            "modulated sweep 6 s" to TurnFrontend.features(sweep),
            "tone then noise 10 s" to TurnFrontend.features(tone(7f, 330.0) + noise(3f, 0.02f)),
            "random mel" to FloatArray(TurnWindow.MEL_BINS * TurnWindow.MEL_FRAMES) { random.nextFloat() * 2.5f - 1f },
        )
    }
}

/** NumPy `.npy` files of little-endian float32, the format `iree-run-module` reads and writes. */
internal object Npy {
    fun write(file: File, shape: IntArray, values: FloatArray) {
        var header = "{'descr': '<f4', 'fortran_order': False, 'shape': (${shape.joinToString(", ")}${if (shape.size == 1) "," else ""}), }"
        header += " ".repeat((64 - (10 + header.length + 1) % 64) % 64) + "\n"
        val out = ByteBuffer.allocate(10 + header.length + values.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        out.put(byteArrayOf(0x93.toByte(), 'N'.code.toByte(), 'U'.code.toByte(), 'M'.code.toByte(), 'P'.code.toByte(), 'Y'.code.toByte(), 1, 0))
        out.putShort(header.length.toShort()).put(header.toByteArray(Charsets.US_ASCII))
        for (v in values) out.putFloat(v)
        file.writeBytes(out.array())
    }

    fun read(file: File): FloatArray {
        val bytes = file.readBytes()
        val b = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val major = bytes[6].toInt()
        val headerLength = if (major == 1) b.getShort(8).toInt() and 0xffff else b.getInt(8)
        val start = (if (major == 1) 10 else 12) + headerLength
        val header = String(bytes, 0, start, Charsets.ISO_8859_1)
        check("'<f4'" in header) { "${file.name}: expected float32, header $header" }
        return FloatArray((bytes.size - start) / 4) { b.getFloat(start + it * 4) }
    }
}
