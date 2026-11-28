package sk.ainet.cartridge.classification.smartturn.example

import java.security.MessageDigest

/**
 * A FLAC decoder (RFC 9639), enough for what datasets publish: one stream, 8 to 24 bits, any block size, all
 * subframe types and all three stereo decorrelations.
 *
 * It does not check the frames' CRCs. It checks more: a FLAC stream carries the MD5 of its decoded samples, and
 * [decode] fails when the samples it produced do not hash to it.
 */
internal object Flac {
    /** [channels] arrays of [frames] samples as integers of [bitsPerSample] bits. */
    class Audio(val sampleRate: Int, val bitsPerSample: Int, val channels: Array<IntArray>, val verified: Boolean) {
        val frames: Int get() = channels[0].size

        /** Mono floats in [-1, 1): the channels averaged. */
        fun mono(): FloatArray {
            val scale = 1f / (1L shl (bitsPerSample - 1))
            return FloatArray(frames) { i -> var s = 0L; for (c in channels) s += c[i]; s * scale / channels.size }
        }
    }

    fun decode(bytes: ByteArray, name: String): Audio {
        val r = Bits(bytes, name)
        require(bytes.size >= 42 && r.read(32) == 0x664c6143L) { "$name is not a FLAC stream" }
        var rate = 0; var channelCount = 0; var bits = 0; var total = -1L
        var md5: ByteArray? = null
        var last = false
        while (!last) {
            last = r.read(1) == 1L
            val type = r.read(7).toInt()
            val length = r.read(24).toInt()
            val next = r.bytePosition + length
            if (type == 0) {
                r.read(16); r.read(16); r.read(24); r.read(24)   // block and frame size bounds
                rate = r.read(20).toInt()
                channelCount = r.read(3).toInt() + 1
                bits = r.read(5).toInt() + 1
                total = r.read(36)
                md5 = bytes.copyOfRange(r.bytePosition, r.bytePosition + 16)
            }
            r.seek(next)
        }
        require(md5 != null && rate > 0) { "$name: no STREAMINFO block" }
        require(bits <= 24) { "$name: $bits-bit samples are not supported" }

        val blocks = ArrayList<Array<IntArray>>()
        var decoded = 0L
        while (if (total > 0) decoded < total else r.bytePosition + 2 <= bytes.size) {
            val block = frame(r, bits, channelCount, name)
            blocks += block
            decoded += block[0].size
        }
        require(total <= 0 || decoded == total) { "$name: decoded $decoded samples, the stream declares $total" }
        val out = Array(channelCount) { IntArray(decoded.toInt()) }
        var at = 0
        for (block in blocks) {
            for (c in 0 until channelCount) block[c].copyInto(out[c], at)
            at += block[0].size
        }

        val declared = md5.any { it != 0.toByte() }
        if (declared) {
            val width = (bits + 7) / 8
            val digest = MessageDigest.getInstance("MD5")
            val chunk = ByteArray(4096 * channelCount * width)
            var filled = 0
            for (i in 0 until out[0].size) {
                for (c in 0 until channelCount) {
                    val v = out[c][i]
                    for (b in 0 until width) chunk[filled++] = (v shr (8 * b)).toByte()
                }
                if (filled == chunk.size) { digest.update(chunk, 0, filled); filled = 0 }
            }
            digest.update(chunk, 0, filled)
            require(digest.digest().contentEquals(md5)) { "$name: the decoded samples do not match the stream's MD5" }
        }
        return Audio(rate, bits, out, verified = declared)
    }

    private fun frame(r: Bits, streamBits: Int, channelCount: Int, name: String): Array<IntArray> {
        require(r.read(15) == 0x7ffcL) { "$name: lost frame sync at byte ${r.bytePosition}" }
        r.read(1)                                    // blocking strategy: only changes what the coded number counts
        val sizeCode = r.read(4).toInt()
        val rateCode = r.read(4).toInt()
        val assignment = r.read(4).toInt()
        val depthCode = r.read(3).toInt()
        r.read(1)
        var lead = r.read(8).toInt()                 // the frame or sample number, UTF-8 style
        while (lead and 0xc0 == 0xc0) { r.read(8); lead = lead shl 1 }
        val size = when (sizeCode) {
            1 -> 192
            in 2..5 -> 576 shl (sizeCode - 2)
            6 -> r.read(8).toInt() + 1
            7 -> r.read(16).toInt() + 1
            in 8..15 -> 256 shl (sizeCode - 8)
            else -> error("$name: reserved block size")
        }
        when (rateCode) { 12 -> r.read(8); 13, 14 -> r.read(16) }
        r.read(8)                                    // CRC-8
        val depth = when (depthCode) { 0 -> streamBits; 1 -> 8; 2 -> 12; 4 -> 16; 5 -> 20; 6 -> 24; else -> error("$name: unsupported sample size code $depthCode") }
        require(assignment <= 10) { "$name: reserved channel assignment" }
        val count = if (assignment < 8) assignment + 1 else 2
        require(count == channelCount) { "$name: a frame with $count channels in a $channelCount-channel stream" }

        val out = Array(count) { c ->
            val side = (assignment == 8 && c == 1) || (assignment == 9 && c == 0) || (assignment == 10 && c == 1)
            subframe(r, size, depth + if (side) 1 else 0, name)
        }
        when (assignment) {
            8 -> for (i in 0 until size) out[1][i] = out[0][i] - out[1][i]
            9 -> for (i in 0 until size) out[0][i] = out[0][i] + out[1][i]
            10 -> for (i in 0 until size) {
                val s = out[1][i]
                val m = (out[0][i] shl 1) or (s and 1L)
                out[0][i] = (m + s) shr 1
                out[1][i] = (m - s) shr 1
            }
        }
        r.align()
        r.read(16)                                   // CRC-16
        return Array(count) { c -> IntArray(size) { out[c][it].toInt() } }
    }

    private val fixed = arrayOf(longArrayOf(), longArrayOf(1), longArrayOf(2, -1), longArrayOf(3, -3, 1), longArrayOf(4, -6, 4, -1))

    private fun subframe(r: Bits, size: Int, depth: Int, name: String): LongArray {
        require(r.read(1) == 0L) { "$name: subframe padding bit set" }
        val type = r.read(6).toInt()
        var wasted = 0
        if (r.read(1) == 1L) { wasted = 1; while (r.read(1) == 0L) wasted++ }
        val bits = depth - wasted
        val out = LongArray(size)
        when {
            type == 0 -> out.fill(r.signed(bits))
            type == 1 -> for (i in 0 until size) out[i] = r.signed(bits)
            type in 8..12 -> {
                val order = type - 8
                for (i in 0 until order) out[i] = r.signed(bits)
                residual(r, out, order, name)
                predict(out, fixed[order], 0)
            }
            type >= 32 -> {
                val order = type - 31
                for (i in 0 until order) out[i] = r.signed(bits)
                val precision = r.read(4).toInt() + 1
                val shift = r.signed(5).toInt()
                require(precision < 16 && shift >= 0) { "$name: invalid linear predictor" }
                val coefficients = LongArray(order) { r.signed(precision) }
                residual(r, out, order, name)
                predict(out, coefficients, shift)
            }
            else -> error("$name: reserved subframe type $type")
        }
        if (wasted > 0) for (i in 0 until size) out[i] = out[i] shl wasted
        return out
    }

    /** `out[order..]` holds the residual on entry and the samples on return. */
    private fun predict(out: LongArray, coefficients: LongArray, shift: Int) {
        val order = coefficients.size
        for (i in order until out.size) {
            var sum = 0L
            for (j in 0 until order) sum += coefficients[j] * out[i - 1 - j]
            out[i] += sum shr shift
        }
    }

    private fun residual(r: Bits, out: LongArray, order: Int, name: String) {
        val method = r.read(2).toInt()
        require(method < 2) { "$name: reserved residual coding" }
        val parameterBits = if (method == 0) 4 else 5
        val escape = (1 shl parameterBits) - 1
        val partitionOrder = r.read(4).toInt()
        val partitions = 1 shl partitionOrder
        val each = out.size shr partitionOrder
        var at = order
        for (p in 0 until partitions) {
            val count = if (p == 0) each - order else each
            require(count >= 0) { "$name: a residual partition shorter than the predictor" }
            val k = r.read(parameterBits).toInt()
            if (k == escape) {
                val raw = r.read(5).toInt()
                for (i in 0 until count) out[at++] = if (raw == 0) 0 else r.signed(raw)
            } else {
                for (i in 0 until count) {
                    var q = 0L
                    while (r.read(1) == 0L) q++
                    val v = (q shl k) or (if (k == 0) 0 else r.read(k))
                    out[at++] = (v ushr 1) xor -(v and 1)
                }
            }
        }
    }

    /** Big-endian bit reader. */
    private class Bits(private val bytes: ByteArray, private val name: String) {
        private var position = 0L   // in bits

        val bytePosition: Int get() = ((position + 7) / 8).toInt()

        fun seek(byte: Int) { position = byte * 8L }

        fun align() { position = (position + 7) / 8 * 8 }

        fun read(count: Int): Long {
            var value = 0L
            var left = count
            while (left > 0) {
                val index = (position ushr 3).toInt()
                if (index >= bytes.size) error("$name: the stream ends inside a frame")
                val offset = (position and 7).toInt()
                val take = minOf(8 - offset, left)
                val part = (bytes[index].toInt() and 0xff) ushr (8 - offset - take) and ((1 shl take) - 1)
                value = (value shl take) or part.toLong()
                position += take
                left -= take
            }
            return value
        }

        fun signed(count: Int): Long {
            val v = read(count)
            return (v shl (64 - count)) shr (64 - count)
        }
    }
}
