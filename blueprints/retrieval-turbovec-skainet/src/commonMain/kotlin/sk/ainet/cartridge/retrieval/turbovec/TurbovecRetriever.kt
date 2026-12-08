package sk.ainet.cartridge.retrieval.turbovec

import sk.ainet.index.turbovec.IdMapIndex

/**
 * The cartridge's Kotlin API: a frozen, search-only TurboQuant vector index.
 *
 * It serves the same index file as the Rust runtime of `retrieval-turbovec-rust`: an `IdMapIndex` in the turbovec
 * file format, version 8. Every search returns exactly [topK] entries per query, because the cartridge ABI has no
 * per-call options.
 *
 * @property topK entries returned per query
 */
public class TurbovecRetriever private constructor(private val index: IdMapIndex, public val topK: Int) {

    /** Number of coordinates of a vector. */
    public val dimensions: Int get() = index.dim

    /** Number of stored vectors. */
    public val size: Int get() = index.size

    /**
     * Finds the [topK] best stored vectors for each row of [queries] (row-major, a whole number of rows).
     *
     * @throws IllegalArgumentException for a buffer of the wrong size or with invalid values
     */
    public fun search(queries: FloatArray): RetrievalHits {
        val found = index.search(queries, topK)
        val count = found.queryCount
        if (found.k == topK) return RetrievalHits(count, topK, found.ids, found.scores)
        // Fewer stored vectors than topK: the shape stays fixed, the tail is padding.
        val ids = LongArray(count * topK) { NO_ID }
        val scores = FloatArray(count * topK) { Float.NEGATIVE_INFINITY }
        for (q in 0 until count) {
            found.ids.copyInto(ids, q * topK, q * found.k, (q + 1) * found.k)
            found.scores.copyInto(scores, q * topK, q * found.k, (q + 1) * found.k)
        }
        return RetrievalHits(count, topK, ids, scores)
    }

    public companion object {
        /** The id of a padding entry: all 64 bits set, `u64::MAX` for an unsigned reader. */
        public const val NO_ID: Long = -1L

        /** Bytes of one record of [RetrievalHits.toRecords]. */
        public const val RECORD_BYTES: Int = 12

        /**
         * Opens an index image: the content of the pack's index file.
         *
         * @throws sk.ainet.index.turbovec.IndexFormatException if [image] is not a valid index file
         * @throws IllegalArgumentException if [topK] is not positive
         */
        public fun open(image: ByteArray, topK: Int): TurbovecRetriever {
            require(topK > 0) { "topK must be positive, got $topK" }
            return TurbovecRetriever(IdMapIndex.fromBytes(image), topK)
        }

        /**
         * The blueprint's `quantize` step: builds the index file for [vectors] (row-major, [dimensions] values
         * per row). Row `i` gets the id `i`. The result has the same bytes as the file the Rust tool
         * `build_index` writes for the same input.
         */
        public fun buildIndex(vectors: FloatArray, dimensions: Int, bitWidth: Int): ByteArray {
            require(dimensions > 0 && vectors.isNotEmpty() && vectors.size % dimensions == 0) {
                "vectors is not a whole number of $dimensions-d rows"
            }
            val index = IdMapIndex(dimensions, bitWidth)
            index.add(vectors, LongArray(vectors.size / dimensions) { it.toLong() })
            return index.toBytes()
        }
    }
}

/**
 * The result of [TurbovecRetriever.search]: [topK] entries for each of [queryCount] queries, best first.
 *
 * @property ids row-major `[queryCount, topK]`; [TurbovecRetriever.NO_ID] marks padding
 * @property scores row-major `[queryCount, topK]`; negative infinity marks padding
 */
public class RetrievalHits internal constructor(
    public val queryCount: Int,
    public val topK: Int,
    public val ids: LongArray,
    public val scores: FloatArray,
) {
    /**
     * The cartridge's output encoding: `queryCount x topK` records of 12 bytes, little-endian, an unsigned
     * 64-bit id followed by a 32-bit float score.
     */
    public fun toRecords(): ByteArray {
        val out = ByteArray(ids.size * TurbovecRetriever.RECORD_BYTES)
        var at = 0
        for (i in ids.indices) {
            val id = ids[i]
            for (b in 0 until 8) out[at++] = (id ushr (8 * b)).toByte()
            val score = scores[i].toRawBits()
            for (b in 0 until 4) out[at++] = (score ushr (8 * b)).toByte()
        }
        return out
    }
}

/** Decodes little-endian 32-bit floats; the cartridge's input encoding. [bytes] must hold whole floats. */
public fun floatsFromLittleEndian(bytes: ByteArray): FloatArray {
    require(bytes.size % 4 == 0) { "${bytes.size} bytes is not a whole number of 32-bit floats" }
    return FloatArray(bytes.size / 4) { i ->
        val at = i * 4
        Float.fromBits(
            (bytes[at].toInt() and 0xFF) or
                ((bytes[at + 1].toInt() and 0xFF) shl 8) or
                ((bytes[at + 2].toInt() and 0xFF) shl 16) or
                ((bytes[at + 3].toInt() and 0xFF) shl 24),
        )
    }
}
