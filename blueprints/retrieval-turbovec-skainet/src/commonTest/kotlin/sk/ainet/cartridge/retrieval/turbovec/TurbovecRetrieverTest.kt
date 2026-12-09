package sk.ainet.cartridge.retrieval.turbovec

import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class TurbovecRetrieverTest {
    private val dim = 64

    /** Deterministic rows without a random generator, so every target sees the same values. */
    private fun rows(count: Int, salt: Int): FloatArray =
        FloatArray(count * dim) { i -> sin((i * 0.37 + salt * 11.1) * ((i % 13) + 1)).toFloat() }

    @Test
    fun aStoredVectorIsItsOwnBestHit() {
        val corpus = rows(200, 1)
        val retriever = TurbovecRetriever.open(TurbovecRetriever.buildIndex(corpus, dim, 4), topK = 5)
        assertEquals(dim, retriever.dimensions)
        assertEquals(200, retriever.size)

        val hits = retriever.search(corpus.copyOfRange(17 * dim, 19 * dim))
        assertEquals(2, hits.queryCount)
        assertEquals(17L, hits.ids[0])
        assertEquals(18L, hits.ids[5])
        for (j in 1 until 5) assertTrue(hits.scores[j] <= hits.scores[j - 1], "scores are sorted, best first")
    }

    @Test
    fun fewerVectorsThanTopKArePadded() {
        val retriever = TurbovecRetriever.open(TurbovecRetriever.buildIndex(rows(3, 2), dim, 4), topK = 5)
        val hits = retriever.search(rows(1, 3))
        assertEquals(5, hits.ids.size)
        assertEquals(TurbovecRetriever.NO_ID, hits.ids[3])
        assertEquals(Float.NEGATIVE_INFINITY, hits.scores[4])
    }

    @Test
    fun recordsAreTwelveLittleEndianBytes() {
        val hits = RetrievalHits(1, 2, longArrayOf(0x0102030405060708, TurbovecRetriever.NO_ID), floatArrayOf(1f, Float.NEGATIVE_INFINITY))
        val expected = byteArrayOf(
            8, 7, 6, 5, 4, 3, 2, 1, 0, 0, 0x80.toByte(), 0x3F,
            -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0x80.toByte(), 0xFF.toByte(),
        )
        assertContentEquals(expected, hits.toRecords())
    }

    @Test
    fun floatsAreReadLittleEndian() {
        assertContentEquals(floatArrayOf(1f, -2f), floatsFromLittleEndian(byteArrayOf(0, 0, 0x80.toByte(), 0x3F, 0, 0, 0, 0xC0.toByte())))
    }
}
