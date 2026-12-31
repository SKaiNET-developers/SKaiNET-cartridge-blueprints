package sk.ainet.cartridge.generator.qwen3

import kotlin.test.Test
import kotlin.test.assertEquals

/** One token per UTF-8 byte: the worst case a byte-level vocabulary can produce. */
class TextStreamTest {

    private fun stream() = TextStream { ids -> ByteArray(ids.size) { ids[it].toByte() }.decodeToString() }

    private fun tokens(text: String) = text.encodeToByteArray().map { it.toInt() and 0xFF }

    @Test
    fun holdsASplitCharacterBackUntilItIsComplete() {
        val stream = stream()
        assertEquals(listOf("a", "", "", "", "\uD83E\uDD99", "b"), tokens("a\uD83E\uDD99b").map { stream.push(it) })
        assertEquals("", stream.flush())
    }

    @Test
    fun flushReturnsAnUnfinishedCharacterOnce() {
        val stream = stream()
        assertEquals("", stream.push(0xF0))
        assertEquals("\uFFFD", stream.flush())
        assertEquals("", stream.flush())
    }
}
