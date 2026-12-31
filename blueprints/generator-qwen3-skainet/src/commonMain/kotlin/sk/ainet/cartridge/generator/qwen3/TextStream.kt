package sk.ainet.cartridge.generator.qwen3

/**
 * Turns a stream of token ids into text without splitting characters. A byte-level BPE token can
 * end in the middle of a UTF-8 sequence, and decoded on its own it yields replacement characters.
 * Tokens are held back until, decoded together, they end on a character boundary.
 */
internal class TextStream(private val decode: (IntArray) -> String) {
    private val pending = mutableListOf<Int>()

    /** Add one token; returns the text that is now complete, or an empty string. */
    fun push(token: Int): String {
        pending += token
        val text = decode(pending.toIntArray())
        if (text.endsWith(REPLACEMENT)) return ""
        pending.clear()
        return text
    }

    /** The text of whatever is still held back; generation can end inside a character. */
    fun flush(): String {
        if (pending.isEmpty()) return ""
        val text = decode(pending.toIntArray())
        pending.clear()
        return text
    }

    private companion object {
        const val REPLACEMENT = '\uFFFD'
    }
}
