package sk.ainet.cartridge.generator.qwen3

import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import sk.ainet.cartridge.profiles.llm.LlmEvent
import sk.ainet.cartridge.profiles.llm.LlmFinishReason
import sk.ainet.cartridge.profiles.llm.LlmMessage
import sk.ainet.cartridge.profiles.llm.LlmRole
import sk.ainet.cartridge.profiles.llm.LlmSessionConfig
import sk.ainet.io.ByteArrayRandomAccessSource

/**
 * End-to-end over the real pinned GGUF (never in git): skips loudly when the checkpoint is not
 * on disk (`~/.cache/skainet/models/unsloth_Qwen3-0.6B-GGUF` or QWEN3_MODEL_DIR). Greedy decode
 * (temperature 0) is deterministic, so the output is pinned exactly.
 */
class Qwen3GenerationSmokeTest {

    private val modelFile: File?
        get() = Qwen3GeneratorCartridge.defaultModelDir()
            ?.let { File(it, Qwen3GeneratorCartridge.MODEL_FILE) }
            ?.takeIf { it.length() == Qwen3GeneratorCartridge.MODEL_BYTES }

    private fun skipped(): Boolean {
        if (modelFile != null) return false
        println(
            "SKIPPED: pinned checkpoint not found — put ${Qwen3GeneratorCartridge.MODEL_FILE} in " +
                "${Qwen3GeneratorCartridge.defaultModelDir()} or set QWEN3_MODEL_DIR",
        )
        return true
    }

    private val greedy = LlmSessionConfig(temperature = 0f, maxOutputTokens = 48)
    private val question =
        listOf(LlmMessage(LlmRole.USER, "What is the capital of France? Answer in one short sentence."))

    // runBlocking, not runTest: runTest's timeout counts wall-clock time.
    @Test
    fun greedyChatIsDeterministicAndStops() = runBlocking {
        if (skipped()) return@runBlocking
        val engine = Qwen3GeneratorCartridge.open()
        try {
            val first = decode(engine, question)
            val second = decode(engine, question)

            assertEquals(LlmFinishReason.STOP, first.finishReason, "greedy decode must hit a stop token")
            assertEquals(first.tokens, second.tokens, "greedy decode must be deterministic")
            // Golden: the pinned checkpoint's greedy answer, captured on JVM. An argmax has no
            // tolerance budget, so any drift is a behavioral change.
            assertEquals(GOLDEN_ANSWER, first.text, "greedy golden drifted")
        } finally {
            engine.close()
        }
    }

    /** The path a browser host takes: the whole file handed over as an in-memory source. */
    @Test
    fun anInMemorySourceGivesTheSameAnswerAsTheMappedFile() = runBlocking {
        if (skipped()) return@runBlocking
        val bytes = modelFile!!.readBytes()
        val engine = Qwen3GeneratorCartridge.open { ByteArrayRandomAccessSource(bytes) }
        try {
            assertEquals(GOLDEN_ANSWER, decode(engine, question).text)
        } finally {
            engine.close()
        }
    }

    @Test
    fun completionContinuesRawTextWithoutATemplate() = runBlocking {
        if (skipped()) return@runBlocking
        val engine = Qwen3GeneratorCartridge.open()
        try {
            val events = engine
                .complete("The capital of France is", LlmSessionConfig(temperature = 0f, maxOutputTokens = 4))
                .toList()
            val final = assertIs<LlmEvent.Final>(events.last())
            assertTrue(
                final.text.trimStart().startsWith("Paris"),
                "expected a continuation starting with Paris, got '${final.text}'",
            )
        } finally {
            engine.close()
        }
    }

    @Test
    fun tokenizeRoundTripsAndInspectorCapturesEveryBlock() = runBlocking {
        if (skipped()) return@runBlocking
        val engine = Qwen3GeneratorCartridge.open()
        try {
            val prompt = "The capital of France is"
            val tokens = engine.tokenize(prompt)
            assertEquals(prompt, tokens.joinToString("") { it.text })
            assertEquals(tokens.first().text, engine.token(tokens.first().id).text)
            println("architecture: ${engine.architecture.layers} layers, hidden ${engine.architecture.hiddenSize}")

            val inspector = engine.inspector()
            inspector.reset()
            var step: Qwen3Step? = null
            for (token in tokens) step = inspector.step(token.id)
            val last = step!!

            assertEquals(" Paris", last.next.text)
            assertEquals(last.next.id, last.topTokens.first().token.id, "greedy pick is the most probable token")
            assertTrue(last.topTokens.zipWithNext().all { (a, b) -> a.probability >= b.probability })
            assertEquals(engine.architecture.layers, last.residuals.size, "one residual capture per block")
            assertEquals((0 until engine.architecture.layers).toList(), last.residuals.map { it.block })
            assertTrue(last.residuals.all { it.values.size <= Qwen3Inspector.RESIDUAL_BUCKETS })
            // The inspector shares the decoder with generation: a session after it still works.
            assertEquals(GOLDEN_ANSWER, decode(engine, question).text)
        } finally {
            engine.close()
        }
    }

    /** Characters the real vocabulary splits across tokens come out whole. */
    @Test
    fun splitCharactersSurviveStreaming() = runBlocking {
        if (skipped()) return@runBlocking
        val engine = Qwen3GeneratorCartridge.open()
        try {
            val text = "Z\u00FCrich \uD83E\uDDD1\u200D\uD83D\uDE80 \uD80C\uDC00 ok"
            val tokens = engine.tokenize(text)
            assertTrue(tokens.any { '\uFFFD' in it.text }, "the sample must contain a split character")
            val stream = TextStream(engine.tokenizer::decode)
            assertEquals(text, tokens.joinToString("") { stream.push(it.id) } + stream.flush())
        } finally {
            engine.close()
        }
    }

    private suspend fun decode(engine: Qwen3Engine, messages: List<LlmMessage>): LlmEvent.Final {
        val session = engine.session(greedy)
        session.prompt(messages)
        val events = session.events.toList()
        session.close()
        assertIs<LlmEvent.Ready>(events.first())
        val terminal = events.last()
        assertIs<LlmEvent.Final>(terminal, "terminal event must be Final, got $terminal")
        // The deltas must concatenate to the final text — the llm/v1 ordering contract.
        assertEquals(terminal.text, events.filterIsInstance<LlmEvent.Delta>().joinToString("") { it.text })
        println("greedy output: ${terminal.text}")
        return terminal
    }

    private companion object {
        const val GOLDEN_ANSWER = "The capital of France is Paris."
    }
}
