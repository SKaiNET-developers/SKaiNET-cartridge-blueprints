package sk.ainet.cartridge.generator.qwen3

import kotlin.math.min
import kotlin.random.Random
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.flow.flowOn
import sk.ainet.apps.llm.PrefillStrategy
import sk.ainet.apps.llm.generateUntilStop
import sk.ainet.cartridge.profiles.llm.LlmError
import sk.ainet.cartridge.profiles.llm.LlmErrorCode
import sk.ainet.cartridge.profiles.llm.LlmEvent
import sk.ainet.cartridge.profiles.llm.LlmFinishReason
import sk.ainet.cartridge.profiles.llm.LlmMessage
import sk.ainet.cartridge.profiles.llm.LlmSession
import sk.ainet.cartridge.profiles.llm.LlmSessionConfig
import sk.ainet.cartridge.profiles.llm.LlmToolDef

/** Thrown from the token callback to stop decode on [LlmSession.cancel]; never escapes. */
private class CancelSignal : RuntimeException()

/**
 * One generation turn, with the same llm/v1 event mapping and one-shot shape as the sibling
 * generator blueprints: [events] is cold, collecting it runs the decode on
 * [Dispatchers.Default], and the flow completes after the terminal event. One prompt and one
 * collection per session — multi-turn chat replays history into a fresh session.
 *
 * [rawPrompt] is set for [Qwen3Engine.complete]: the text is decoded as is, with no template.
 */
internal class Qwen3Session(
    private val engine: Qwen3Engine,
    private val config: LlmSessionConfig,
    rawPrompt: String?,
) : LlmSession {

    private var rendered: String? = rawPrompt
    private var collected = false
    private var cancelRequested = false

    override suspend fun prompt(messages: List<LlmMessage>, tools: List<LlmToolDef>) {
        require(tools.isEmpty()) {
            "This blueprint declares supports_tool_calling=false; Qwen3's tool grammar is a " +
                "separate capability the cartridge does not expose yet"
        }
        require(messages.isNotEmpty()) { "at least one message" }
        check(rendered == null) { "one prompt per session; open a new session for the next turn" }
        rendered = renderQwen3(messages)
    }

    override fun cancel() {
        cancelRequested = true
    }

    override fun close() {}

    override val events: Flow<LlmEvent> = channelFlow {
        val text = checkNotNull(rendered) { "call prompt() before collecting events" }
        check(!collected) { "events already collected; one generation per session" }
        collected = true

        val promptTokens = engine.tokenizer.encode(text)
        val contextBudget = Qwen3GeneratorCartridge.CONTEXT_WINDOW_TOKENS - promptTokens.size
        if (contextBudget <= 0) {
            send(
                LlmEvent.Failed(
                    LlmError(
                        LlmErrorCode.PROMPT_TOO_LONG,
                        "prompt is ${promptTokens.size} tokens, context window is " +
                            "${Qwen3GeneratorCartridge.CONTEXT_WINDOW_TOKENS}",
                        recoverable = true,
                    ),
                ),
            )
            return@channelFlow
        }
        send(LlmEvent.Ready)

        val maxTokens = min(
            config.maxOutputTokens ?: Qwen3GeneratorCartridge.DEFAULT_MAX_OUTPUT_TOKENS,
            contextBudget,
        )
        val generated = StringBuilder()
        val generatedTokens = mutableListOf<Int>()
        val textStream = TextStream(engine.tokenizer::decode)
        fun emitText(piece: String) {
            if (piece.isEmpty()) return
            generated.append(piece)
            trySend(LlmEvent.Delta(piece))
        }
        try {
            // Each turn starts from a clean KV cache and position 0 — generateUntilStop does
            // not reset, and a previous session's state would silently corrupt this decode.
            engine.runtime.reset()
            val result = engine.runtime.generateUntilStop(
                prompt = promptTokens,
                maxTokens = maxTokens,
                eosTokenIds = Qwen3GeneratorCartridge.STOP_TOKEN_IDS,
                temperature = config.temperature ?: Qwen3GeneratorCartridge.DEFAULT_TEMPERATURE,
                topK = config.topK ?: Qwen3GeneratorCartridge.DEFAULT_TOP_K,
                topP = config.topP ?: Qwen3GeneratorCartridge.DEFAULT_TOP_P,
                random = config.seed?.let { Random(it) } ?: Random.Default,
                // Batched prefill: faster prompt ingestion; upstream pins its equivalence with
                // the autoregressive path.
                prefillStrategy = PrefillStrategy.Batched(),
                onToken = { id ->
                    if (cancelRequested) throw CancelSignal()
                    if (id !in Qwen3GeneratorCartridge.STOP_TOKEN_IDS) {
                        generatedTokens += id
                        emitText(textStream.push(id))
                    }
                },
            )
            emitText(textStream.flush())
            send(
                LlmEvent.Final(
                    text = generated.toString(),
                    finishReason = if (result.stoppedByEos) LlmFinishReason.STOP else LlmFinishReason.LENGTH,
                    tokens = generatedTokens,
                ),
            )
        } catch (signal: CancelSignal) {
            emitText(textStream.flush())
            send(
                LlmEvent.Final(
                    text = generated.toString(),
                    finishReason = LlmFinishReason.CANCELLED,
                    tokens = generatedTokens,
                ),
            )
        } catch (failure: Exception) {
            send(
                LlmEvent.Failed(
                    LlmError(
                        LlmErrorCode.GENERATION_FAILED,
                        failure.message ?: "generation failed",
                        recoverable = false,
                    ),
                ),
            )
        }
    }
        .buffer(Channel.UNLIMITED)
        .flowOn(Dispatchers.Default)
}
