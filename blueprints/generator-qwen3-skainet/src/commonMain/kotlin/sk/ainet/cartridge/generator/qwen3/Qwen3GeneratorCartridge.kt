package sk.ainet.cartridge.generator.qwen3

import kotlinx.coroutines.flow.Flow
import sk.ainet.apps.llm.OptimizedLLMMode
import sk.ainet.apps.llm.OptimizedLLMRuntime
import sk.ainet.apps.llm.Tokenizer
import sk.ainet.apps.llm.tokenizer.TokenizerFactory
import sk.ainet.cartridge.profiles.llm.LlmEngine
import sk.ainet.cartridge.profiles.llm.LlmEngineInfo
import sk.ainet.cartridge.profiles.llm.LlmEvent
import sk.ainet.cartridge.profiles.llm.LlmMessage
import sk.ainet.cartridge.profiles.llm.LlmRole
import sk.ainet.cartridge.profiles.llm.LlmSession
import sk.ainet.cartridge.profiles.llm.LlmSessionConfig
import sk.ainet.io.RandomAccessSource
import sk.ainet.io.openRandomAccessSource
import sk.ainet.lang.nn.dsl.decoder.DecoderGgufWeightLoader
import sk.ainet.lang.types.FP32
import sk.ainet.models.qwen.QwenNetworkLoader

/**
 * The Qwen3 generator cartridge: Alibaba's `Qwen3-0.6B` (Unsloth's Q4_K_M GGUF) running
 * entirely on SKaiNET-transformers' commonMain decoder path, eager mode. Every tensor in the
 * pinned file is F32, Q4_K or Q6_K, so the weights stay packed and are served by the target's
 * native kernels: nothing is dequantized to FP32 at load.
 *
 * Opening needs the pinned GGUF (the blueprint's fetch step; ~397 MB, Apache-2.0). It can come
 * from a file ([open] with a directory) or from any [RandomAccessSource] ([open] with a source
 * provider), which is how a browser host, with no file system, hands over bytes it fetched.
 * A file is memory-mapped; an in-memory source keeps the packed weights on the heap.
 *
 * The checkpoint's ChatML template is rendered INSIDE the cartridge, per ADR-011's boundary:
 * hosts pass messages as data and never concatenate `<|im_start|>` strings. Thinking mode is
 * off: the cartridge closes the `<think>` block in the generation prompt, as the checkpoint's
 * own template does for `enable_thinking=false`, so the model answers directly.
 */
public object Qwen3GeneratorCartridge {

    /** Hugging Face checkpoint this cartridge is pinned to. */
    public const val MODEL_REPO: String = "unsloth/Qwen3-0.6B-GGUF"
    public const val MODEL_REVISION: String = "50968a4468ef4233ed78cd7c3de230dd1d61a56b"
    public const val MODEL_FILE: String = "Qwen3-0.6B-Q4_K_M.gguf"
    public const val MODEL_BYTES: Long = 396_705_472L

    public const val CONTEXT_WINDOW_TOKENS: Int = 40_960
    public const val VOCAB_SIZE: Int = 151_936

    /** The model card's recommended sampling for non-thinking mode (ADR-011 RECOMMENDED attributes). */
    public const val DEFAULT_TEMPERATURE: Float = 0.7f
    public const val DEFAULT_TOP_K: Int = 20
    public const val DEFAULT_TOP_P: Float = 0.8f
    public const val DEFAULT_MAX_OUTPUT_TOKENS: Int = 256

    /** `<|im_end|>` closes a turn; `<|endoftext|>` ends the document. Either stops decode. */
    internal val STOP_TOKEN_IDS: Set<Int> = setOf(151_645, 151_643)

    /**
     * The default checkpoint location: `QWEN3_MODEL_DIR` when set, else the shared SKaiNET
     * model cache (`~/.cache/skainet/models/unsloth_Qwen3-0.6B-GGUF`). Null on targets without
     * an environment or a home directory (Android, browser).
     */
    public fun defaultModelDir(): String? {
        val explicit = envVar("QWEN3_MODEL_DIR")
        if (!explicit.isNullOrBlank()) return explicit
        val home = homeDir() ?: return null
        return "$home/.cache/skainet/models/${MODEL_REPO.replace('/', '_')}"
    }

    /**
     * Open the pinned GGUF from a directory and build the engine. The file is memory-mapped.
     *
     * @param modelDir directory holding [MODEL_FILE]; defaults to [defaultModelDir]
     */
    public suspend fun open(modelDir: String? = null): Qwen3Engine {
        val dir = modelDir ?: defaultModelDir()
            ?: error("No model directory: set QWEN3_MODEL_DIR or pass modelDir explicitly")
        val path = "$dir/$MODEL_FILE"
        fileSize(path) ?: error("$MODEL_FILE not found in $dir — run the blueprint's fetch step first")
        return open { openRandomAccessSource(path) ?: error("cannot open $path") }
    }

    /**
     * Open the pinned GGUF from any random-access source and build the engine. [source] is
     * called once per pass over the file (header, tokenizer, weights) and each result is closed
     * after use, so it must return a fresh source every time.
     */
    public suspend fun open(source: () -> RandomAccessSource): Qwen3Engine {
        installKernelPacks()
        val size = source().use { it.size }
        check(size == MODEL_BYTES) {
            "The GGUF is $size bytes, the pinned checkpoint is $MODEL_BYTES — wrong or truncated file"
        }

        // Built after installKernelPacks(), and owned by the cartridge: the inspector's capture
        // hooks have to be part of the context the network runs on.
        val instrumentation = Instrumentation()

        val weights = DecoderGgufWeightLoader(
            randomAccessProvider = source,
            // The pinned checkpoint is a qwen3 GGUF; anything else is the wrong file.
            acceptedArchitectures = setOf("qwen3"),
        ).loadToMapStreaming<FP32, Float>(instrumentation.ctx)
        val metadata = weights.metadata
        check(metadata.vocabSize == VOCAB_SIZE && metadata.contextLength == CONTEXT_WINDOW_TOKENS) {
            "Loaded GGUF (vocab ${metadata.vocabSize}, context ${metadata.contextLength}) is " +
                "not the pinned $MODEL_REPO checkpoint"
        }

        val runtime = OptimizedLLMRuntime(
            model = QwenNetworkLoader.fromWeights(weights),
            ctx = instrumentation.ctx,
            mode = OptimizedLLMMode.DIRECT,
            dtype = FP32::class,
            // Qwen has no BOS token and the cartridge never asks the runtime to add one; the
            // loader's placeholder is passed through only because the constructor wants an id.
            bos = metadata.bosTokenId,
        )
        val tokenizer = source().use { TokenizerFactory.fromGgufSource(it) }
        return Qwen3Engine(runtime, tokenizer, instrumentation)
    }
}

/**
 * Render the checkpoint's own ChatML turn structure (the no-tools path of the Qwen3 template
 * with `enable_thinking=false`): `<|im_start|>{role}\n{content}<|im_end|>\n` per message, a
 * tool result wrapped in `<tool_response>` inside a user turn, then the assistant generation
 * prompt with the think block already closed. Qwen3 has no default system prompt.
 */
internal fun renderQwen3(messages: List<LlmMessage>): String = buildString {
    for (message in messages) {
        when (message.role) {
            LlmRole.SYSTEM -> append("<|im_start|>system\n").append(message.content)
            LlmRole.USER -> append("<|im_start|>user\n").append(message.content)
            LlmRole.ASSISTANT -> append("<|im_start|>assistant\n").append(message.content)
            LlmRole.TOOL ->
                append("<|im_start|>user\n<tool_response>\n").append(message.content).append("\n</tool_response>")
        }
        append("<|im_end|>\n")
    }
    append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
}

/** One token of the checkpoint's vocabulary: its id and the text it decodes to. */
public class Qwen3Token(public val id: Int, public val text: String) {
    override fun toString(): String = "Qwen3Token($id, \"$text\")"
}

/**
 * The llm/v1 engine over the loaded decoder, plus the model-specific surface a teaching or
 * debugging host needs and llm/v1 deliberately leaves out: [tokenize], untemplated
 * [complete], and the step-by-step [inspector].
 *
 * **Threading:** not thread-safe — one generation or inspection at a time (the decoder's KV
 * cache is engine state); open one engine per worker or serialize the calls.
 */
public class Qwen3Engine internal constructor(
    internal val runtime: OptimizedLLMRuntime<FP32>,
    internal val tokenizer: Tokenizer,
    internal val instrumentation: Instrumentation,
) : LlmEngine {

    override val info: LlmEngineInfo = LlmEngineInfo(
        cartridgeId = "generator-qwen3-skainet",
        name = "Qwen3-0.6B",
        version = "0.1.0",
        contextWindowTokens = Qwen3GeneratorCartridge.CONTEXT_WINDOW_TOKENS,
        maxOutputTokens = null,
        supportsToolCalling = false,
        supportsJsonMode = false,
        defaultTemperature = Qwen3GeneratorCartridge.DEFAULT_TEMPERATURE,
        defaultTopK = Qwen3GeneratorCartridge.DEFAULT_TOP_K,
        defaultTopP = Qwen3GeneratorCartridge.DEFAULT_TOP_P,
    )

    /** The loaded network's shape, read from the runtime rather than assumed. */
    public val architecture: Qwen3Architecture = Qwen3Architecture(
        layers = runtime.nLayers,
        hiddenSize = runtime.dim,
        vocabSize = runtime.vocabSize,
        contextWindowTokens = runtime.seqLen,
    )

    override fun session(config: LlmSessionConfig): LlmSession =
        Qwen3Session(this, config, rawPrompt = null)

    /** The checkpoint's tokenization of [text], one entry per token. */
    public fun tokenize(text: String): List<Qwen3Token> =
        tokenizer.encode(text).map { token(it) }

    /** The vocabulary entry for [id]: the text that token id decodes to. */
    public fun token(id: Int): Qwen3Token {
        require(id in 0 until runtime.vocabSize) { "token id $id is outside the vocabulary" }
        return Qwen3Token(id, tokenizer.decodeToken(id))
    }

    /**
     * Continue [prompt] as plain text, with no chat template around it: what a base-model
     * completion looks like. Same event contract as an llm/v1 session; the flow is cold and
     * runs the decode when collected.
     */
    public fun complete(prompt: String, config: LlmSessionConfig = LlmSessionConfig()): Flow<LlmEvent> {
        require(prompt.isNotEmpty()) { "prompt must not be empty" }
        return Qwen3Session(this, config, rawPrompt = prompt).events
    }

    /** A step-by-step view into the forward pass. It shares the engine's decoder state. */
    public fun inspector(): Qwen3Inspector = Qwen3Inspector(this)

    override fun close() {
        (instrumentation.ctx as? AutoCloseable)?.close()
    }
}
