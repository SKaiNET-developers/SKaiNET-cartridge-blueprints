package sk.ainet.cartridge.generator.smollm2

import sk.ainet.cartridge.profiles.llm.LlmMessage
import sk.ainet.cartridge.profiles.llm.LlmRole

/**
 * The golden decode that defines this cartridge's behavioral identity: greedy (temperature 0)
 * is deterministic, so the fixed conversation below must produce exactly [GOLDEN_TOKENS] /
 * [GOLDEN_TEXT] on every compiled target — token-for-token, which is a stricter cross-backend
 * claim than the embedding cartridges' 2e-3 budget (an argmax has no tolerance; a flipped
 * near-tie IS a space change).
 *
 * Regenerate deliberately (jvmTest GoldenRegenerator, -PregenerateGoldens=true); changed
 * values mean a new checkpoint or a changed decode path, both of which are a new cartridge
 * version, not a test update.
 */
internal object GoldenCases {

    val MESSAGES: List<LlmMessage> = listOf(
        LlmMessage(LlmRole.USER, "What is the capital of France?"),
    )

    const val MAX_TOKENS: Int = 24

    /** Greedy transcript for [MESSAGES] (the 135M model's honest greedy answer, stop-token
     * terminated — small-model quality is exactly what hosts gate on, never hidden here).
     * Identical, token for token, to Hugging Face transformers' greedy decode of the same
     * checkpoint. Until blueprint 0.2.0 this pinned "The capital of France", the output of a
     * RoPE pairing bug in skainet-transformers' safetensors path (SKaiNET-transformers #483,
     * fixed in 0.67.0). */
    const val GOLDEN_TEXT: String = "The capital of France is Paris."

    /** Generated token ids for [MESSAGES]. */
    val GOLDEN_TOKENS: List<Int> = listOf(504, 3575, 282, 4649, 314, 7042, 30)
}
