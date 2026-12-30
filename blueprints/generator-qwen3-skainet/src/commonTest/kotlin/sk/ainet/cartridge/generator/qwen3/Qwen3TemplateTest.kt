package sk.ainet.cartridge.generator.qwen3

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import sk.ainet.cartridge.profiles.llm.LlmMessage
import sk.ainet.cartridge.profiles.llm.LlmRole

/** The template is plain string code, so it is pinned on every target without the checkpoint. */
class Qwen3TemplateTest {

    @Test
    fun rendersSystemAndUserThenAnAssistantPromptWithThinkingClosed() {
        val rendered = renderQwen3(
            listOf(
                LlmMessage(LlmRole.SYSTEM, "Be brief."),
                LlmMessage(LlmRole.USER, "Hi"),
            ),
        )
        assertEquals(
            "<|im_start|>system\nBe brief.<|im_end|>\n" +
                "<|im_start|>user\nHi<|im_end|>\n" +
                "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            rendered,
        )
    }

    @Test
    fun addsNoDefaultSystemPrompt() {
        val rendered = renderQwen3(listOf(LlmMessage(LlmRole.USER, "Hi")))
        assertEquals("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", rendered)
    }

    @Test
    fun replaysHistoryAndWrapsAToolResultInAUserTurn() {
        val rendered = renderQwen3(
            listOf(
                LlmMessage(LlmRole.USER, "What time is it?"),
                LlmMessage(LlmRole.ASSISTANT, "Let me check."),
                LlmMessage(LlmRole.TOOL, "{\"iso\":\"2026-01-01T00:00:00Z\"}"),
            ),
        )
        assertEquals(
            "<|im_start|>user\nWhat time is it?<|im_end|>\n" +
                "<|im_start|>assistant\nLet me check.<|im_end|>\n" +
                "<|im_start|>user\n<tool_response>\n{\"iso\":\"2026-01-01T00:00:00Z\"}\n</tool_response><|im_end|>\n" +
                "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            rendered,
        )
    }

    @Test
    fun downsampleAveragesEqualSlices() {
        assertContentEquals(floatArrayOf(1.5f, 3.5f), downsample(floatArrayOf(1f, 2f, 3f, 4f), buckets = 2))
        assertContentEquals(floatArrayOf(1f, 2f), downsample(floatArrayOf(1f, 2f), buckets = 4))
    }

    @Test
    fun softmaxSumsToOneAndKeepsTheOrder() {
        val probabilities = softmax(floatArrayOf(1f, 3f, 2f), temperature = 1f)
        assertEquals(1f, probabilities.sum(), absoluteTolerance = 1e-5f)
        assertEquals(1, argmax(probabilities))
    }
}
