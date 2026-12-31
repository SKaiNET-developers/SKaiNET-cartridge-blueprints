# generator-qwen3-skainet

Text generation with Alibaba's [Qwen3-0.6B](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF)
(Unsloth's Q4_K_M GGUF, ~397 MB, Apache-2.0) on SKaiNET-transformers' commonMain decoder path
in **eager mode**: GGUF tokenizer → 28-layer Qwen3 decoder (1024 hidden, 16 heads / 8 KV heads
GQA, tied embeddings) → stop-token-aware decode. A `task: "generation"` blueprint implementing
**llm/v1**.

It is the generator blueprint for apps that ship everywhere, the browser included:

| Target | Native kernels for the packed weights |
|---|---|
| `jvm` | FFM (`skainet-backend-native-cpu`) |
| `android` | ARM NEON through JNI (`skainet-backend-jni-cpu`) |
| `iosArm64`, `iosSimulatorArm64`, `macosArm64` | ARM NEON through cinterop (`skainet-backend-native-cpu`) |
| `wasmJs` | SIMD128 sidecar (`skainet-backend-wasm-simd`) |
| `js` | none — scalar reference kernels |

Every tensor in the pinned file is F32, Q4_K or Q6_K, so the weights stay packed: nothing is
dequantized to FP32 at load. The cartridge installs the target's kernels itself when it opens.

## Opening the cartridge

From a file, which is memory-mapped:

```kotlin
val engine: Qwen3Engine = Qwen3GeneratorCartridge.open()            // the shared model cache
val engine: Qwen3Engine = Qwen3GeneratorCartridge.open(modelDir)    // or a directory you name
```

From any `RandomAccessSource`, for hosts without a file system. A browser fetches the GGUF and
hands the bytes over; the packed weights then live on the heap:

```kotlin
val engine = Qwen3GeneratorCartridge.open { ByteArrayRandomAccessSource(bytes) }
```

On Android, copy the GGUF out of the APK into app storage first and open that directory. An
asset read into a `ByteArray` lands on the ART heap, which is capped per app; a file is mapped
outside it.

## llm/v1

```kotlin
val session = engine.session(LlmSessionConfig(temperature = 0f, maxOutputTokens = 64))
session.prompt(listOf(LlmMessage(LlmRole.USER, "What is the capital of France?")))
session.events.collect { event ->                                   // Ready → Delta* → Final
    if (event is LlmEvent.Delta) print(event.text)
}
```

The checkpoint's ChatML template is rendered inside the cartridge; hosts pass messages as data.
Thinking mode is off: the generation prompt closes the `<think>` block, as the checkpoint's own
template does for `enable_thinking=false`, so the model answers directly. Qwen3 has no default
system prompt and the cartridge adds none. A `TOOL` message is rendered as a `<tool_response>`
inside a user turn; the blueprint declares `supports_tool_calling: false` and rejects tool
definitions.

Sampling defaults are the model card's for non-thinking mode: temperature 0.7, top-k 20,
top-p 0.8. Stop tokens are `<|im_end|>` (151645) and `<|endoftext|>` (151643).

A character can span several tokens. Its `Delta` arrives when the character is complete, so there
can be fewer deltas than tokens. `Qwen3Token.text` is a single token's text and shows `�` for a
partial character.

Sessions are one-shot (prompt once, collect once); multi-turn chat replays the history as
messages into a fresh session. The engine is not thread-safe: one generation at a time.

## Beyond llm/v1

`Qwen3Engine` adds what an app that explains the model needs and the profile leaves out:

```kotlin
engine.tokenize("The capital of France is")          // List<Qwen3Token>: id + text per token
engine.token(12095)                                  // the vocabulary entry for one id
engine.complete("The capital of France is")          // Flow<LlmEvent>, no chat template
engine.architecture                                  // layers, hidden size, vocab, context

val inspector = engine.inspector()
inspector.reset()
val step: Qwen3Step = inspector.step(tokenId)        // feed one token
step.next                                            // the token chosen next
step.topTokens                                       // most probable candidates with probabilities
step.residuals                                       // residual stream leaving each block, downsampled
```

The inspector drives the engine's own decoder, so it shares the KV cache with generation: call
`reset()` before a new sequence and do not interleave steps with a running session.

Attention weights are not available: the decoder computes attention inside a fused kernel and
exposes no tap for them.

## Weights

The pinned Hugging Face file (`unsloth/Qwen3-0.6B-GGUF` at revision `50968a44…`, size and
SHA-256 in [`blueprint.json`](blueprint.json)) is fetched into the shared SKaiNET model cache,
`~/.cache/skainet/models/unsloth_Qwen3-0.6B-GGUF`; set `QWEN3_MODEL_DIR` to use another
directory. The weights are Apache-2.0 and redistributable, so no license acceptance is recorded
in the profile.

## Verification

`Qwen3GenerationSmokeTest` (jvmTest) runs against the fetched GGUF and skips loudly without it:

- greedy chat is deterministic, finishes on a stop token and matches the pinned answer
- an in-memory source gives the same answer as the mapped file
- raw completion continues text without a template
- characters split across tokens are streamed whole
- tokenization round-trips, and the inspector captures one residual per block

`Qwen3TemplateTest` and `TextStreamTest` (commonTest) pin the rendered template, the inspector's
math and the streaming of split characters without the checkpoint; they run on the JVM and, under
Node.js, on `wasmJs` and `js`.

Run with the model on the JVM only (SKaiNET 0.70.0, SKaiNET-transformers 0.70.0). The Android, Apple and browser targets compile; nothing in this
blueprint has been run or timed on a device or in a browser.

## Building

```shell
./gradlew :blueprints:generator-qwen3-skainet:blueprintValidate -Pprofile=profiles/example.jvm.json
./gradlew :blueprints:generator-qwen3-skainet:blueprintFetch    -Pprofile=profiles/example.jvm.json
./gradlew :blueprints:generator-qwen3-skainet:jvmTest
```
