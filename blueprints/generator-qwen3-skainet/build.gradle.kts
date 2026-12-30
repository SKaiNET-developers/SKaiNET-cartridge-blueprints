// Blueprint: Qwen3-0.6B text generation on SKaiNET-transformers' commonMain decoder path, eager
// mode — the third task:"generation" / llm/v1 blueprint, and the first that covers every Kotlin
// target a sample app ships on: jvm, android, iosArm64, iosSimulatorArm64, macosArm64, wasmJs, js.
//
// Same two-things-in-one-module shape as the siblings: (1) the cartridge's Kotlin API — an
// `llm/v1` engine over `skainet-transformers-inference-qwen` (GGUF tokenizer → 28-layer Qwen3
// decoder, Q4_K_M weights kept packed → stop-token-aware decode), with the checkpoint's own
// ChatML template rendered inside the cartridge; (2) the recipe: fetch the pinned GGUF, smoke
// test, pack, sign.
//
// Beyond llm/v1 the engine exposes what a teaching app needs and the profile does not cover:
// tokenization, untemplated completion, and a step-by-step inspector that captures the
// next-token distribution and each block's residual stream.
//
// Packed weights are only usable with a native kernel backend, so each target brings its own:
// FFM on jvm, JNI NEON on android, cinterop NEON on Apple, the SIMD128 sidecar on wasmJs.
//
// Tests need the pinned GGUF on disk (~397 MB, never in git):
//   ~/.cache/skainet/models/unsloth_Qwen3-0.6B-GGUF (the shared SKaiNET model cache), or point
//   QWEN3_MODEL_DIR somewhere else. Without it the smoke tests skip loudly instead of failing.
plugins {
    alias(libs.plugins.kotlinMultiplatform)
    alias(libs.plugins.androidMultiplatformLibrary)
    alias(libs.plugins.vanniktech.mavenPublish)   // published: sk.ainet.cartridge:generator-qwen3-skainet (see publish.yml)
    id("sk.ainet.cartridge.blueprint")
}

val skainetVersion = "0.70.0"
val transformersVersion = "0.70.0"

kotlin {
    explicitApi()

    android {
        namespace = "sk.ainet.cartridge.generator.qwen3"
        compileSdk = libs.versions.androidCompileSdk.get().toInt()
        minSdk = libs.versions.androidMinSdk.get().toInt()
        compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) }
    }
    jvm { compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_21) } }
    jvmToolchain(21)
    iosArm64()
    iosSimulatorArm64()
    macosArm64()
    @OptIn(org.jetbrains.kotlin.gradle.ExperimentalWasmDsl::class)
    wasmJs { nodejs() }
    js { nodejs() }

    sourceSets {
        commonMain.dependencies {
            // The llm/v1 contract — see profiles/llm-v1.
            api(project(":profiles:llm-v1"))

            // api() so the version constraints reach consumers' metadata.
            api(project.dependencies.platform("sk.ainet.transformers:skainet-transformers-bom:$transformersVersion"))
            implementation("sk.ainet.transformers:skainet-transformers-core")
            implementation("sk.ainet.transformers:skainet-transformers-inference-qwen")

            api(project.dependencies.platform("sk.ainet:skainet-bom:$skainetVersion"))
            // RandomAccessSource is part of the public API (Qwen3GeneratorCartridge.open(source)).
            api("sk.ainet.core:skainet-io-core")
            implementation("sk.ainet.core:skainet-lang-core")
            implementation("sk.ainet.core:skainet-backend-api")
            implementation("sk.ainet.core:skainet-backend-cpu")
            implementation("sk.ainet.core:skainet-io-gguf")

            implementation(libs.kotlinx.coroutines.core)
        }
        jvmMain.dependencies {
            // FFM row-major kernel pack: packed Q4_K weights fall to the decoding reference
            // kernel without it — correct, but orders of magnitude slower per matmul.
            implementation("sk.ainet.core:skainet-backend-native-cpu")
        }
        androidMain.dependencies {
            // Hand-written ARM NEON kernels behind JNI; they register through ServiceLoader.
            implementation("sk.ainet.core:skainet-backend-jni-cpu:$skainetVersion")
        }
        appleMain.dependencies {
            // The same NEON kernels through cinterop; registered in installKernelPacks().
            implementation("sk.ainet.core:skainet-backend-native-cpu")
        }
        wasmJsMain.dependencies {
            // SIMD128 sidecar kernels; loaded in installKernelPacks().
            implementation("sk.ainet.core:skainet-backend-wasm-simd")
        }
        jvmTest.dependencies {
            implementation(libs.kotlinx.serialization.json)   // BlueprintBoundaryTest reads blueprint.json
        }
        commonTest.dependencies {
            implementation(libs.kotlin.test)
            implementation(libs.kotlinx.coroutines.test)
        }
    }
}

tasks.withType<org.jetbrains.kotlin.gradle.targets.jvm.tasks.KotlinJvmTest>().configureEach {
    // SKaiNET picks SIMD kernels where the JVM offers them; the FFM pack needs native access.
    jvmArgs("--add-modules", "jdk.incubator.vector", "--enable-native-access=ALL-UNNAMED")
    // Packed Q4_K_M weights are mapped, but the KV cache and activations are heap tensors.
    maxHeapSize = "4g"
    environment("QWEN3_MODEL_DIR", providers.gradleProperty("qwen3ModelDir").orNull ?: "")
}

tasks.withType<Test>().configureEach {
    systemProperty("blueprint.dir", layout.projectDirectory.asFile.absolutePath)
}
