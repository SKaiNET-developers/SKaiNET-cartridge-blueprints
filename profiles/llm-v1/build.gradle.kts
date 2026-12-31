// The `llm/v1` task profile: the host-facing contract for generation cartridges, implementing
// ADR-011 over ADR-007's descriptor groundwork. Mirrors asr/v1's two-layer shape: the Flow
// contract is the normative core, the callback bridge ships in the same artifact.
//
// Pure contract plus kotlinx-coroutines (for Flow) — no engine, no model, no SKaiNET, so it
// compiles for every target any generation blueprint needs: JVM, Android, Apple and the browser.
plugins {
    alias(libs.plugins.kotlinMultiplatform)
    alias(libs.plugins.androidMultiplatformLibrary)
    alias(libs.plugins.vanniktech.mavenPublish)   // published: sk.ainet.cartridge.profiles:llm-v1 (see publish.yml)
}

group = "sk.ainet.cartridge.profiles"
version = "0.1.0"

kotlin {
    explicitApi()

    android {
        namespace = "sk.ainet.cartridge.profile.llm.v1"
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
            api(libs.kotlinx.coroutines.core)
        }
        commonTest.dependencies {
            implementation(libs.kotlin.test)
            implementation(libs.kotlinx.coroutines.test)
        }
    }
}
