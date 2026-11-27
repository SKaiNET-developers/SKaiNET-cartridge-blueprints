// Blueprint: an end-of-turn detector after pipecat-ai/smart-turn — a Whisper-tiny encoder with attention pooling
// and a small classifier over the last 8 seconds of speech, compiled with IREE.
//
// (1) The cartridge's Kotlin API in commonMain: the window and waveform normalization a host applies before the
// log-mel, and the reading of the two logits.
// (2) The recipe (src/jvmBuild): the model in the SKaiNET DSL and the tools behind blueprint.json's `steps`.
//
// State: the `convert` step and the upstream parity check exist. features, train, calibrate, measure, export,
// compile and pack are not written yet, so `materializeCartridge` does not work for this blueprint.
import groovy.json.JsonSlurper
import sk.ainet.cartridge.blueprint.gradle.IreeCompileTask
import java.nio.file.Files

plugins {
    alias(libs.plugins.kotlinMultiplatform)
    alias(libs.plugins.androidMultiplatformLibrary)
    alias(libs.plugins.kotlinSerialization)
    id("sk.ainet.cartridge.blueprint")
}

/** SKaiNET core: NN DSL, autograd, ONNX reader, StableHLO export. `-PskainetVersion=` tries another engine. */
val skainetVersion = providers.gradleProperty("skainetVersion").getOrElse("0.63.0")

/** SKaiNET-transformers: the Whisper encoder. Its BOM pins SKaiNET core 0.63.0. */
val transformersVersion = providers.gradleProperty("transformersVersion").getOrElse("0.64.2")

/** The protobuf runtime SKaiNET's ONNX reader is generated against; it is not on that module's API. */
val pbandkVersion = "0.16.0"

/** The reference the `upstream-parity` check compares with. Test classpath only. */
val onnxRuntimeVersion = "1.20.0"

kotlin {
    explicitApi()

    android {
        namespace = "sk.ainet.cartridge.classification.smartturn"
        compileSdk = libs.versions.androidCompileSdk.get().toInt()
        minSdk = libs.versions.androidMinSdk.get().toInt()
        compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) }
    }
    // SKaiNET inlines from JVM 21 bytecode.
    jvm {
        compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_21) }
        // The recipe's own tools (src/jvmBuild). Their own compilation, so the library never carries the model,
        // the ONNX reader or the encoder.
        val main by compilations.getting
        compilations.create("build") {
            associateWith(main)
            defaultSourceSet.dependencies {
                implementation("sk.ainet.core:skainet-compile-hlo:$skainetVersion")
                implementation("sk.ainet.core:skainet-compile-dag:$skainetVersion")
                implementation("sk.ainet.core:skainet-backend-cpu:$skainetVersion")
                implementation("sk.ainet.core:skainet-lang-core:$skainetVersion")
                implementation("sk.ainet.core:skainet-io-core:$skainetVersion")
                implementation("sk.ainet.core:skainet-io-safetensors:$skainetVersion")
                implementation("sk.ainet.core:skainet-io-onnx:$skainetVersion")
                implementation("pro.streem.pbandk:pbandk-runtime:$pbandkVersion")
                implementation("sk.ainet.transformers:skainet-transformers-inference-whisper:$transformersVersion")
                implementation(libs.audio.mel)
                implementation(libs.kotlinx.io.core)
                implementation(libs.kotlinx.serialization.json)
            }
        }
    }
    jvmToolchain(21)

    sourceSets {
        commonTest.dependencies {
            implementation(libs.kotlin.test)
        }
        jvmTest.dependencies {
            implementation(libs.kotlinx.serialization.json)
            implementation("com.microsoft.onnxruntime:onnxruntime:$onnxRuntimeVersion")
        }
    }
}

// The recipe's tools are tested like the library: jvmTest sees the `build` compilation and what it depends on.
val buildCompilation = kotlin.jvm().compilations.getByName("build")
kotlin.jvm().compilations.getByName("test").apply {
    associateWith(buildCompilation)
    defaultSourceSet.dependencies {
        implementation(files(buildCompilation.output.allOutputs))
        implementation(files(buildCompilation.runtimeDependencyFiles))
    }
}

tasks.withType<Test>().configureEach {
    systemProperty("blueprint.dir", layout.projectDirectory.asFile.absolutePath)
    // The upstream weights are never in the tree. Tests that need them run only when told where the file is:
    //   -PsmartTurnOnnx=/path/to/smart-turn-v3.2-gpu.onnx
    providers.gradleProperty("smartTurnOnnx").orNull?.let { systemProperty("smartturn.onnx", it) }
    // Reference audio and features for the front-end check, written by the reference script: -PsmartTurnGolden=<dir>
    providers.gradleProperty("smartTurnGolden").orNull?.let { systemProperty("smartturn.golden", it) }
    jvmArgs("--enable-preview", "--add-modules", "jdk.incubator.vector")
    maxHeapSize = "4g"
    testLogging { showStandardStreams = true }
}

// ------------------------------------------------------------------------------------------------------------
// The recipe (blueprint.json `steps`): `convert` and `export` so far.
// ------------------------------------------------------------------------------------------------------------

val work = layout.buildDirectory.dir("blueprint/work")

/** A step tool of this module's `build` compilation, on JDK 21 with the vector API SKaiNET's CPU backend uses. */
fun tool(name: String, main: String, configure: JavaExec.() -> Unit) =
    tasks.register<JavaExec>(name) {
        group = "cartridge blueprint steps"
        classpath = files(buildCompilation.output.allOutputs, buildCompilation.runtimeDependencyFiles)
        mainClass.set("sk.ainet.cartridge.classification.smartturn.$main")
        javaLauncher.set(javaToolchains.launcherFor { languageVersion.set(JavaLanguageVersion.of(21)) })
        jvmArgs("--enable-preview", "--add-modules", "jdk.incubator.vector")
        maxHeapSize = "4g"
        configure()
    }

// convert — flavor upstream-v3-2: the upstream ONNX initializers under the Kotlin model's parameter names.
val upstreamOnnx = providers.gradleProperty("smartTurnOnnx")
val convertedWeights = work.map { it.file("convert/upstream-v3-2/smart-turn.safetensors") }
tool("convert", "recipe.ConvertCliKt") {
    description = "convert: upstream smart-turn ONNX weights -> smart-turn.safetensors (ConvertCli). Needs -PsmartTurnOnnx=<file>."
    outputs.file(convertedWeights)
    doFirst {
        val onnx = upstreamOnnx.orNull ?: throw GradleException("pass -PsmartTurnOnnx=/path/to/smart-turn-v3.2-gpu.onnx")
        args("--onnx", onnx, "--out", convertedWeights.get().asFile.absolutePath)
    }
}

// export — the same model definition, traced with the weights -> StableHLO.
val modelMlir = work.map { it.file("export/upstream-v3-2/smart-turn.mlir") }
tool("exportStableHlo", "recipe.ExportCliKt") {
    description = "export: the model with its weights -> smart-turn.mlir, one static StableHLO function (ExportCli)"
    dependsOn("convert")
    inputs.file(convertedWeights).withPathSensitivity(PathSensitivity.NONE)
    outputs.file(modelMlir)
    maxHeapSize = "8g"
    doFirst { args("--weights", convertedWeights.get().asFile.absolutePath, "--out", modelMlir.get().asFile.absolutePath) }
}

// ------------------------------------------------------------------------------------------------------------
// Verification `host-parity`: the compiled function against the eager model, on this machine.
//
//   ./gradlew :blueprints:classification-smart-turn-iree:parityHost -PsmartTurnOnnx=<file>
// ------------------------------------------------------------------------------------------------------------

/** The compiler image pinned in blueprint.json's toolchain. */
@Suppress("UNCHECKED_CAST")
val ireeImage: String = (((JsonSlurper().parse(file("blueprint.json")) as Map<String, Any?>)["toolchain"] as Map<String, Any?>)["iree-tools"] as Map<String, Any?>)["image"] as String

val parityDir = layout.buildDirectory.dir("parity/upstream-v3-2")
val parityInputs = tool("parityInputs", "recipe.ParityCliKt") {
    group = "verification"
    description = "parity: log-mels and the eager model's logits for them (ParityCli --mode write)"
    dependsOn("convert")
    inputs.file(convertedWeights).withPathSensitivity(PathSensitivity.NONE)
    outputs.dir(parityDir.map { it.dir("io") })
    doFirst { args("--mode", "write", "--weights", convertedWeights.get().asFile.absolutePath, "--dir", parityDir.get().dir("io").asFile.absolutePath) }
}
val parityCompile = tasks.register<IreeCompileTask>("parityCompile") {
    group = "verification"
    dependsOn("exportStableHlo")
    image.set(ireeImage)
    input.set(modelMlir)
    backend.set("cpu")
    target.set("host")
    output.set(parityDir.map { it.file("smart-turn.vmfb") })
}
val parityRun = tasks.register<Exec>("parityRun") {
    group = "verification"
    description = "parity: iree-run-module on the host build of the model, one call per input"
    dependsOn(parityInputs)
    val vmfb = parityCompile.flatMap { it.output }
    inputs.file(vmfb).withPathSensitivity(PathSensitivity.NONE)
    doFirst {
        val io = parityDir.get().dir("io").asFile
        val uid = runCatching { Files.getAttribute(io.toPath(), "unix:uid").toString() }.getOrNull()
        commandLine(buildList {
            addAll(listOf("docker", "run", "--rm"))
            if (uid != null) addAll(listOf("--user", uid))
            addAll(listOf("-v", "${vmfb.get().asFile.parentFile}:/module:ro", "-v", "$io:/io", ireeImage))
            addAll(listOf("shell", "-c", "set -e; for f in /io/input-*.npy; do o=\$(echo \$f | sed s/input-/output-/); " +
                "iree-run-module --device=local-task --module=/module/smart-turn.vmfb --function=classify --input=@\$f --output=@\$o; done"))
        })
    }
}
tool("parityHost", "recipe.ParityCliKt") {
    group = "verification"
    description = "parity: the compiled module vs the eager model (blueprint.json verification host-parity)"
    dependsOn(parityRun)
    doFirst { args("--mode", "compare", "--dir", parityDir.get().dir("io").asFile.absolutePath, "--tolerance", "0.001") }
}

// inventory — what SKaiNET's ONNX reader sees in a file, in a form that can be diffed against another reader.
tool("onnxInventory", "recipe.OnnxInventoryCliKt") {
    group = "verification"
    description = "Lists the initializers and node types SKaiNET's ONNX reader finds in -PsmartTurnOnnx=<file>."
    doFirst {
        val onnx = upstreamOnnx.orNull ?: throw GradleException("pass -PsmartTurnOnnx=/path/to/model.onnx")
        args("--onnx", onnx)
        providers.gradleProperty("inventoryOut").orNull?.let { args("--out", it) }
    }
}
