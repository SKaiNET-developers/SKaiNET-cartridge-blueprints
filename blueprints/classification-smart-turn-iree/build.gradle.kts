// Blueprint: an end-of-turn detector after pipecat-ai/smart-turn — a Whisper-tiny encoder with attention pooling
// and a small classifier over the last 8 seconds of speech, compiled with IREE.
//
// (1) The cartridge's Kotlin API in commonMain: the front end (window, waveform normalization, log-mel), the pack
// on disk and the detector over a module runner; in androidMain, that runner on the IREE runtime.
// (2) The recipe (src/jvmBuild): the model in the SKaiNET DSL and the tools behind blueprint.json's `steps`.
//
// State: both flavors go through export, compile, build-runtime, pack and sign; `upstream-v3-2` starts from convert,
// `whisper-tiny-ende` from features and train. `measure` runs by name on a dataset. calibrate is not written yet.
//
//   ./gradlew :blueprints:classification-smart-turn-iree:materializeCartridge -Pprofile=<yours>.json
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
val skainetVersion = providers.gradleProperty("skainetVersion").getOrElse("0.66.0")

/** SKaiNET-transformers: the Whisper encoder. Its BOM pins SKaiNET core 0.66.0. */
val transformersVersion = providers.gradleProperty("transformersVersion").getOrElse("0.66.0")

/** The SKaiNET-transformers Android runtime with the generic module runner `libskainet_iree_module.so`. */
val moduleRuntimeVersion = providers.gradleProperty("moduleRuntimeVersion").getOrElse("0.66.0")

/** The protobuf runtime SKaiNET's ONNX reader is generated against; it is not on that module's API. */
val pbandkVersion = "0.16.0"

/** The example's data adapter only (src/jvmExample): parquet through DuckDB. Never on the recipe's classpath. */
val duckdbVersion = "2.0.0.1"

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
                implementation(libs.kotlinx.io.core)
                implementation(libs.kotlinx.serialization.json)
            }
        }
        // The example's data adapter (PrepareTurnDataCli): its own compilation, so parquet, FLAC and DuckDB stay
        // out of the recipe and out of the library.
        val build by compilations.getting
        compilations.create("example") {
            associateWith(build)
            defaultSourceSet.dependencies {
                implementation("org.duckdb:duckdb_jdbc:$duckdbVersion")
                implementation(libs.kotlinx.serialization.json)
            }
        }
    }
    jvmToolchain(21)

    sourceSets {
        commonMain.dependencies {
            implementation(libs.kotlinx.serialization.json)
            api(libs.kotlinx.io.core)
            api(libs.audio.mel)   // the front end: the same log-mel on the build machine and on the device
        }
        androidMain.dependencies {
            api("sk.ainet.transformers:skainet-transformers-runtime-iree-android:$moduleRuntimeVersion")  // IreeModuleRunner
        }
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
    // Real recordings for the upstream-parity check: -PsmartTurnDataset=<dataset.json> (see "Measure" in the README)
    providers.gradleProperty("smartTurnDataset").orNull?.let { systemProperty("smartturn.dataset", it) }
    jvmArgs("--enable-preview", "--add-modules", "jdk.incubator.vector")
    maxHeapSize = "4g"
    testLogging { showStandardStreams = true }
}

// ------------------------------------------------------------------------------------------------------------
// The recipe (blueprint.json `steps`). `fetch`, `pack` and `sign` are the plugin's.
//
//   ./gradlew :blueprints:classification-smart-turn-iree:materializeCartridge -Pprofile=<yours>.json
// ------------------------------------------------------------------------------------------------------------

/** Upstream's weights, converted. */
val upstreamFlavor = "upstream-v3-2"

/** The pinned Whisper-tiny encoder, frozen, with a head trained by this recipe. Needs the `dataset` input. */
val trainedFlavor = "whisper-tiny-ende"

/** The flavor being built: the profile's, or without a profile `-Pflavor=` (default: the upstream one). */
@Suppress("UNCHECKED_CAST")
val flavorId: String = run {
    val chosen = providers.gradleProperty("profile").orNull?.let { path ->
        val profile = listOf(file(path), rootProject.file(path)).firstOrNull { it.isFile } ?: throw GradleException("no profile at $path")
        val flavors = (JsonSlurper().parse(profile) as Map<String, Any?>)["flavors"] as? List<String> ?: emptyList()
        flavors.singleOrNull() ?: throw GradleException("The profile must select exactly one flavor; it selects $flavors.")
    } ?: providers.gradleProperty("flavor").getOrElse(upstreamFlavor)
    if (chosen !in setOf(upstreamFlavor, trainedFlavor)) throw GradleException("Unknown flavor \"$chosen\": $upstreamFlavor or $trainedFlavor.")
    chosen
}

val work = layout.buildDirectory.dir("blueprint/work")
val selected = blueprint.target

/** A step tool of this module's `build` compilation, on JDK 21 with the vector API SKaiNET's CPU backend uses. */
fun tool(name: String, main: String, extra: org.jetbrains.kotlin.gradle.plugin.KotlinCompilation<*>? = null, configure: JavaExec.() -> Unit) =
    tasks.register<JavaExec>(name) {
        group = "cartridge blueprint steps"
        classpath = files(buildCompilation.output.allOutputs, buildCompilation.runtimeDependencyFiles)
        if (extra != null) classpath += files(extra.output.allOutputs, extra.runtimeDependencyFiles)
        mainClass.set("sk.ainet.cartridge.classification.smartturn.$main")
        javaLauncher.set(javaToolchains.launcherFor { languageVersion.set(JavaLanguageVersion.of(21)) })
        jvmArgs("--enable-preview", "--add-modules", "jdk.incubator.vector")
        maxHeapSize = "4g"
        configure()
    }

// fetch — the pinned upstream file, digest-verified by `blueprintFetch` (needs a profile). For work on the recipe
// without a profile, -PsmartTurnOnnx=<file> names a local copy instead; the tests use the same property.
val localOnnx = providers.gradleProperty("smartTurnOnnx")
val upstreamOnnx: Provider<RegularFile> =
    if (localOnnx.isPresent) layout.file(localOnnx.map { file(it) })
    else blueprint.sourceFile("smart-turn-onnx", "smart-turn-v3.2-gpu.onnx")

// convert — the upstream ONNX initializers under the Kotlin model's parameter names, and the label set.
val convertDir = work.map { it.dir("convert/$upstreamFlavor") }
val convert = tool("convert", "recipe.ConvertCliKt") {
    description = "convert: upstream smart-turn ONNX weights -> smart-turn.safetensors, and label-set.json (ConvertCli)"
    inputs.file(upstreamOnnx).withPathSensitivity(PathSensitivity.NONE)
    outputs.dir(convertDir)
    doFirst {
        args(
            "--onnx", upstreamOnnx.get().asFile.absolutePath,
            "--out", convertDir.get().file("smart-turn.safetensors").asFile.absolutePath,
            "--label-set", convertDir.get().file("label-set.json").asFile.absolutePath,
        )
    }
}
// `map`, not `flatMap`: the provider must carry the task that writes the file.
val convertedWeights = convert.map { convertDir.get().file("smart-turn.safetensors") }

// The `dataset` input: the profile's, or -PsmartTurnDataset=<dataset.json> without a profile.
val localDataset = providers.gradleProperty("smartTurnDataset")
val datasetManifest: Provider<RegularFile> =
    if (localDataset.isPresent) layout.file(localDataset.map { file(it) }) else blueprint.inputFile("dataset")

// The pinned Whisper checkpoint of the trained flavor: fetched, or -PwhisperTiny=<model.safetensors> without a profile.
val localWhisper = providers.gradleProperty("whisperTiny")
val whisperWeights: Provider<RegularFile> =
    if (localWhisper.isPresent) layout.file(localWhisper.map { file(it) })
    else blueprint.sourceFile("encoder-whisper-tiny", "model.safetensors")

// A step's `params` are read from blueprint.json, so the recipe has one place that states them.
@Suppress("UNCHECKED_CAST")
val stepParams: Map<String, Map<String, Any?>> =
    ((JsonSlurper().parse(file("blueprint.json")) as Map<String, Any?>)["steps"] as List<Map<String, Any?>>)
        .associate { it["id"] as String to ((it["params"] as? Map<String, Any?>) ?: emptyMap()) }
fun param(step: String, name: String): String = stepParams.getValue(step)[name]?.toString() ?: throw GradleException("blueprint.json: step $step has no param $name")

// How many of the encoder's last layers train with the head: blueprint.json's `unfreeze_last`, or for an
// experiment -PunfreezeLast=<k>. 0 trains the head alone on the whole encoder's rows.
val unfreezeLast: Int = providers.gradleProperty("unfreezeLast").getOrElse(param("train", "unfreeze_last")).toInt()
val splitSuffix = if (unfreezeLast == 0) "" else "-unfrozen$unfreezeLast"

// features — every train and dev recording through the frozen part of the encoder, cached. About an hour per
// 16,000 recordings on ten cores; resumable.
val featuresDir = work.map { it.dir("features/$trainedFlavor$splitSuffix") }
val features = tool("features", "recipe.FeaturesKt") {
    description = "features: the dataset's train and dev recordings -> frozen encoder rows, in safetensors shards (FeaturesCli)"
    inputs.file(datasetManifest).withPathSensitivity(PathSensitivity.NONE)
    inputs.file(whisperWeights).withPathSensitivity(PathSensitivity.NONE)
    outputs.dir(featuresDir)
    maxHeapSize = "12g"
    val workers = providers.gradleProperty("featureWorkers")
    doFirst {
        args("--manifest", datasetManifest.get().asFile.absolutePath, "--encoder", whisperWeights.get().asFile.absolutePath, "--out", featuresDir.get().asFile.absolutePath)
        args("--unfreeze-last", unfreezeLast.toString())
        workers.orNull?.let { args("--workers", it) }
    }
}

// train — the head on those rows; the encoder stays as pinned.
val trainDir = work.map { it.dir("train/$trainedFlavor$splitSuffix") }
val train = tool("train", "recipe.TrainCliKt") {
    description = "train: the pooling and classifier head on the cached rows -> smart-turn.safetensors, label-set.json, train-report.json (TrainCli)"
    inputs.dir(features.map { featuresDir.get() }).withPathSensitivity(PathSensitivity.RELATIVE)
    inputs.file(whisperWeights).withPathSensitivity(PathSensitivity.NONE)
    inputs.property("params", stepParams.getValue("train").toString())
    // Experiments only, each recorded in the train report: -PlearningRate=, -PtrainInit=<smart-turn.safetensors>
    // to start from an earlier run, -PtrainMaxSteps=<n> to time a few steps.
    val learningRate = providers.gradleProperty("learningRate")
    val trainInit = providers.gradleProperty("trainInit")
    val trainMaxSteps = providers.gradleProperty("trainMaxSteps")
    val trainMaxEpochs = providers.gradleProperty("trainMaxEpochs")
    val trainBatch = providers.gradleProperty("trainBatch")
    inputs.property("experiment", listOf(learningRate.orNull, trainInit.orNull, trainMaxSteps.orNull, trainMaxEpochs.orNull, trainBatch.orNull).toString())
    outputs.dir(trainDir)
    maxHeapSize = "12g"
    doFirst {
        args(
            "--features", featuresDir.get().asFile.absolutePath,
            "--encoder", whisperWeights.get().asFile.absolutePath,
            "--out", trainDir.get().asFile.absolutePath,
            "--seed", param("train", "seed"),
            "--learning-rate", param("train", "learning_rate"),
            "--dropout", param("train", "dropout"),
            "--batch", trainBatch.getOrElse(param("train", "batch")),
            "--max-epochs", param("train", "max_epochs"),
            "--patience", param("train", "patience"),
        )
        learningRate.orNull?.let { args("--learning-rate", it) }
        trainInit.orNull?.let { args("--init", file(it).absolutePath) }
        trainMaxSteps.orNull?.let { args("--max-steps", it) }
        trainMaxEpochs.orNull?.let { args("--max-epochs", it) }
    }
}

// What the rest of the recipe builds from, by flavor.
val modelWeights: Provider<RegularFile> =
    if (flavorId == upstreamFlavor) convertedWeights else train.map { trainDir.get().file("smart-turn.safetensors") }
val labelSet: Provider<RegularFile> =
    if (flavorId == upstreamFlavor) convert.map { convertDir.get().file("label-set.json") } else train.map { trainDir.get().file("label-set.json") }

// export — the same model definition, traced with the weights -> StableHLO.
val modelMlir = work.map { it.file("export/$flavorId/smart-turn.mlir") }
val export = tool("exportStableHlo", "recipe.ExportCliKt") {
    description = "export: the model with its weights -> smart-turn.mlir, one static StableHLO function (ExportCli)"
    inputs.file(modelWeights).withPathSensitivity(PathSensitivity.NONE)
    outputs.file(modelMlir)
    maxHeapSize = "8g"
    doFirst { args("--weights", modelWeights.get().asFile.absolutePath, "--out", modelMlir.get().asFile.absolutePath) }
}

// compile — the graph -> .vmfb for the profile's target.
val compile = tasks.register<IreeCompileTask>("compile") {
    group = "cartridge blueprint steps"
    description = "compile: smart-turn.mlir -> smart-turn.vmfb for the profile's target (IREE)"
    image.set(selected.map { it.image("iree-tools") })
    input.set(export.map { modelMlir.get() })
    backend.set(selected.map { it.param("backend") })
    target.set(selected.map { it.param("iree_target") })
    output.set(work.zip(selected) { w, t -> w.file("compile/${t.id}/$flavorId/smart-turn.vmfb") })
}

// build-runtime — the generic single-shot module runner for the target ABI, from the released Android runtime (AAR).
val runtimeAar: Configuration = configurations.create("runtimeAar") { isCanBeConsumed = false; isTransitive = false }
dependencies { runtimeAar("sk.ainet.transformers:skainet-transformers-runtime-iree-android:$moduleRuntimeVersion@aar") }

val extractRuntime = tasks.register<Copy>("extractRuntime") {
    group = "cartridge blueprint steps"
    description = "build-runtime: libskainet_iree_module.so for the target ABI, from the released SKaiNET-transformers runtime"
    val abi = selected.map { it.abi }
    from(runtimeAar.elements.map { files -> files.map { zipTree(it) } }) {
        include { it.path == "jni/${abi.get()}/libskainet_iree_module.so" }
        eachFile { path = name }
        includeEmptyDirs = false
    }
    into(work.zip(selected) { w, t -> w.dir("runtime/${t.abi}") })
}

// measure — the test split of the `dataset` input, once. Run it by name; copy `quality` from the report into your
// profile.
val qualityReport = layout.buildDirectory.file("blueprint/quality-report.$flavorId$splitSuffix.json")
tool("measure", "recipe.MeasureCliKt") {
    description = "measure: accuracy, precision, recall and F1 on the test split, overall and per language (MeasureCli)"
    inputs.file(modelWeights).withPathSensitivity(PathSensitivity.NONE)
    inputs.file(datasetManifest).withPathSensitivity(PathSensitivity.NONE)
    outputs.file(qualityReport)
    val workers = providers.gradleProperty("measureWorkers")
    doFirst {
        args(
            "--weights", modelWeights.get().asFile.absolutePath,
            "--manifest", datasetManifest.get().asFile.absolutePath,
            "--out", qualityReport.get().asFile.absolutePath,
            "--predictions", layout.buildDirectory.file("blueprint/predictions.$flavorId$splitSuffix.tsv").get().asFile.absolutePath,
        )
        workers.orNull?.let { args("--workers", it) }
    }
}

blueprint.product("runtime-so", extractRuntime.map { work.get().file("runtime/${selected.get().abi}/libskainet_iree_module.so") })
blueprint.product("model-vmfb", compile.flatMap { it.output }, flavor = flavorId)
blueprint.product("label-set-json", labelSet, flavor = flavorId)

// ------------------------------------------------------------------------------------------------------------
// Verification `host-parity`: the compiled function against the eager model, on this machine.
//
//   ./gradlew :blueprints:classification-smart-turn-iree:parityHost -PsmartTurnOnnx=<file>
// ------------------------------------------------------------------------------------------------------------

/** The compiler image pinned in blueprint.json's toolchain; read here so the check runs without a profile. */
@Suppress("UNCHECKED_CAST")
val ireeImage: String = (((JsonSlurper().parse(file("blueprint.json")) as Map<String, Any?>)["toolchain"] as Map<String, Any?>)["iree-tools"] as Map<String, Any?>)["image"] as String

val parityDir = layout.buildDirectory.dir("parity/$flavorId")
val parityInputs = tool("parityInputs", "recipe.ParityCliKt") {
    group = "verification"
    description = "parity: log-mels and the eager model's logits for them (ParityCli --mode write)"
    inputs.file(modelWeights).withPathSensitivity(PathSensitivity.NONE)
    outputs.dir(parityDir.map { it.dir("io") })
    doFirst { args("--mode", "write", "--weights", modelWeights.get().asFile.absolutePath, "--dir", parityDir.get().dir("io").asFile.absolutePath) }
}
val parityCompile = tasks.register<IreeCompileTask>("parityCompile") {
    group = "verification"
    image.set(ireeImage)
    input.set(export.map { modelMlir.get() })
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

// ------------------------------------------------------------------------------------------------------------
// The measurement again, on the compiled module: every test recording through the host build of the model.
//
//   ./gradlew :blueprints:classification-smart-turn-iree:measureModule -PsmartTurnOnnx=<file> -PsmartTurnDataset=<dataset.json>
//
// Needs Docker, and `measure` to have run: its predictions are what the module's logits are compared with.
// ------------------------------------------------------------------------------------------------------------

val moduleIo = layout.buildDirectory.dir("measure-module/$flavorId/io")
val measureModuleInputs = tool("measureModuleInputs", "recipe.MeasureCliKt") {
    group = "verification"
    description = "measure: the test split's log-mels as .npy, the compiled module's inputs (MeasureCli --write-inputs)"
    inputs.file(datasetManifest).withPathSensitivity(PathSensitivity.NONE)
    outputs.dir(moduleIo)
    doFirst { args("--manifest", datasetManifest.get().asFile.absolutePath, "--write-inputs", moduleIo.get().asFile.absolutePath) }
}
val measureModuleRun = tasks.register<Exec>("measureModuleRun") {
    group = "verification"
    description = "measure: iree-run-module on the host build of the model, one call per test recording"
    dependsOn(measureModuleInputs)
    val vmfb = parityCompile.flatMap { it.output }
    inputs.file(vmfb).withPathSensitivity(PathSensitivity.NONE)
    val jobs = providers.gradleProperty("measureWorkers").orElse((Runtime.getRuntime().availableProcessors() / 2).coerceAtLeast(1).toString())
    doFirst {
        val io = moduleIo.get().asFile
        val uid = runCatching { Files.getAttribute(io.toPath(), "unix:uid").toString() }.getOrNull()
        commandLine(buildList {
            addAll(listOf("docker", "run", "--rm"))
            if (uid != null) addAll(listOf("--user", uid))
            addAll(listOf("-v", "${vmfb.get().asFile.parentFile}:/module:ro", "-v", "$io:/io", ireeImage))
            // local-sync: one thread per call, the calls in parallel.
            addAll(listOf("shell", "-c", "set -e; rm -f /io/output-*.npy; ls /io | grep '^input-' | sed 's/^input-//' | xargs -P ${jobs.get()} -I{} " +
                "iree-run-module --device=local-sync --module=/module/smart-turn.vmfb --function=classify --input=@/io/input-{} --output=@/io/output-{} > /dev/null"))
        })
    }
}
tool("measureModule", "recipe.MeasureCliKt") {
    group = "verification"
    description = "measure: accuracy of the compiled module on the test split, and its logits against the eager model's"
    dependsOn(measureModuleRun)
    doFirst {
        val eager = layout.buildDirectory.file("blueprint/predictions.$flavorId$splitSuffix.tsv").get().asFile
        if (!eager.isFile) throw GradleException("run `measure` first: ${eager.path} holds what the module is compared with")
        args(
            "--manifest", datasetManifest.get().asFile.absolutePath,
            "--module-outputs", moduleIo.get().asFile.absolutePath,
            "--out", layout.buildDirectory.file("blueprint/quality-report.$flavorId$splitSuffix.module.json").get().asFile.absolutePath,
            "--compare", eager.absolutePath, "--tolerance", "0.001",
        )
    }
}

// inventory — what SKaiNET's ONNX reader sees in a file, in a form that can be diffed against another reader.
tool("onnxInventory", "recipe.OnnxInventoryCliKt") {
    group = "verification"
    description = "Lists the initializers and node types SKaiNET's ONNX reader finds in -PsmartTurnOnnx=<file>."
    doFirst {
        val onnx = localOnnx.orNull ?: throw GradleException("pass -PsmartTurnOnnx=/path/to/model.onnx")
        args("--onnx", onnx)
        providers.gradleProperty("inventoryOut").orNull?.let { args("--out", it) }
    }
}

// ------------------------------------------------------------------------------------------------------------
// Not a recipe step: the example's data adapter. Upstream's smart-turn data (parquet, FLAC) -> a dataset manifest
// and 16 kHz WAV files.
//
//   ./gradlew :blueprints:classification-smart-turn-iree:prepareSmartTurnData \
//       -PdatasetDir=<where the manifest and WAVs go> -PacceptDatasetLicense=CC-BY-4.0
// ------------------------------------------------------------------------------------------------------------

tool("prepareSmartTurnData", "example.PrepareTurnDataCliKt", kotlin.jvm().compilations.getByName("example")) {
    group = "cartridge blueprint example"
    description = "example data: the pinned smart-turn test parquet files, English and German rows -> dataset.json + 16 kHz WAV (DuckDB)"
    val out = providers.gradleProperty("datasetDir")
    val accept = providers.gradleProperty("acceptDatasetLicense")
    val only = providers.gradleProperty("datasetOnly")
    val cache = providers.gradleProperty("datasetCache")
    val languages = providers.gradleProperty("datasetLanguages")
    val sources = providers.gradleProperty("datasetSources")
    doFirst {
        val dir = file(out.orNull ?: throw GradleException("pass -PdatasetDir=<directory for dataset.json and the WAV files>"))
        args(
            // -PdatasetSources=test (default), train, or train,test
            "--source", sources.getOrElse("test").split(',').joinToString(",") { file("samples/smart-turn-${it.trim()}.source.json").absolutePath },
            "--out", dir.absolutePath,
            "--cache", (cache.orNull?.let(::file) ?: dir.resolve(".parquet")).absolutePath,
            "--accept-license", accept.getOrElse("none"),
        )
        only.orNull?.let { args("--only", it) }
        languages.orNull?.let { args("--languages", it) }
    }
}
