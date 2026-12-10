import groovy.json.JsonSlurper

// Blueprint: a frozen TurboQuant vector index served by SKaiNET's Kotlin port of turbovec
// (sk.ainet.core:skainet-index-turbovec).
//
// The twin of retrieval-turbovec-rust: same pack layout, same index file format, same input and output encodings,
// a different runtime. It exists to show one index artifact served by two stacks behind the Runtime ABI.
//
// Two things in this module: (1) the cartridge's Kotlin API, TurbovecRetriever, in commonMain, plus the JVM command
// that builds the index; (2) the recipe. The ABI library itself is :runtimes:turbovec-skainet (Kotlin/Native).
//
//   python3 ../retrieval-turbovec-rust/tools/make_sample_corpus.py
//   ./gradlew :blueprints:retrieval-turbovec-skainet:materializeCartridge -Pprofile=<your profile, a copy of profiles/example.cpu-x86-64.json with measurements>
plugins {
    alias(libs.plugins.kotlinMultiplatform)
    id("sk.ainet.cartridge.blueprint")
}

// The same version as toolchain.skainet-index-turbovec in blueprint.json.
val indexVersion = "0.68.0"

kotlin {
    explicitApi()

    jvm { compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_21) } }
    jvmToolchain(21)
    linuxX64()

    sourceSets {
        commonMain.dependencies {
            api("sk.ainet.core:skainet-index-turbovec:$indexVersion")
        }
        commonTest.dependencies {
            implementation(libs.kotlin.test)
        }
        jvmTest.dependencies {
            implementation(libs.kotlinx.serialization.json)   // BlueprintBoundaryTest reads blueprint.json
        }
    }
}

tasks.withType<org.jetbrains.kotlin.gradle.targets.jvm.tasks.KotlinJvmTest>().configureEach {
    jvmArgs("--add-modules", "jdk.incubator.vector")
    systemProperty("blueprint.dir", layout.projectDirectory.asFile.absolutePath)
}

val work = layout.buildDirectory.dir("blueprint/work")

// The descriptor materializeCartridge will write, for the runtime to embed: the plugin's blueprintResolveDescriptor.
val descriptorFile = blueprint.resolvedDescriptorFile

// ------------------------------------------------------------------------------------------------------------
// build-runtime: the Kotlin/Native ABI library, with the resolved descriptor embedded.
// ------------------------------------------------------------------------------------------------------------

evaluationDependsOn(":runtimes:turbovec-skainet")
val cartridgeRuntime = project(":runtimes:turbovec-skainet")
// Without a profile there is no descriptor to resolve: the runtime then compiles with an empty one (plain `build`).
if (providers.gradleProperty("profile").isPresent) {
    (cartridgeRuntime.extensions.getByName("turbovecDescriptorFile") as RegularFileProperty).set(descriptorFile)
}

// The library is compiled against a checked-in copy of cartridge_abi.h; the recipe pins the same file as a source.
val verifyAbiHeader = tasks.register("verifyAbiHeader") {
    group = "cartridge blueprint steps"
    description = "Fails unless the header the runtime is compiled against is the fetched, pinned cartridge_abi.h."
    dependsOn("blueprintFetch")
    val fetched = blueprint.sourceFile("cartridge-abi", "cartridge-abi/include/cartridge_abi.h")
    val compiledAgainst = rootProject.file("runtimes/lfm2-torq/native/include/cartridge_abi.h")
    doLast {
        if (!fetched.get().asFile.readBytes().contentEquals(compiledAgainst.readBytes())) {
            throw GradleException("$compiledAgainst is not the cartridge_abi.h the blueprint pins")
        }
    }
}

@Suppress("UNCHECKED_CAST")
val runtimeLibrary = cartridgeRuntime.extensions.getByName("cartridgeLibrary") as Provider<File>
val linkRuntime = cartridgeRuntime.tasks.named("linkCartridgeReleaseSharedLinuxX64")
// The header check needs the fetch, and the fetch needs a profile: only when one is given (a materialization).
if (providers.gradleProperty("profile").isPresent) linkRuntime.configure { dependsOn(verifyAbiHeader) }

// ------------------------------------------------------------------------------------------------------------
// build-index (kind quantize): the profile's corpus becomes the frozen index. Shape comes from the descriptor.
// ------------------------------------------------------------------------------------------------------------

val indexFile = work.map { it.file("index/index.tvim") }
val jvmMain = kotlin.jvm().compilations.getByName("main")
val buildIndex = tasks.register<JavaExec>("buildIndex") {
    group = "cartridge blueprint steps"
    description = "BuildIndex: the corpus input, quantized and packed into one frozen index file."
    dependsOn(descriptorFile)
    classpath(jvmMain.output.allOutputs, jvmMain.runtimeDependencyFiles)
    mainClass.set("sk.ainet.cartridge.retrieval.turbovec.BuildIndexKt")
    jvmArgs("--add-modules", "jdk.incubator.vector")
    val corpus = blueprint.inputFile("corpus")
    val descriptor = descriptorFile
    val out = indexFile
    inputs.file(corpus)
    outputs.file(out)
    doFirst {
        @Suppress("UNCHECKED_CAST")
        val attributes = (JsonSlurper().parse(descriptor.get().asFile) as Map<String, Any?>)["attributes"] as Map<String, Any?>
        args(
            corpus.get().asFile.absolutePath,
            attributes.getValue("embedding_dimensions").toString(),
            attributes.getValue("bit_width").toString(),
            out.get().asFile.absolutePath,
        )
    }
}

blueprint.product("native-runtime", linkRuntime.map { layout.projectDirectory.file(runtimeLibrary.get().absolutePath) })
blueprint.product("index", buildIndex.map { indexFile.get() })
// What provenance records is what this build used: the Kotlin plugin that compiles and links the library, and the
// index module on the classpath.
blueprint.toolUsed("kotlin-native", org.jetbrains.kotlin.gradle.plugin.getKotlinPluginVersion(logger))
blueprint.toolUsed("skainet-index-turbovec", indexVersion)

// ------------------------------------------------------------------------------------------------------------
// Checks on the finished pack (`verification` in blueprint.json). The checker drives the pack through the Runtime
// ABI only and is shared with the twin blueprint; it needs python3 with numpy, and nm.
// ------------------------------------------------------------------------------------------------------------

val goldenTool = rootDir.resolve("blueprints/retrieval-turbovec-skainet/tools/golden.py")
val goldenSet = rootDir.resolve("blueprints/retrieval-turbovec-skainet/samples/golden-queries.json")

fun packCheck(name: String, what: String, mode: String, vararg more: File) = tasks.register<Exec>(name) {
    group = "verification"
    description = what
    val pack = blueprint.packDir
    dependsOn(pack)
    inputs.files(goldenTool, *more)
    doFirst { commandLine(listOf("python3", goldenTool.path, mode, pack.get().asFile.path) + more.map { it.path }) }
}

val abiConformance = packCheck(
    "abiConformance",
    "The pack through the Runtime ABI: exported symbols, embedded descriptor, lifecycle and status codes. Any corpus.",
    "conform",
)
val goldenCheck = packCheck(
    "goldenCheck",
    "abiConformance plus the golden query set. Only for a pack built from the sample corpus.",
    "check", goldenSet,
)

tasks.register("checkCartridge") {
    group = "verification"
    description = "Materializes the pack, verifies it as a host would (verifyCartridge) and runs the golden check."
    dependsOn("verifyCartridge", goldenCheck)
}
goldenCheck.configure { mustRunAfter("verifyCartridge") }
abiConformance.configure { mustRunAfter("verifyCartridge") }
