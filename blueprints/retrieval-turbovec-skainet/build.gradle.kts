import groovy.json.JsonSlurper
import kotlinx.serialization.json.JsonObject
import sk.ainet.cartridge.blueprint.core.DescriptorResolver
import sk.ainet.cartridge.blueprint.core.Documents
import sk.ainet.cartridge.blueprint.core.EffectiveLicense
import sk.ainet.cartridge.blueprint.core.InputResolver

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
//   ./gradlew -PturbovecIndexVersion=<version in ~/.m2> \
//       :blueprints:retrieval-turbovec-skainet:materializeCartridge -Pprofile=<your profile, a copy of profiles/example.cpu-x86-64.json with measurements>
//
// skainet-index-turbovec is not released: the module is part of the build only when -PturbovecIndexVersion names a
// version published to the local Maven repository (see settings.gradle.kts).
plugins {
    alias(libs.plugins.kotlinMultiplatform)
    id("sk.ainet.cartridge.blueprint")
}

val indexVersion = providers.gradleProperty("turbovecIndexVersion").get()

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
    }
}

tasks.withType<org.jetbrains.kotlin.gradle.targets.jvm.tasks.KotlinJvmTest>().configureEach {
    jvmArgs("--add-modules", "jdk.incubator.vector")
}

val work = layout.buildDirectory.dir("blueprint/work")

// ------------------------------------------------------------------------------------------------------------
// The descriptor materializeCartridge will write, for the runtime to embed. Resolved exactly as the
// Materializer resolves it, input licenses included. (Same task as in retrieval-turbovec-rust.)
// ------------------------------------------------------------------------------------------------------------

abstract class ResolveRuntimeDescriptor : DefaultTask() {
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE) abstract val recipe: RegularFileProperty
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE) abstract val profile: RegularFileProperty
    @get:OutputDirectory abstract val destination: DirectoryProperty

    @TaskAction fun resolve() {
        val bp = Documents.blueprint(recipe.get().asFile)
        val pf = Documents.profile(profile.get().asFile)
        Documents.requireMatch(bp, pf)
        val inputs = InputResolver.resolve(bp, pf)
        val b = bp.value
        val outputs = b.outputs.filter { it.flavor == null || it.flavor in pf.value.flavors }
        val upstream = outputs.flatMap { o -> o.derivedFrom.mapNotNull { b.source(it)?.license ?: inputs[it]?.license } }
        val descriptor = DescriptorResolver.resolve(b, pf.value, EffectiveLicense.compute(b.license, upstream))
        val out = destination.get().asFile
        out.deleteRecursively(); out.mkdirs()
        out.resolve("descriptor.json").writeText(Documents.json.encodeToString(JsonObject.serializer(), descriptor) + "\n")
    }
}

// Not named resolveRuntimeDescriptor: runtimes/lfm2-torq disables every task of that name unless its own
// blueprint is being materialized.
val resolveDescriptor = tasks.register<ResolveRuntimeDescriptor>("resolveDescriptor") {
    group = "cartridge blueprint steps"
    description = "The descriptor materializeCartridge will write, for the runtime to embed (ctg_descriptor_json)."
    recipe.set(blueprint.blueprintFile)
    profile.set(blueprint.profileFile)
    destination.set(work.map { it.dir("descriptor") })
}
val descriptorFile = resolveDescriptor.flatMap { it.destination.file("descriptor.json") }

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
    dependsOn(resolveDescriptor)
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
