import groovy.json.JsonSlurper
import kotlinx.serialization.json.JsonObject
import sk.ainet.cartridge.blueprint.core.DescriptorResolver
import sk.ainet.cartridge.blueprint.core.Documents
import sk.ainet.cartridge.blueprint.core.EffectiveLicense
import sk.ainet.cartridge.blueprint.core.InputResolver

// Blueprint: a frozen TurboQuant vector index served by the upstream Rust turbovec crate.
//
// Unlike its siblings this module has no Kotlin API and no SKaiNET dependency: the runtime is a Rust cdylib that
// exports the Cartridge Runtime ABI. It exists to test the spec against a non-KMP stack. The tasks below are the
// `steps` of blueprint.json, registered as named products for `materializeCartridge`.
//
//   python3 tools/make_sample_corpus.py
//   ./gradlew :blueprints:retrieval-turbovec-rust:materializeCartridge -Pprofile=<your profile, a copy of profiles/example.cpu-x86-64.json with measurements>
//
// The glue crate (turbovec-cartridge: the ctg_* exports and build_index) is this repository's own code, in
// runtimes/turbovec-rust; -PturbovecCartridgeCrate=<dir> builds another copy. The engine it wraps is the pinned
// upstream source.
plugins {
    base
    id("sk.ainet.cartridge.blueprint")
}

// -PblueprintFile=<file> validates another draft of the recipe (blueprint.natural.json).
providers.gradleProperty("blueprintFile").orNull?.let { blueprint.blueprintFile.set(layout.projectDirectory.file(it)) }

val revision = "c3b043b992290ff223b903046af7f6683768241c"
val work = layout.buildDirectory.dir("blueprint/work")
val glueCrate = providers.gradleProperty("turbovecCartridgeCrate")
    .orElse(rootDir.resolve("runtimes/turbovec-rust").path)

// ------------------------------------------------------------------------------------------------------------
// The descriptor materializeCartridge will write, for the runtime to embed. Resolved exactly as the
// Materializer resolves it, input licenses included.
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

val resolveRuntimeDescriptor = tasks.register<ResolveRuntimeDescriptor>("resolveDescriptor") {
    group = "cartridge blueprint steps"
    description = "The descriptor materializeCartridge will write, for the runtime to embed (ctg_descriptor_json)."
    recipe.set(blueprint.blueprintFile)
    profile.set(blueprint.profileFile)
    destination.set(work.map { it.dir("descriptor") })
}
val descriptorFile = resolveRuntimeDescriptor.flatMap { it.destination.file("descriptor.json") }

// ------------------------------------------------------------------------------------------------------------
// build-runtime: unpack the fetched archive, put the glue crate next to the turbovec crate, cargo build.
// ------------------------------------------------------------------------------------------------------------

val unpackSource = tasks.register<Sync>("unpackSource") {
    group = "cartridge blueprint steps"
    description = "Unpacks the verified turbovec archive and places the glue crate beside the turbovec crate."
    dependsOn("blueprintFetch")
    from(tarTree(resources.gzip(blueprint.sourceFile("turbovec-source", "$revision.tar.gz"))))
    from(glueCrate) {
        into("turbovec-$revision/turbovec-cartridge")
        exclude("target/**")
    }
    into(work.map { it.dir("src") })
}

val cargoTarget = work.map { it.dir("cargo-target") }
val runtimeLibrary = cargoTarget.map { it.file("release/libturbovec_cartridge.so") }
val indexBuilder = cargoTarget.map { it.file("release/build_index") }
val pinnedCargo = blueprint.target.map { it.toolchain.getValue("cargo") }

val buildRuntime = tasks.register<Exec>("buildRuntime") {
    group = "cartridge blueprint steps"
    description = "cargo build --release --locked: the ABI library with the resolved descriptor embedded, and build_index."
    dependsOn(unpackSource, resolveRuntimeDescriptor)
    val crate = work.map { it.dir("src/turbovec-$revision/turbovec-cartridge") }
    val descriptor = descriptorFile
    val targetDir = cargoTarget
    val pinned = pinnedCargo
    outputs.files(runtimeLibrary, indexBuilder)
    outputs.upToDateWhen { false }   // cargo decides what is stale
    doFirst {
        val found = ProcessBuilder("cargo", "--version").redirectErrorStream(true).start()
            .inputStream.bufferedReader().readText().trim()
        if (found.split(" ").getOrNull(1) != pinned.get()) {
            throw GradleException("The blueprint pins cargo ${pinned.get()}, this machine has: $found")
        }
        workingDir(crate.get().asFile)
        environment("CTG_DESCRIPTOR", descriptor.get().asFile.absolutePath)
        environment("CARGO_TARGET_DIR", targetDir.get().asFile.absolutePath)
        commandLine("cargo", "build", "--release", "--locked")
    }
}

// ------------------------------------------------------------------------------------------------------------
// build-index (kind quantize): the profile's corpus becomes the frozen index. Shape comes from the descriptor.
// ------------------------------------------------------------------------------------------------------------

val indexFile = work.map { it.file("index/index.tvim") }
val buildIndex = tasks.register<Exec>("buildIndex") {
    group = "cartridge blueprint steps"
    description = "build_index: the corpus input, quantized and packed into one frozen index file."
    dependsOn(buildRuntime)
    val corpus = blueprint.inputFile("corpus")
    val descriptor = descriptorFile
    val tool = indexBuilder
    val out = indexFile
    inputs.file(corpus)
    outputs.file(out)
    doFirst {
        @Suppress("UNCHECKED_CAST")
        val attributes = (JsonSlurper().parse(descriptor.get().asFile) as Map<String, Any?>)["attributes"] as Map<String, Any?>
        out.get().asFile.parentFile.mkdirs()
        commandLine(
            tool.get().asFile.absolutePath,
            corpus.get().asFile.absolutePath,
            attributes.getValue("embedding_dimensions").toString(),
            attributes.getValue("bit_width").toString(),
            out.get().asFile.absolutePath,
        )
    }
}

blueprint.product("native-runtime", buildRuntime.map { runtimeLibrary.get() })
blueprint.product("index", buildIndex.map { indexFile.get() })
