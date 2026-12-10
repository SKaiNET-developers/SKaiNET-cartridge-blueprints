import groovy.json.JsonSlurper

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

// The descriptor materializeCartridge will write, for the runtime to embed: the plugin's blueprintResolveDescriptor.
val descriptorFile = blueprint.resolvedDescriptorFile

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
    dependsOn(unpackSource, descriptorFile)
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
// What provenance records for cargo is what this machine ran. buildRuntime refuses any other version than the pinned
// one, so the two agree; the report keeps that true if the refusal is ever relaxed.
blueprint.toolUsed(
    "cargo",
    providers.exec { commandLine("cargo", "--version") }.standardOutput.asText.map { out -> out.trim().split(" ").getOrNull(1) ?: out.trim() },
)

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
