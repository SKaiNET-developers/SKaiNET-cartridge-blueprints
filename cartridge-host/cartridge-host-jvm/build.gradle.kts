// A host for cartridge packs on the JVM: verify (cartridge-pack), load the runtime library, call it through the
// Cartridge Runtime ABI. The calls go through java.lang.foreign, which is final since Java 22: no JNI, no C to compile.
plugins {
    alias(libs.plugins.kotlinJvm)
    alias(libs.plugins.vanniktech.mavenPublish)
}

group = "sk.ainet.cartridge"
version = providers.gradleProperty("VERSION_NAME").get()

dependencies {
    // In the API: PackException, PackVerifier.parsePublicKey, and the descriptor as JsonObject.
    api(project(":cartridge-pack"))

    testImplementation(kotlin("test"))
}

// Compiled on JDK 25 (the JDK of this repository's CI) to Java 22 bytecode, the first version with java.lang.foreign.
kotlin {
    jvmToolchain(25)
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_22)
        freeCompilerArgs.add("-Xjdk-release=22")
    }
}

tasks.withType<JavaCompile>().configureEach {
    options.release.set(22)
}

// The tests call a cartridge written for them: src/test/c/stub_cartridge.c, compiled here with the machine's C
// compiler. It implements all 16 ABI functions, batch and streaming. Without a C compiler the tests are skipped.
val stubDescriptor = layout.projectDirectory.file("src/test/resources/stub/descriptor.json")
val stubSource = layout.projectDirectory.file("src/test/c/stub_cartridge.c")
val abiHeaderDir = layout.projectDirectory.dir("../../runtimes/lfm2-torq/native/include")
val stubDir = layout.buildDirectory.dir("stub")
val cc = providers.environmentVariable("CC").orElse("cc")
val haveCc = providers.provider {
    try {
        ProcessBuilder(cc.get(), "--version").redirectErrorStream(true).start().let { it.inputStream.readAllBytes(); it.waitFor() == 0 }
    } catch (e: java.io.IOException) {
        false
    }
}

val compileStub = tasks.register("compileStubCartridge") {
    description = "Compiles the test cartridge: libstub.so, and libstub_abi7.so which reports another ABI major version."
    inputs.files(stubDescriptor, stubSource)
    inputs.dir(abiHeaderDir)
    outputs.dir(stubDir)
    onlyIf("a C compiler is on the PATH") { haveCc.get() }
    val compiler = cc
    val header = abiHeaderDir.asFile
    val source = stubSource.asFile
    val descriptor = stubDescriptor.asFile
    val outDir = stubDir
    doLast {
        val dir = outDir.get().asFile.apply { mkdirs() }
        // The descriptor the library embeds, as a C array: the bytes of the test's descriptor.json.
        File(dir, "stub_descriptor.h").writeText(
            "static const char STUB_DESCRIPTOR[] = {" + descriptor.readBytes().joinToString(",") { it.toString() } + ",0};\n",
        )
        for ((name, define) in listOf("libstub.so" to "-DSTUB_ABI_MAJOR=0", "libstub_abi7.so" to "-DSTUB_ABI_MAJOR=7")) {
            val command = listOf(
                compiler.get(), "-shared", "-fPIC", "-O1", "-Wall", "-Wextra", "-Werror", "-fvisibility=hidden", define,
                "-I", header.absolutePath, "-I", dir.absolutePath, source.absolutePath, "-o", File(dir, name).absolutePath,
            )
            val process = ProcessBuilder(command).redirectErrorStream(true).start()
            val output = process.inputStream.readAllBytes().decodeToString()
            if (process.waitFor() != 0) throw GradleException("The test cartridge did not compile:\n$output")
        }
    }
}

tasks.test {
    useJUnitPlatform()
    dependsOn(compileStub)
    onlyIf("a C compiler is on the PATH") { haveCc.get() }
    jvmArgs("--enable-native-access=ALL-UNNAMED")
    systemProperty("stub.dir", stubDir.get().asFile.absolutePath)
    systemProperty("stub.descriptor", stubDescriptor.asFile.absolutePath)
}
