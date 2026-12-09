package sk.ainet.cartridge.blueprint

import org.gradle.testkit.runner.GradleRunner
import org.gradle.testkit.runner.TaskOutcome
import java.io.File
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** Real Gradle builds against the synthetic blueprint: the plugin as a blueprint module would apply it. */
class MaterializeFunctionalTest {

    private fun project(f: Fixture): File {
        val dir = f.blueprintDir
        File(dir, "settings.gradle.kts").writeText("""rootProject.name = "toy-blueprint"""" + "\n")
        File(dir, "build.gradle.kts").writeText(
            """
            plugins { id("sk.ainet.cartridge.blueprint") }

            // Stand-ins for the model-specific steps (export / compile / build-runtime) a real blueprint module has.
            val compileGraphs = tasks.register("compileGraphs") {
                val out = layout.buildDirectory.dir("graphs")
                outputs.dir(out)
                doLast {
                    out.get().asFile.mkdirs()
                    out.get().file("prefill.vmfb").asFile.writeBytes(byteArrayOf(1, 2, 3))
                    out.get().file("decode.vmfb").asFile.writeBytes(byteArrayOf(4, 5))
                }
            }
            val buildRuntime = tasks.register("buildRuntime") {
                val out = layout.buildDirectory.file("runtime/libtoy-ctg.so")
                outputs.file(out)
                doLast { out.get().asFile.apply { parentFile.mkdirs() }.writeBytes(byteArrayOf(0x7f, 0x45, 0x4c, 0x46)) }
            }

            // A flavor-scoped product: its task must run only when the profile selects the flavor.
            val bakeDe = tasks.register("bakeDe") {
                val out = layout.buildDirectory.file("de/extra.bin")
                outputs.file(out)
                doLast { out.get().asFile.apply { parentFile.mkdirs() }.writeBytes(byteArrayOf(9)) }
            }

            // A step that reads a declared input (a `train` step's dataset, ADR-018): the file comes from the profile.
            tasks.register("readCatalog") {
                val catalog = blueprint.inputFile("tool-catalog")
                inputs.file(catalog)
                doLast { println("catalog bytes: " + catalog.get().asFile.length()) }
            }
            tasks.register("readUndeclared") {
                val missing = blueprint.inputFile("no-such-input")
                doLast { println(missing.orNull) }
            }

            // A runtime that embeds its descriptor is built from the file the plugin resolves ahead of the pack.
            tasks.register("embedDescriptor") {
                val descriptor = blueprint.resolvedDescriptorFile
                val out = layout.buildDirectory.file("runtime/embedded.json")
                inputs.file(descriptor)
                outputs.file(out)
                doLast { descriptor.get().asFile.copyTo(out.get().asFile, overwrite = true) }
            }

            blueprint {
                providers.gradleProperty("compilerUsed").orNull?.let { toolUsed("compiler", it) }
                product("graphs", compileGraphs.map { layout.buildDirectory.dir("graphs").get() })
                product("runtime-so", buildRuntime.map { layout.buildDirectory.file("runtime/libtoy-ctg.so").get() })
                product("de-extra", bakeDe.map { layout.buildDirectory.file("de/extra.bin").get() }, flavor = "de")
            }
            """.trimIndent(),
        )
        return dir
    }

    private fun runner(dir: File, vararg args: String) =
        GradleRunner.create().withProjectDir(dir).withPluginClasspath().withArguments(*args, "--stacktrace")

    @Test
    fun `materializeCartridge runs the step tasks, fetches, packs and signs`() {
        val f = Fixture()
        val dir = project(f)
        val (privatePem, publicKey) = Fixture.keyPair()
        val keyFile = File(f.root, "signing-key.pem").apply { writeText(privatePem) }
        File(f.root, "signing-key.pub").writeText(Fixture.publicPem(publicKey))

        val result = runner(dir, "materializeCartridge", "-Pprofile=${f.profileFile.path}", "-PsigningKeyFile=${keyFile.path}").build()

        assertEquals(TaskOutcome.SUCCESS, result.task(":blueprintFetch")?.outcome)
        assertEquals(TaskOutcome.SUCCESS, result.task(":compileGraphs")?.outcome, "product providers must carry their task dependency")
        assertEquals(TaskOutcome.SUCCESS, result.task(":buildRuntime")?.outcome)
        assertEquals(TaskOutcome.SUCCESS, result.task(":materializeCartridge")?.outcome)
        assertFalse(result.output.contains("UNSIGNED"))

        val pack = File(dir, "build/cartridge/nlu-toy-iree-cpu-arm64")
        for (path in listOf("descriptor.json", "manifest.json", "artifacts/runtime/libtoy-ctg.so", "artifacts/model/prefill.vmfb",
            "artifacts/weights/model.bin", "artifacts/tokenizer/tokenizer.json", "artifacts/other/tool-catalog.json")) {
            assertTrue(File(pack, path).isFile, "missing $path")
        }
        assertContains(File(pack, "manifest.json").readText(), "\"signatures\"")
        // Left on disk on purpose: CI verifies this manifest with the spec's verify_manifest.py.
        println("PACK_DIR=${pack.path}")
        println("PUBLIC_KEY=${File(f.root, "signing-key.pub").path}")
    }

    @Test
    fun `a flavor's step tasks are scheduled only when the profile selects the flavor`() {
        val fOff = Fixture(withGermanFlavor = true)
        val off = runner(project(fOff), "materializeCartridge", "-Pprofile=${fOff.profileFile.path}").build()
        assertTrue(off.task(":bakeDe") == null, "unselected flavor: its task must not be in the graph")
        val fOn = Fixture(withGermanFlavor = true, selectFlavors = listOf("de"))
        val on = runner(project(fOn), "materializeCartridge", "-Pprofile=${fOn.profileFile.path}").build()
        assertEquals(TaskOutcome.SUCCESS, on.task(":bakeDe")!!.outcome)
    }

    @Test
    fun `a step task reads a declared input through the profile, and an undeclared name is an error`() {
        val f = Fixture()
        val dir = project(f)
        val ok = runner(dir, "readCatalog", "-Pprofile=${f.profileFile.path}").build()
        assertContains(ok.output, "catalog bytes: ${f.catalog.length()}")

        val bad = runner(dir, "readUndeclared", "-Pprofile=${f.profileFile.path}").buildAndFail()
        assertContains(bad.output, "declares no such input")
    }

    @Test
    fun `missing license acceptance fails the build before anything is fetched`() {
        val f = Fixture(accept = false)
        val dir = project(f)
        val result = runner(dir, "materializeCartridge", "-Pprofile=${f.profileFile.path}").buildAndFail()
        assertContains(result.output, "License acceptance required before anything is downloaded")
        assertContains(result.output, "Toy Terms of Use")
        assertFalse(File(dir, "build/blueprint/sources/weights").exists())
        assertFalse(File(dir, "build/cartridge").exists())
    }

    @Test
    fun `no profile is a clear error, and validate works without one`() {
        val f = Fixture()
        val dir = project(f)
        assertContains(runner(dir, "blueprintFetch").buildAndFail().output, "No materialization profile")
        assertContains(runner(dir, "blueprintValidate").build().output, "blueprint nlu-toy-iree@0.1.0: valid")
    }

    @Test
    fun `the descriptor resolved for the runtime is byte for byte the one in the pack`() {
        val f = Fixture(inputLicense = "proprietary")
        val dir = project(f)
        val first = runner(dir, "embedDescriptor", "-Pprofile=${f.profileFile.path}").build()
        assertEquals(TaskOutcome.SUCCESS, first.task(":blueprintResolveDescriptor")?.outcome)
        val ahead = File(dir, "build/blueprint/descriptor/descriptor.json")
        assertTrue(File(dir, "build/blueprint/descriptor/descriptor.canonical.json").isFile)

        runner(dir, "materializeCartridge", "-Pprofile=${f.profileFile.path}").build()
        assertEquals(File(dir, "build/cartridge/nlu-toy-iree-cpu-arm64/descriptor.json").readText(), ahead.readText())

        // Resolved again, unchanged: what was built from it stays up to date.
        val again = runner(dir, "embedDescriptor", "-Pprofile=${f.profileFile.path}").build()
        assertEquals(TaskOutcome.UP_TO_DATE, again.task(":embedDescriptor")?.outcome)

        assertContains(runner(dir, "blueprintResolveDescriptor").buildAndFail().output, "No materialization profile")
    }

    @Test
    fun `validate rejects a template the descriptor schema cannot accept`() {
        val f = Fixture()
        val dir = project(f)
        f.blueprintFile.writeText(f.blueprintFile.readText().replace("\"modality\":\"text\"", "\"modality\":\"vector\""))
        val result = runner(dir, "blueprintValidate").buildAndFail()
        assertContains(result.output, "descriptor_template")
        assertContains(result.output, "target 'cpu-arm64': /modality")
    }

    @Test
    fun `a reported tool version reaches the manifest, with a warning when it is not the pinned one`() {
        val f = Fixture()
        val dir = project(f)
        val result = runner(dir, "materializeCartridge", "-Pprofile=${f.profileFile.path}", "-PcompilerUsed=3.12.1").build()
        assertContains(result.output, "SUBSTITUTED TOOL: the blueprint pins compiler 3.11.0, this build used 3.12.1")
        assertContains(File(dir, "build/cartridge/nlu-toy-iree-cpu-arm64/manifest.json").readText(), "\"compiler\": \"3.12.1\"")

        val pinned = runner(dir, "materializeCartridge", "-Pprofile=${f.profileFile.path}", "-PcompilerUsed=3.11.0").build()
        assertFalse(pinned.output.contains("SUBSTITUTED TOOL"))
    }

    @Test
    fun `verifyCartridge accepts the pack of this build under its key, and refuses a changed pack or another key`() {
        val f = Fixture()
        val dir = project(f)
        val (privatePem, publicKey) = Fixture.keyPair()
        val keyFile = File(f.root, "signing-key.pem").apply { writeText(privatePem) }
        val trusted = File(f.root, "signing-key.pub").apply { writeText(Fixture.publicPem(publicKey)) }
        val other = File(f.root, "other.pub").apply { writeText(Fixture.publicPem(Fixture.keyPair().second)) }
        val common = arrayOf("-Pprofile=${f.profileFile.path}", "-PsigningKeyFile=${keyFile.path}")

        val ok = runner(dir, "verifyCartridge", *common, "-PtrustedKeys=test-key=${trusted.path}").build()
        assertEquals(TaskOutcome.SUCCESS, ok.task(":materializeCartridge")?.outcome, "without -PpackDir it verifies the pack it builds")
        assertContains(ok.output, "cartridge nlu-toy-iree-cpu-arm64@")
        assertContains(ok.output, "signed by test-key")

        assertContains(runner(dir, "verifyCartridge", *common).buildAndFail().output, "needs the keys to trust")
        val wrongKey = runner(dir, "verifyCartridge", *common, "-PtrustedKeys=test-key=${other.path}").buildAndFail()
        assertContains(wrongKey.output, "the signature by trusted key 'test-key' does not verify")

        // A pack from elsewhere: nothing is built, and one changed byte is found.
        val pack = File(dir, "build/cartridge/nlu-toy-iree-cpu-arm64")
        File(pack, "artifacts/weights/model.bin").appendBytes(byteArrayOf(0))
        val tampered = runner(dir, "verifyCartridge", "-PpackDir=${pack.path}", "-PtrustedKeys=test-key=${trusted.path}").buildAndFail()
        assertTrue(tampered.task(":materializeCartridge") == null)
        assertContains(tampered.output, "artifact 'artifacts/weights/model.bin' has another size than the manifest lists")
    }

    private fun withCheck(dir: File) =
        File(dir, "build.gradle.kts").let {
            it.writeText(it.readText().replaceFirst("plugins { id(", "plugins { base; id("))
        }

    @Test
    fun `check validates every example profile of the blueprint`() {
        val f = Fixture()
        val dir = project(f)
        withCheck(dir)
        File(dir, "profiles").mkdirs()
        f.profileFile.copyTo(File(dir, "profiles/example.device.json"))
        // A profile of the user's own is not an example: it is not checked, however broken.
        File(dir, "profiles/mine.json").writeText("{}")

        val result = runner(dir, "check").build()

        assertEquals(TaskOutcome.SUCCESS, result.task(":blueprintValidateExamples")?.outcome)
        assertContains(result.output, "profile example.device.json: valid")
        assertFalse(result.output.contains("mine.json"))
    }

    @Test
    fun `check fails and names every example profile that does not fit`() {
        val f = Fixture()
        val dir = project(f)
        withCheck(dir)
        File(dir, "profiles").mkdirs()
        val good = f.profileFile.readText()
        File(dir, "profiles/example.good.json").writeText(good)
        // No header: what the two stale example profiles of this repository looked like.
        File(dir, "profiles/example.no-header.json").writeText(
            good.replaceFirst(Regex("\"spec_version\"\\s*:\\s*\"[^\"]*\"\\s*,"), "")
                .replaceFirst(Regex("\"kind\"\\s*:\\s*\"[^\"]*\"\\s*,"), ""),
        )
        // Written for another version of the blueprint.
        File(dir, "profiles/example.old-version.json").writeText(good.replaceFirst("\"0.1.0\"", "\"0.0.9\""))

        val result = runner(dir, "check").buildAndFail()

        assertContains(result.output, "Example profiles of blueprint nlu-toy-iree@0.1.0 are not valid")
        assertContains(result.output, "example.no-header.json")
        assertContains(result.output, "missing required properties")
        assertContains(result.output, "example.old-version.json")
        assertFalse(result.output.contains("- example.good.json"))
    }

    @Test
    fun `without a key the build succeeds and warns loudly that the manifest is unsigned`() {
        val f = Fixture()
        val dir = project(f)
        val result = runner(dir, "materializeCartridge", "-Pprofile=${f.profileFile.path}").build()
        assertContains(result.output, "UNSIGNED")
    }
}
