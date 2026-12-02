package sk.ainet.cartridge.blueprint.gradle

import org.gradle.api.DefaultTask
import org.gradle.api.GradleException
import org.gradle.api.file.RegularFileProperty
import org.gradle.api.provider.ListProperty
import org.gradle.api.provider.Property
import org.gradle.api.tasks.CacheableTask
import org.gradle.api.tasks.Input
import org.gradle.api.tasks.InputFile
import org.gradle.api.tasks.Optional
import org.gradle.api.tasks.OutputFile
import org.gradle.api.tasks.PathSensitive
import org.gradle.api.tasks.PathSensitivity
import org.gradle.api.tasks.TaskAction
import org.gradle.process.ExecOperations
import org.gradle.work.DisableCachingByDefault
import sk.ainet.cartridge.blueprint.steps.Conv1dIm2colRewrite
import sk.ainet.cartridge.blueprint.steps.CrossKvCacheRewrite
import sk.ainet.cartridge.blueprint.steps.HostGatherRewrite
import sk.ainet.cartridge.blueprint.steps.Int8MatmulRewrite
import sk.ainet.cartridge.blueprint.steps.Int8ParametersRewrite
import sk.ainet.cartridge.blueprint.steps.Int8WeightsRewrite
import sk.ainet.cartridge.blueprint.steps.TorqBf16Retype
import sk.ainet.cartridge.blueprint.steps.TorqBf16Rewrite
import sk.ainet.cartridge.blueprint.steps.TorqTosaRewrite
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.file.Files
import javax.inject.Inject

/**
 * Reusable building blocks for the model-specific steps of a blueprint (`convert`, `compile`). A blueprint module
 * registers and wires them; the plugin's own tasks (`blueprintFetch`, `materializeCartridge`) stay model-agnostic.
 */

/** `convert`: replaces the token-embedding gather of an exported StableHLO module with a `%emb` argument. */
@CacheableTask
abstract class HostGatherTask : DefaultTask() {
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE) abstract val input: RegularFileProperty
    @get:OutputFile abstract val output: RegularFileProperty

    @TaskAction
    fun run() = materializing {
        val result = HostGatherRewrite.rewrite(input.get().asFile.readText())
        output.get().asFile.apply { parentFile.mkdirs() }.writeText(result.mlir)
        logger.lifecycle("host-gather: @${result.function} takes %emb : ${result.embeddingType} (was a gather from ${result.table})")
    }
}

/** `convert`: rewrites the 1-D convolutions of an exported StableHLO module as im2col + matmul. */
@CacheableTask
abstract class Conv1dIm2colTask : DefaultTask() {
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE) abstract val input: RegularFileProperty
    @get:OutputFile abstract val output: RegularFileProperty

    @TaskAction
    fun run() = materializing {
        val result = Conv1dIm2colRewrite.rewrite(input.get().asFile.readText())
        output.get().asFile.apply { parentFile.mkdirs() }.writeText(result.mlir)
        logger.lifecycle("conv1d-im2col: ${result.rewritten} convolution(s) as im2col + matmul in ${output.get().asFile.name}")
    }
}

/**
 * `convert`: weight-only int8 for the large matrices of an exported StableHLO module (per-row scales, dequantized in
 * the graph). Compile the output with [Int8WeightsRewrite.COMPILE_FLAGS]. With [activations], the weight matmuls then
 * become int8 × int8 ([Int8MatmulRewrite]); compile that with [Int8MatmulRewrite.COMPILE_FLAGS] instead.
 */
@CacheableTask
abstract class Int8WeightsTask : DefaultTask() {
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE) abstract val input: RegularFileProperty
    @get:Input @get:Optional abstract val activations: Property<Boolean>
    @get:OutputFile abstract val output: RegularFileProperty

    @TaskAction
    fun run() = materializing {
        val out = output.get().asFile.apply { parentFile.mkdirs() }
        val w8a8 = activations.getOrElse(false)
        val weights = if (w8a8) File(out.path + ".weights") else out
        val result = input.get().asFile.bufferedReader().use { r -> weights.bufferedWriter().use { w -> Int8WeightsRewrite.rewrite(r, w) } }
        logger.lifecycle("int8-weights: ${result.rewritten} matrices as int8 in ${out.name}, ${result.bytesSaved / 1_000_000} MB fewer weight bytes")
        if (w8a8) {
            val m = weights.bufferedReader().use { r -> out.bufferedWriter().use { w -> Int8MatmulRewrite.rewrite(r, w) } }
            weights.delete()
            logger.lifecycle("int8-matmul: ${m.matmuls} weight matmuls as int8 x int8 in ${out.name}")
        }
    }
}

/**
 * `convert`: weight-only int8 for the large bf16 parameter matrices of an exported module and its safetensors file
 * (per-row scales, dequantized in the graph). Compile the output with [Int8ParametersRewrite.COMPILE_FLAGS].
 */
@CacheableTask
abstract class Int8ParametersTask : DefaultTask() {
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE) abstract val mlir: RegularFileProperty
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE) abstract val safetensors: RegularFileProperty
    @get:OutputFile abstract val mlirOutput: RegularFileProperty
    @get:OutputFile abstract val safetensorsOutput: RegularFileProperty

    @TaskAction
    fun run() = materializing {
        val result = Int8ParametersRewrite.rewrite(mlir.get().asFile.readText())
        mlirOutput.get().asFile.apply { parentFile.mkdirs() }.writeText(result.mlir)
        val input = safetensors.get().asFile
        val bytes = Int8ParametersRewrite.rewriteSafetensors(input, safetensorsOutput.get().asFile, result.matrices)
        logger.lifecycle("int8-parameters: ${result.matrices.size} matrices as int8, parameters ${input.length() / 1_000_000} -> ${bytes / 1_000_000} MB")
    }
}

/**
 * `convert`: the whole graph in bf16 for the Synaptics Torq NPU (see [TorqBf16Rewrite]). Compile the output with
 * `backend = "torq"`, which adds [TorqBf16Rewrite.COMPILE_FLAGS].
 */
@CacheableTask
abstract class TorqBf16Task : DefaultTask() {
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE) abstract val input: RegularFileProperty
    @get:OutputFile abstract val output: RegularFileProperty

    @TaskAction
    fun run() = materializing {
        val result = TorqBf16Rewrite.rewrite(input.get().asFile.readText())
        output.get().asFile.apply { parentFile.mkdirs() }.writeText(result.mlir)
        logger.lifecycle(
            "torq-bf16: ${result.weightMatmuls} weight matmuls and ${result.sumsAsMatmuls} sums as bf16 matmuls, " +
                "${result.barriers} barriers in ${output.get().asFile.name}",
        )
    }
}

/**
 * `convert`: StableHLO with folded block-quant matmuls → the same module in bf16 throughout ([TorqBf16Retype]), for
 * [IreeCompileTask] `backend = "torq-stablehlo"`.
 */
@CacheableTask
abstract class TorqBf16RetypeTask : DefaultTask() {
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE) abstract val input: RegularFileProperty
    @get:OutputFile abstract val output: RegularFileProperty

    @TaskAction
    fun run() = materializing {
        val out = output.get().asFile.apply { parentFile.mkdirs() }
        val result = input.get().asFile.bufferedReader().use { r -> out.bufferedWriter().use { w -> TorqBf16Retype.retype(r, w) } }
        logger.lifecycle("torq-bf16-retype: ${result.retypedLines} of ${result.lines} lines to bf16, ${result.infinities} infinities in ${out.name}")
    }
}

/**
 * `convert`: StableHLO → TOSA for the Torq NPU's single-dispatch route ([TorqTosaRewrite]): the divide pre-pass, then
 * StableHLO's own TOSA legalization (`stablehlo-opt` in [image], the `stablehlo-tosa` toolchain image), then the
 * translation of what it leaves. Compile the output with `backend = "torq-tosa"`.
 */
@CacheableTask
abstract class TorqTosaTask @Inject constructor(exec: ExecOperations) : IreeToolsTask(exec) {
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE) abstract val input: RegularFileProperty
    @get:OutputFile abstract val output: RegularFileProperty

    @TaskAction
    fun run() = materializing {
        val out = output.get().asFile.apply { parentFile.mkdirs() }
        val prep = File(out.parentFile, ".${out.nameWithoutExtension}.prep.mlir")
        val raw = File(out.parentFile, ".${out.nameWithoutExtension}.legalized.mlir")
        val (prepared, divides) = TorqTosaRewrite.prepareDivides(input.get().asFile.readText())
        prep.writeText(prepared)
        runInContainer(prep, raw, entrypoint = "stablehlo-opt") { i, o -> listOf(i) + TorqTosaRewrite.LEGALIZE_ARGS + listOf("-o", o) }
        val r = TorqTosaRewrite.finish(raw.readText())
        out.writeText(r.mlir)
        prep.delete(); raw.delete()
        logger.lifecycle(
            "torq-tosa: $divides divides by a broadcast rewritten; ${r.broadcasts} broadcasts (${r.tiled} tiled), " +
                "${r.weightMatmuls} weight and ${r.batchedMatmuls} batched matmuls, ${r.roots} roots translated in ${out.name}",
        )
    }
}

/**
 * `convert` for targets with `params.cross_kv_cache = "true"`: the prefill takes the cross-attention K/V instead of the
 * memory, and the encoder module gets one matmul that computes them for a window of adapter rows ([CrossKvCacheRewrite]).
 */
@CacheableTask
abstract class CrossKvCacheTask : DefaultTask() {
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE) abstract val prefill: RegularFileProperty
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE) abstract val adapter: RegularFileProperty
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE) abstract val encoder: RegularFileProperty
    @get:OutputFile abstract val prefillOutput: RegularFileProperty
    @get:OutputFile abstract val encoderOutput: RegularFileProperty

    @TaskAction
    fun run() = materializing {
        val r = CrossKvCacheRewrite.rewrite(
            prefill.get().asFile, adapter.get().asFile, encoder.get().asFile, prefillOutput.get().asFile, encoderOutput.get().asFile,
        )
        logger.lifecycle(
            "cross-kv: ${r.coneOps} ops and ${r.outputs} K/V outputs moved from prefill (${r.memoryRows} memory rows) " +
                "to one matmul in the encoder module (@${r.function}, ${r.windowRows} rows)",
        )
    }
}

/**
 * Runs one IREE tools command (StableHLO → IREE) in the pinned container image. Input and output directories are
 * mounted separately, the input read-only; the container runs as the invoking user so outputs are not root-owned.
 */
@DisableCachingByDefault(because = "Runs an external container")
abstract class IreeToolsTask @Inject constructor(private val exec: ExecOperations) : DefaultTask() {
    /** Container image of the IREE tools compiler, from the blueprint's `toolchain`. */
    @get:Input abstract val image: Property<String>
    @get:Input @get:Optional abstract val containerRuntime: Property<String>

    protected fun runInContainer(input: File, output: File, entrypoint: String?, args: (inPath: String, outPath: String) -> List<String>) {
        output.parentFile.mkdirs()
        val runtime = containerRuntime.getOrElse("docker")
        val cmd = mutableListOf(runtime, "run", "--rm")
        uid()?.let { cmd += listOf("--user", it) }
        cmd += listOf("-v", "${input.parentFile.absolutePath}:/in:ro", "-v", "${output.parentFile.absolutePath}:/out", "-w", "/out")
        entrypoint?.let { cmd += listOf("--entrypoint", it) }
        cmd += image.get()
        cmd += args("/in/${input.name}", "/out/${output.name}")
        val log = ByteArrayOutputStream()
        val result = exec.exec {
            commandLine(cmd)
            standardOutput = log
            errorOutput = log
            isIgnoreExitValue = true
        }
        val text = log.toString()
        if (result.exitValue != 0 || !output.isFile) {
            throw GradleException(
                "IREE tools failed (exit ${result.exitValue}) — ${cmd.joinToString(" ")}\n${text.lines().takeLast(30).joinToString("\n")}\n" +
                    "The image '${image.get()}' comes from IREE tools (StableHLO → IREE). Without it, run the equivalent " +
                    "plain IREE command shown in this blueprint's README.",
            )
        }
        logger.info(text)
        logger.lifecycle("${name}: ${output.name} (${output.length() / 1024} KiB)")
    }

    private fun uid(): String? = runCatching {
        Files.getAttribute(File(System.getProperty("user.home")).toPath(), "unix:uid").toString()
    }.getOrNull()
}

/**
 * `compile`: StableHLO module → `.vmfb`.
 * `backend = "vulkan"` ⇒ `iree-compile --iree-hal-target-backends=vulkan-spirv --iree-vulkan-target=<target>`;
 * `backend = "cpu"` ⇒ `iree-compile --iree-hal-target-backends=llvm-cpu` for `target` = `host` | `arm32` | `arm64`;
 * `backend = "torq"` ⇒ the Torq-fork image's `compile-torq` for `target` = the Torq hardware (`SL2610`), with
 * [TorqBf16Rewrite.COMPILE_FLAGS] — for modules from [TorqBf16Task];
 * `backend = "torq-tosa"` ⇒ the same with `--input tosa-torq` and [TorqTosaRewrite.COMPILE_FLAGS] — for TOSA modules
 * from [TorqTosaTask], one dispatch per function;
 * `backend = "torq-stablehlo"` ⇒ the same with `--input stablehlo-torq` and no extra flags — for bf16 modules from
 * [TorqBf16RetypeTask], whose folded block-quant matmuls Torq lowers to its mixed-quant kernel.
 */
@DisableCachingByDefault(because = "Runs an external container")
abstract class IreeCompileTask @Inject constructor(exec: ExecOperations) : IreeToolsTask(exec) {
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE) abstract val input: RegularFileProperty
    @get:OutputFile abstract val output: RegularFileProperty
    @get:Input abstract val backend: Property<String>
    @get:Input abstract val target: Property<String>
    @get:Input @get:Optional abstract val extraArgs: ListProperty<String>
    /**
     * When set, the module's constant weights are left OUT of the `.vmfb` and referenced as parameters under this
     * scope (`--iree-opt-export-parameters=<scope>=…`) — the archive itself comes from [IreeExportParametersTask].
     * The compile then runs `iree-compile` directly with the flags the image's `compile-vulkan` / `compile-cpu`
     * wrappers use, since the wrappers do not pass the flag through.
     */
    @get:Input @get:Optional abstract val parameterScope: Property<String>

    @TaskAction
    fun run() {
        val be = backend.get()
        if (be !in listOf("vulkan", "cpu", "torq", "torq-tosa", "torq-stablehlo")) {
            throw GradleException("IreeCompileTask.backend must be 'vulkan', 'cpu', 'torq', 'torq-tosa' or 'torq-stablehlo', got '$be'")
        }
        val scope = parameterScope.orNull
        if (be.startsWith("torq")) {
            if (scope != null) throw GradleException("IreeCompileTask: backend = $be does not take a parameter archive")
            runInContainer(input.get().asFile, output.get().asFile, entrypoint = null) { i, o ->
                val (input, flags) = when (be) {
                    "torq" -> listOf<String>() to TorqBf16Rewrite.COMPILE_FLAGS
                    "torq-tosa" -> listOf("--input", "tosa-torq") to TorqTosaRewrite.COMPILE_FLAGS
                    else -> listOf("--input", "stablehlo-torq") to emptyList()
                }
                listOf("compile-torq", i, "--out", o, "--target", target.get()) + input + listOf("--") + flags + extraArgs.getOrElse(emptyList())
            }
            return
        }
        if (scope == null) {
            runInContainer(input.get().asFile, output.get().asFile, entrypoint = null) { i, o ->
                listOf(if (be == "vulkan") "compile-vulkan" else "compile-cpu", i, "--out", o, "--target", target.get()) + extraArgs.getOrElse(emptyList())
            }
            return
        }
        // Same flags as the image's wrappers (skainet/iree-compiler entrypoint.sh), plus the parameter export; the
        // archive path is a scratch file — the real archive is produced once by IreeExportParametersTask.
        val backendFlags: String = when (be) {
            "vulkan" -> "--iree-hal-target-backends=vulkan-spirv --iree-vulkan-target=${target.get()}"
            else -> when (target.get()) {
                "host" -> "--iree-hal-target-backends=llvm-cpu"
                "arm32" -> cpuFlags("armv7a-linux-androideabi29", "cortex-a55", "+neon", "--iree-llvmcpu-stack-allocation-limit=1048576")
                "arm64" -> cpuFlags("aarch64-linux-android29", "cortex-a76", "+v8.2a,+dotprod", "")
                // Linux aarch64 boards (SL26xx, Cortex-A55): embedded ELF, no system linker; used with the
                // Torq-fork compiler image (params.toolchain = iree-tools-torq), whose runtime is on the board.
                "linux-arm64" -> "--iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-triple=aarch64-unknown-linux-gnu " +
                    "--iree-llvmcpu-target-cpu=cortex-a55 --iree-llvmcpu-target-cpu-features=+v8.2a,+neon,+dotprod"
                else -> throw GradleException("IreeCompileTask.target must be host|arm32|arm64|linux-arm64 for backend=cpu, got '${target.get()}'")
            }
        }
        runInContainer(input.get().asFile, output.get().asFile, entrypoint = null) { i, o ->
            val extra = extraArgs.getOrElse(emptyList()).joinToString(" ")
            listOf("shell", "-c", "set -e; iree-compile $i $backendFlags --iree-opt-export-parameters=$scope=/out/.${output.get().asFile.nameWithoutExtension}.scratch.irpa $extra -o $o")
        }
    }

    private fun cpuFlags(triple: String, cpu: String, features: String, more: String): String {
        // The clang wrapper the image's compile-cpu creates on the fly: IREE calls the system linker without --target.
        // Written next to the output (mounted at /out) so the container can execute it.
        val wrapper = File(output.get().asFile.parentFile.apply { mkdirs() }, ".linker-$triple.sh")
        wrapper.writeText("#!/bin/sh\nexec clang --target=$triple -fuse-ld=lld \"$@\"\n")
        wrapper.setExecutable(true)
        return "--iree-hal-target-backends=llvm-cpu --iree-llvmcpu-link-embedded=false --iree-llvmcpu-link-static=false " +
            "--iree-llvmcpu-system-linker-path=/out/${wrapper.name} --iree-llvmcpu-target-triple=$triple --iree-llvmcpu-target-cpu=$cpu " +
            "--iree-llvmcpu-target-cpu-features=$features $more"
    }
}

/** `convert`: external parameters (safetensors) → IREE parameter archive (`iree-convert-parameters`). */
@DisableCachingByDefault(because = "Runs an external container")
abstract class IreeConvertParametersTask @Inject constructor(exec: ExecOperations) : IreeToolsTask(exec) {
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE) abstract val input: RegularFileProperty
    @get:OutputFile abstract val output: RegularFileProperty
    /** Parameter scope the exported module refers to (`#stablehlo… dense_resource<scope::name>`); `model` by convention. */
    @get:Input abstract val scope: Property<String>

    @TaskAction
    fun run() {
        runInContainer(input.get().asFile, output.get().asFile, entrypoint = "iree-convert-parameters") { i, o ->
            listOf("--parameters=${scope.get()}=$i", "--output=$o")
        }
    }
}

/**
 * `convert`: the weights an exported StableHLO module carries as constants → an IREE parameter archive
 * (`iree-compile --iree-opt-export-parameters=<scope>=<out>`). The archive does not depend on the HAL target, so
 * it is produced once (with a host CPU compile whose `.vmfb` is discarded) and shared by every target and by
 * every graph exported from the same weights — graphs that share weights produce byte-identical archives.
 * The modules compiled for the device then reference the archive by [scope] instead of embedding the weights.
 */
@DisableCachingByDefault(because = "Runs an external container")
abstract class IreeExportParametersTask @Inject constructor(exec: ExecOperations) : IreeToolsTask(exec) {
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE) abstract val input: RegularFileProperty
    @get:OutputFile abstract val output: RegularFileProperty
    /** Parameter scope the archive is written under; `model` by convention. */
    @get:Input abstract val scope: Property<String>

    @TaskAction
    fun run() {
        runInContainer(input.get().asFile, output.get().asFile, entrypoint = null) { i, o ->
            listOf("compile", "--", i, "--iree-hal-target-backends=llvm-cpu", "--iree-opt-export-parameters=${scope.get()}=$o", "-o", "/out/.${output.get().asFile.nameWithoutExtension}-host.vmfb")
        }
    }
}

