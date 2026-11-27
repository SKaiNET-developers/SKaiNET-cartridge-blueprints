package sk.ainet.cartridge.classification.smartturn

import kotlinx.io.buffered
import kotlinx.io.files.Path
import kotlinx.io.files.SystemFileSystem
import kotlinx.io.readString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

/**
 * A materialized smart-turn cartridge on disk (cartridge spec, ADR-012): `descriptor.json`, `manifest.json` and
 * `artifacts/<role>/…` as `materializeCartridge` wrote them. Locates things only — verifying the manifest before
 * load is the host's job, per the spec's threat model.
 */
public class PackDir(public val root: Path) {
    public constructor(root: String) : this(Path(root))

    init {
        require(SystemFileSystem.exists(Path(root, "descriptor.json"))) { "not a cartridge pack_dir (no descriptor.json): $root" }
    }

    public val descriptor: JsonObject by lazy { Json.parseToJsonElement(readText(Path(root, "descriptor.json"))).jsonObject }

    public val id: String get() = descriptor.getValue("id").jsonPrimitive.content

    /** `true` when the descriptor's target names an accelerator — the cartridge was built for a GPU. */
    public val targetsAccelerator: Boolean get() = descriptor["target"]?.jsonObject?.containsKey("accelerator") == true

    private val attributes: JsonObject get() = descriptor.getValue("attributes").jsonObject

    /** The compiled model, weights inside: one function, `mel[1, 80, 800] -> logits[1, 2]`. */
    public val module: Path get() = file("artifacts/model/smart-turn.vmfb")

    /** The function to call in [module]. */
    public val function: String get() = attributes["runtime_hint"]?.jsonObject?.get("function")?.jsonPrimitive?.content ?: "classify"

    /** The labels in output order (`artifacts/other/label-set.json`). */
    public val labels: List<String> by lazy {
        Json.parseToJsonElement(readText(file(LABEL_SET))).jsonObject.getValue("labels").jsonArray.map { it.jsonPrimitive.content }
    }

    /**
     * Fails unless the pack was built for the front end this library computes ([TurnFrontend]) and the labels it
     * reads ([TurnLogits]). A pack with another window or feature layout would run and return wrong numbers.
     */
    public fun requireCompatible() {
        val frontend = attributes.getValue("frontend").jsonObject
        fun expect(name: String, expected: Int) {
            val actual = frontend.getValue(name).jsonPrimitive.int
            require(actual == expected) { "pack $id was built for $name = $actual; this library computes $expected" }
        }
        expect("sample_rate_hz", TurnWindow.SAMPLE_RATE_HZ)
        expect("window_seconds", TurnWindow.SECONDS)
        expect("n_mels", TurnWindow.MEL_BINS)
        expect("frames", TurnWindow.MEL_FRAMES)
        require(labels == TurnLogits.labels) { "pack $id has labels $labels; this library reads ${TurnLogits.labels}" }
    }

    private fun file(relative: String): Path = Path(root, relative).also {
        require(SystemFileSystem.exists(it)) { "pack_dir ${root.name} is missing $relative" }
    }

    public companion object {
        /** Where `classification/v1` puts the label set in a pack. */
        public const val LABEL_SET: String = "artifacts/other/label-set.json"

        private fun readText(path: Path): String = SystemFileSystem.source(path).buffered().use { it.readString() }
    }
}
