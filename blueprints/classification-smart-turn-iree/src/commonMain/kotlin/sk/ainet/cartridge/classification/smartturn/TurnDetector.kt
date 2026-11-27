package sk.ainet.cartridge.classification.smartturn

/**
 * Runs the cartridge's one compiled function: a log-mel `[1, 80, 800]` in, the two logits `[1, 2]` out. The
 * platform binding implements it over the IREE runtime; tests implement it over a fixture.
 */
public interface ModuleRunner : AutoCloseable {
    public fun run(mel: FloatArray): FloatArray
}

/**
 * A materialized pack, ready to score audio: 16 kHz mono PCM in, the probability that the speaker has finished
 * their turn out. It returns the signal only; when to ask and what to do with the answer is the host's.
 *
 * Give it the audio of the current turn up to now. Only the last 8 seconds are used. One call runs the whole
 * model once; a host typically calls it when its voice activity detector reports a pause.
 */
public class TurnDetector(pack: PackDir, private val runner: ModuleRunner) : AutoCloseable {
    init {
        pack.requireCompatible()
    }

    /** The raw logits in label order ([TurnLogits.labels]) for [pcm]: 16 kHz mono samples in [-1, 1]. */
    public fun logits(pcm: FloatArray): FloatArray {
        require(pcm.isNotEmpty()) { "no audio to score" }
        val out = runner.run(TurnFrontend.features(pcm))
        check(out.size == TurnLogits.labels.size) { "the module returned ${out.size} logits for ${TurnLogits.labels.size} labels" }
        return out
    }

    /** The probability, in [0, 1], that the turn in [pcm] is complete. */
    public fun probabilityComplete(pcm: FloatArray): Float = TurnLogits.probabilityComplete(logits(pcm))

    override fun close(): Unit = runner.close()
}
