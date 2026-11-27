package sk.ainet.cartridge.classification.smartturn

import kotlin.math.exp

/**
 * Reading of the module's output. The module returns two raw logits in label order (`classification/v1`):
 * index 0 is [INCOMPLETE], index 1 is [COMPLETE]. It makes no decision; what a probability means for the
 * conversation is the host's.
 */
public object TurnLogits {
    public const val INCOMPLETE: String = "incomplete"
    public const val COMPLETE: String = "complete"

    /** The labels in output order: what `artifacts/other/label-set.json` holds. */
    public val labels: List<String> = listOf(INCOMPLETE, COMPLETE)

    /** Softmax probability of [COMPLETE] at temperature 1: `sigmoid(complete − incomplete)`. */
    public fun probabilityComplete(logits: FloatArray): Float {
        require(logits.size == 2) { "expected 2 logits (incomplete, complete), got ${logits.size}" }
        return (1.0 / (1.0 + exp(-(logits[1] - logits[0]).toDouble()))).toFloat()
    }
}
