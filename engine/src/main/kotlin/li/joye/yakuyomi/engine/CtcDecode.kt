package li.joye.yakuyomi.engine

/**
 * Greedy CTC decode, split out of [Ocr] so it is testable without a model.
 *
 * The index-to-character mapping is the one part of OCR that fails silently: a dictionary that does
 * not match the model's vocabulary produces plausible-looking wrong text rather than an error. It
 * was an instance method, which made it untestable, because constructing [Ocr] opens an ONNX
 * session. It is a pure function of the logits and the dictionary, so it lives here instead.
 *
 * [onWarn] exists so the caller can log while the decoder itself stays free of `android.util.Log`,
 * which would otherwise make this untestable off-device.
 */
internal object CtcDecode {

    private const val BLANK = 0
    private const val SPACE_TOKEN = "<SP>"

    /**
     * Decodes [arr] laid out as [t] timesteps of [d] classes.
     *
     * Class 0 is the CTC blank and is never emitted. A run of the same class collapses to one
     * character; a run split by a blank re-emits. The returned probability is the mean per-character
     * probability (log-softmax of the logits, or the normalised value itself when the graph already
     * ends in softmax), so it is comparable across lines of the same model.
     */
    fun greedy(
        arr: FloatArray,
        t: Int,
        d: Int,
        dictionary: List<String>,
        onWarn: (String) -> Unit = {},
    ): Pair<String, Float> {
        if (dictionary.isEmpty() || t <= 0 || d <= 0) return "" to 0f
        if (arr.size < t * d) return "" to 0f
        if (d != dictionary.size) onWarn("CTC dict size mismatch: logits d=$d vs dict ${dictionary.size}")
        val dictSize = dictionary.size
        val sb = StringBuilder()
        var last = BLANK
        var logpSum = 0.0
        var nChars = 0
        for (ti in 0 until t) {
            val base = ti * d
            if (base + d > arr.size) break
            var best = 0
            var bestV = arr[base]
            var rowSum = arr[base]
            var rowMin = arr[base]
            for (c in 1 until d) {
                val v = arr[base + c]
                rowSum += v
                if (v < rowMin) rowMin = v
                if (v > bestV) {
                    bestV = v
                    best = c
                }
            }
            if (best != last && best != BLANK) {
                if (best >= dictSize) {
                    onWarn("CTC best id $best out of dict bounds $dictSize, skipping")
                } else {
                    val ch = dictionary[best]
                    sb.append(if (ch == SPACE_TOKEN) " " else ch)
                    logpSum += logProbability(arr, base, d, bestV, rowMin, rowSum)
                    nChars++
                }
            }
            last = best
        }
        val prob = if (nChars > 0) Math.exp(logpSum / nChars).toFloat().coerceIn(0f, 1f) else 0f
        return sb.toString() to prob
    }

    /**
     * Log-probability of the winning class at one timestep.
     *
     * A session's output is either raw logits or, when the exported graph ends in softmax,
     * already-normalised probabilities - the bundled int8 model emits logits, PP-OCRv5 emits
     * probabilities. The two need opposite treatment, and getting it wrong fails silently:
     * a log-softmax over a probability row shrinks every confidence to roughly 1/d, so the
     * caller's minProb filter discards every line and OCR appears to read nothing at all.
     * The convention is recognised from the row itself - non-negative, at most 1, summing
     * to 1 - not from which model produced it.
     */
    private fun logProbability(arr: FloatArray, base: Int, d: Int, best: Float, rowMin: Float, rowSum: Float): Double {
        val looksNormalised = rowMin >= 0f && best <= 1f && kotlin.math.abs(rowSum - 1f) <= 0.02f
        if (looksNormalised) return Math.log(best.toDouble().coerceAtLeast(1e-12))
        var s = 0.0
        for (c in 0 until d) s += Math.exp((arr[base + c] - best).toDouble())
        return -Math.log(s)
    }
}
