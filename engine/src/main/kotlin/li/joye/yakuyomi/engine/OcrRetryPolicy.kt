package li.joye.yakuyomi.engine

import kotlin.math.ceil
import kotlin.math.max

/**
 * When one OCR read is worth a second attempt, and with how much extra crop padding.
 *
 * The 48px CTC head returns nothing for a box that clips a glyph edge - a thin detection box
 * cuts a stroke, the CTC sequence collapses, and the whole region is dropped as unreadable,
 * which the reader sees as a bubble left untranslated. The documented pad sweet spot (4px)
 * was measured over *all* lines; retrying only the lines that already failed cannot regress
 * the ones that read fine, so it may spend a wider crop there.
 *
 * Pure on purpose: the thresholds and the "never replace a confident read" rule are asserted
 * by `OcrRetryHarness` without Android or ONNX.
 */
object OcrRetryPolicy {

    /** Above this the wider crop starts pulling in neighbouring glyphs more than it recovers. */
    const val RETRY_CAP = 12

    /** A read is a failure when it produced no text or fell under the confidence floor. */
    fun shouldRetry(text: String, prob: Float, minProb: Float): Boolean =
        text.isBlank() || prob < minProb

    /**
     * Pad for the retry: 20% of the box's short side, at least two pixels more than the base
     * pad so the retry is a different crop, and never above [RETRY_CAP] or below the base.
     */
    fun retryPad(basePad: Int, shortestSide: Float): Int {
        val bySize = ceil(max(shortestSide, 0f) * 0.2f).toInt()
        return max(basePad + 2, bySize).coerceAtMost(RETRY_CAP).coerceAtLeast(basePad)
    }

    /**
     * Dark strips are retried inverted. OCR recognizers are trained overwhelmingly on dark
     * glyphs over light paper, so white-on-black text (a dark speech bubble or a black
     * background SFX) is the out-of-distribution case; inverting costs one small forward and
     * the better read wins. The threshold is the same "clearly dark" luminance the inpainter
     * uses to decide a bubble is not paper-white.
     */
    const val DARK_LUMINANCE = 90f

    fun shouldTryInverted(meanLuminance: Float): Boolean = meanLuminance < DARK_LUMINANCE

    /** The retry replaces the first read only when it is strictly more confident. */
    fun better(current: Float, candidate: Float): Boolean = candidate > current
}
