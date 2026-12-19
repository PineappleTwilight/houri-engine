package li.joye.yakuyomi.engine

/**
 * Picks the translated text's fill and outline from the page itself.
 *
 * The old auto path asked one question - how bright is the background - and answered
 * black-on-white or white-on-black. That is wrong for the one case manga actually produces:
 * coloured text (a red shout, white lettering in a black bubble) where the *ink* is what the
 * reader should see, not a generic black. This samples the ink colour (the Inpainter reads it
 * from the original page through the stroke mask before erasing) and keeps it when it is
 * chromatic, choosing the outline that stays legible against the background.
 *
 * Pure on purpose: no Android imports, so `TextColorPolicyHarness` can assert every branch.
 */
object TextColorPolicy {

    data class Rgb(val r: Int, val g: Int, val b: Int) {
        init {
            require(r in 0..255 && g in 0..255 && b in 0..255) { "channel out of range: $r,$g,$b" }
        }

        val luminance: Int get() = (r * 77 + g * 150 + b * 29) shr 8
        val chroma: Int get() = maxOf(r, g, b) - minOf(r, g, b)
        val argb: Int get() = (0xFF shl 24) or (r shl 16) or (g shl 8) or b

        companion object {
            fun of(argb: Int): Rgb = Rgb((argb shr 16) and 0xFF, (argb shr 8) and 0xFF, argb and 0xFF)
        }
    }

    data class Choice(val text: Rgb, val outline: Rgb)

    /** Near-black and near-white, kept off the extremes so the outline never looks like a hard rim. */
    val DARK = Rgb(18, 18, 18)
    val LIGHT = Rgb(245, 245, 245)
    val OUTLINE_DARK = Rgb(10, 10, 10)
    val OUTLINE_LIGHT = Rgb(255, 255, 255)

    /** Below this the ink is treated as achromatic (black or white lettering). */
    const val CHROMATIC_THRESHOLD = 28

    /** A background at least this bright is "paper" for outline purposes. */
    const val LIGHT_BACKGROUND = 135

    fun decide(ink: Rgb, background: Rgb): Choice {
        val inkLum = ink.luminance
        val bgLum = background.luminance
        if (ink.chroma >= CHROMATIC_THRESHOLD) {
            // Coloured lettering: keep the colour, pick the outline that contrasts with the paper.
            val outline = if (bgLum >= LIGHT_BACKGROUND) {
                if (inkLum >= 170) OUTLINE_DARK else OUTLINE_LIGHT
            } else {
                if (inkLum > bgLum + 40) OUTLINE_DARK else OUTLINE_LIGHT
            }
            return Choice(ink, outline)
        }
        if (inkLum > bgLum + 20 || (bgLum < 128 && inkLum >= 135)) {
            // Light ink on dark paper (or the paper is dark enough that light text wins).
            return Choice(LIGHT, OUTLINE_DARK)
        }
        return Choice(DARK, OUTLINE_LIGHT)
    }

    /**
     * Fallback when no ink was sampled (the mask missed the text): the old luminance-only
     * answer, kept so auto mode still behaves sanely instead of assuming black ink.
     */
    fun decideByBackground(background: Rgb, darkThreshold: Int = 110): Choice =
        if (background.luminance < darkThreshold) Choice(LIGHT, OUTLINE_DARK) else Choice(DARK, OUTLINE_LIGHT)
}
