package li.joye.yakuyomi.engine

import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Decides whether the AOT pass runs over the whole page or over local patches around the
 * regions being reconstructed.
 *
 * The whole-page pass letterboxes the page into `tileSize²` (768 by default). A 1080x1600
 * manga page therefore reaches the network as ~518x768 - and a 200x300 speech bubble inside it
 * as roughly 96x144 px, so the artwork the network uses as context is already blurred before
 * reconstruction starts. A patch around that bubble, letterboxed into its own square, keeps the
 * network near the page's own resolution; the surrounding context stays inside the patch
 * because every box is grown by [CONTEXT_FRACTION] first.
 *
 * Pure Kotlin on purpose (no Android imports): the merge/context/clamp geometry and the
 * whole-page fallback are exactly the parts that are easy to get subtly wrong, so they are
 * asserted by `InpaintPatchHarness` on a plain JVM instead of only being eyeballed on device.
 */
object InpaintPatchPlanner {

    /** A region box in page pixels, as the inpainter's mask geometry produces it. */
    data class Box(val x0: Float, val y0: Float, val x1: Float, val y1: Float)

    /** An integer patch of the page. */
    data class Patch(val x0: Int, val y0: Int, val x1: Int, val y1: Int) {
        val width: Int get() = x1 - x0
        val height: Int get() = y1 - y0
        val area: Long get() = width.toLong() * height.toLong()

        fun contains(x: Int, y: Int): Boolean = x in x0 until x1 && y in y0 until y1
    }

    /**
     * The planned runs. [wholePage] wins over [patches] - it is true when patching would cost
     * more than it saves (many scattered regions, or regions covering much of the page), and
     * the caller then runs the proven whole-page path. [patches] is still the merged geometry
     * in that case, so the decision itself is inspectable.
     */
    data class Plan(val patches: List<Patch>, val wholePage: Boolean)

    /** Context around a cluster, as a fraction of its longest side. */
    const val CONTEXT_FRACTION = 0.4f

    /** Floor for the context, so a tiny box still gets a readable neighbourhood. */
    const val MIN_CONTEXT_PX = 24

    /** The AOT input wants multiples of this. */
    const val ALIGN = 8

    /** Below this a patch is not worth a network run of its own. */
    const val MIN_SIDE = 64

    /** More patches than this costs more forwards than one whole-page pass saves. */
    const val MAX_PATCHES = 4

    /** Coverage past which the patches have practically become the page. */
    const val WHOLE_PAGE_COVERAGE = 0.3f

    fun plan(
        boxes: List<Box>,
        pageW: Int,
        pageH: Int,
        contextFraction: Float = CONTEXT_FRACTION,
        minContextPx: Int = MIN_CONTEXT_PX,
        maxPatches: Int = MAX_PATCHES,
        wholePageCoverage: Float = WHOLE_PAGE_COVERAGE,
    ): Plan {
        require(pageW > 0 && pageH > 0) { "page bounds must be positive: ${pageW}x$pageH" }
        require(contextFraction >= 0f) { "contextFraction must be non-negative: $contextFraction" }
        val rects = boxes.mapNotNull { b ->
            if (b.x1 > b.x0 && b.y1 > b.y0) toIntPatch(b) else null
        }
        if (rects.isEmpty()) return Plan(emptyList(), wholePage = false)

        val withContext = merge(rects.map { withContext(it, contextFraction, minContextPx) })
        val aligned = merge(withContext.map { alignClampGrow(it, pageW, pageH) })
        val sorted = aligned.sortedWith(compareBy({ it.y0 }, { it.x0 }))
        val covered = aligned.sumOf { it.area }
        val whole = aligned.size > maxPatches ||
            covered > wholePageCoverage.toDouble() * pageW.toDouble() * pageH.toDouble()
        return Plan(sorted, wholePage = whole)
    }

    private fun toIntPatch(b: Box): Patch = Patch(
        x0 = kotlin.math.floor(b.x0).toInt(),
        y0 = kotlin.math.floor(b.y0).toInt(),
        x1 = kotlin.math.ceil(b.x1).toInt(),
        y1 = kotlin.math.ceil(b.y1).toInt(),
    )

    /**
     * Grows a cluster by its context. Both axes use the longest side, so a tall narrow bubble
     * gets as much room above and below as a wide one gets left and right.
     */
    private fun withContext(r: Patch, fraction: Float, minPx: Int): Patch {
        val longest = max(r.width, r.height)
        val pad = max(minPx, (longest * fraction).roundToInt())
        return Patch(r.x0 - pad, r.y0 - pad, r.x1 + pad, r.y1 + pad)
    }

    /** Fixed-point union of every pair that intersects - contexts of neighbours must not split. */
    private fun merge(input: List<Patch>): List<Patch> {
        var rects = input
        var changed = true
        while (changed) {
            changed = false
            val out = ArrayList<Patch>(rects.size)
            for (r in rects) {
                var mergedInto = false
                for (i in out.indices) {
                    if (overlaps(out[i], r)) {
                        out[i] = union(out[i], r)
                        mergedInto = true
                        changed = true
                        break
                    }
                }
                if (!mergedInto) out.add(r)
            }
            rects = out
        }
        return rects
    }

    private fun overlaps(a: Patch, b: Patch): Boolean =
        a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1

    private fun union(a: Patch, b: Patch): Patch = Patch(
        minOf(a.x0, b.x0),
        minOf(a.y0, b.y0),
        maxOf(a.x1, b.x1),
        maxOf(a.y1, b.y1),
    )

    /**
     * Snaps outward to [ALIGN], clamps into the page, then grows a too-small side up to
     * [MIN_SIDE] - outward first, inward only when the page edge is reached, so the result
     * never leaves the page.
     */
    private fun alignClampGrow(r: Patch, pageW: Int, pageH: Int): Patch {
        var x0 = Math.floorDiv(r.x0, ALIGN) * ALIGN
        var y0 = Math.floorDiv(r.y0, ALIGN) * ALIGN
        var x1 = Math.floorDiv(r.x1 + ALIGN - 1, ALIGN) * ALIGN
        var y1 = Math.floorDiv(r.y1 + ALIGN - 1, ALIGN) * ALIGN
        x0 = x0.coerceIn(0, pageW - 1)
        y0 = y0.coerceIn(0, pageH - 1)
        x1 = x1.coerceIn(x0 + 1, pageW)
        y1 = y1.coerceIn(y0 + 1, pageH)
        val (gx0, gx1) = grow(x0, x1, pageW)
        val (gy0, gy1) = grow(y0, y1, pageH)
        return Patch(gx0, gy0, gx1, gy1)
    }

    private fun grow(a: Int, b: Int, limit: Int): Pair<Int, Int> {
        if (b - a >= MIN_SIDE) return a to b
        val need = MIN_SIDE - (b - a)
        var na = a - need / 2
        var nb = b + (need - need / 2)
        if (na < 0) {
            nb += -na
            na = 0
        }
        if (nb > limit) {
            na -= nb - limit
            nb = limit
        }
        return na.coerceAtLeast(0) to nb
    }
}
