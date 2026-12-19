package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.text.Layout
import android.text.StaticLayout
import android.text.TextPaint
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

/** Layout direction. AUTO = based on content (CJK vertical, pure alphanumerics horizontal), corresponds to m-i-t config direction:auto. */
enum class TextOrientation { VERTICAL, HORIZONTAL, AUTO }

/**
 * Typesetting (pure text-box method, reliable): position + size both use text box, box moderately enlarged ([RenderConfig.expandW]/[RenderConfig.expandH]) for breathing room.
 * Aligned with parity/typeset_parity.py (layer 2: same input near output).
 *   Does not rely on bubble flood-fill — adjacent bubbles would connect into one block and be miscomputed, deprecated.
 *   Vertical: CJK top->bottom, columns right->left, top-aligned, each column trims [RenderConfig.colTrim] chars (shorten column, reduce overflow), punctuation rotation, short ASCII strings as tate-chu-yoko (see [RenderConfig.tateChuYoko]).
 *   Horizontal: left->right, top->bottom, top-aligned.
 *   Text color: [RenderConfig.colorMode]=auto picks black/white from background luminance after inpaint (white bg black text / black bg white text); OCR color head hue too noisy not used.
 */
object Renderer {

    fun render(
        page: Bitmap,
        regions: List<TextRegion>,
        cfg: RenderConfig = RenderConfig(),
        tf: Typeface? = null,
    ): Bitmap {
        val out = page.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(out)
        val face = tf ?: Typeface.DEFAULT
        val fill = Paint().apply {
            color = Color.BLACK
            isAntiAlias = true
            isSubpixelText = true
            typeface = face
        }
        val stroke = Paint().apply {
            color = Color.WHITE
            style = Paint.Style.STROKE
            strokeWidth = 4f
            isAntiAlias = true
            isSubpixelText = true
            // Round joins/caps: a text halo must wrap the glyph, and MITER spikes on
            // 'M'/'W'/'A'/'V' while BUTT leaves the outline visibly detached at stroke ends.
            strokeJoin = Paint.Join.ROUND
            strokeCap = Paint.Cap.ROUND
            typeface = face
        }
        for (region in regions) {
            val text = region.translatedText.ifBlank { region.sourceText }
            if (text.isBlank()) continue
            if (region.x1 - region.x0 < 8f || region.y1 - region.y0 < 8f) continue
            val (fillColor, outlineColor) = textColors(page, region, cfg)
            fill.color = fillColor
            stroke.color = outlineColor
            // A stroke the same colour as the fill adds no halo but still paints strokeWidth/2
            // of extra ink on every glyph edge, which emboldens the text and closes the
            // counters ('e', 'a', 'o') into blobs. colorMode="fixed" hits this on every
            // light background (black fill + black outline), so draw no outline at all there.
            val halo = outlineColor != fillColor
            val vertical = when (cfg.orientation) {
                TextOrientation.AUTO -> region.direction == "v" && isCjk(text)
                TextOrientation.VERTICAL -> true
                TextOrientation.HORIZONTAL -> false
            }
            // Skewed box: rotate canvas around region center, typeset in de-skewed box.
            // Rotation direction measured via PCA to align with m-i-t samples: positive angle = text right end slopes down.
            // Android Canvas positive angle = clockwise (y down) = right end slopes down -> directly +angle (parity uses PIL, positive is counter-clockwise so uses -angle).
            val rotate = abs(region.angle) >= 1f
            val x0: Float; val y0: Float; val x1: Float; val y1: Float
            if (rotate) {
                // A TextRegion built from lines alone (the mtl spine's native adapter) carries no
                // oriented box - only cx/cy/boxW/boxH defaults of 0. Rotating and typesetting in
                // that zero box drew every tilted line at fontSizeMin in the page corner, so
                // derive the box from the lines whenever the caller did not supply one.
                val box = if (region.boxW > 0f && region.boxH > 0f) {
                    floatArrayOf(region.cx, region.cy, region.boxW, region.boxH)
                } else {
                    orientedBoxOf(region)
                }
                x0 = box[0] - box[2] / 2f; y0 = box[1] - box[3] / 2f
                x1 = box[0] + box[2] / 2f; y1 = box[1] + box[3] / 2f
                canvas.save(); canvas.rotate(region.angle, box[0], box[1])
            } else {
                x0 = region.x0; y0 = region.y0; x1 = region.x1; y1 = region.y1
            }
            // Translation font size anchored to original height: short translations do not inflate to fontSizeMax, long ones do not shrink far below original (keep "same size before/after translation").
            val originalSize = originalFontSize(region)
            if (vertical) drawVertical(canvas, x0, y0, x1, y1, text, fill, stroke, cfg, onArt = region.onArt, originalSize = originalSize, halo = halo)
            else drawHorizontal(canvas, x0, y0, x1, y1, text, fill, stroke, cfg, onArt = region.onArt, originalSize = originalSize, halo = halo)
            if (rotate) canvas.restore()
        }
        return out
    }

    private fun originalFontSize(region: TextRegion): Int {
        val thicknesses = ArrayList<Float>()
        for (line in region.lines) {
            // The *unclipped* rect is the glyph box, not the tight one. DBNet's probability map
            // is the text kernel - the annotation shrunk by the training shrink ratio - and
            // unclip(2.3) is the inverse of that shrink, so it lands back on the glyph size.
            // Checked against the model's own stroke mask on real pages: unclipped short sides
            // 19/22/26 px where the strokes measure 16/21/26, while the kernel measures 5-8 px.
            // Anchoring on the kernel capped every translation at fontSizeMin.
            val q = line.quad
            if (q.size < 4) continue
            fun mid(a: Pt, b: Pt) = Pt(((a.x + b.x) / 2f).toInt().toFloat(), ((a.y + b.y) / 2f).toInt().toFloat())
            val hx = mid(q[0], q[1]).x - mid(q[2], q[3]).x
            val hy = mid(q[0], q[1]).y - mid(q[2], q[3]).y
            val wx = mid(q[1], q[2]).x - mid(q[3], q[0]).x
            val wy = mid(q[1], q[2]).y - mid(q[3], q[0]).y
            val h = hypot(hx.toDouble(), hy.toDouble()).toFloat()
            val w = hypot(wx.toDouble(), wy.toDouble()).toFloat()
            val t = minOf(h, w)
            if (t in 4f..300f) thicknesses.add(t)
        }
        if (thicknesses.isEmpty()) return 0
        thicknesses.sort()
        val median = thicknesses[thicknesses.size / 2]
        val filtered = thicknesses.filter { it in median * 0.4f..median * 2.5f }
        val use = if (filtered.size >= 2) filtered else thicknesses
        val sortedUse = use.sorted()
        return sortedUse[sortedUse.size / 2].roundToInt()
    }

    /**
     * De-rotated box of a region's lines: centre = the lines' mean corner, width/height = the
     * axis-aligned extent after rotating every corner by -[TextRegion.angle]. This is the same
     * geometry [Grouping] computes for the regions it builds itself; a region assembled from
     * lines alone (the mtl spine's native adapter) has no stored box, so derive it.
     */
    private fun orientedBoxOf(region: TextRegion): FloatArray {
        val pts = region.lines.flatMap { it.quad }
        if (pts.isEmpty()) {
            return floatArrayOf(region.cx, region.cy, region.x1 - region.x0, region.y1 - region.y0)
        }
        val cx = pts.map { it.x }.average().toFloat()
        val cy = pts.map { it.y }.average().toFloat()
        val rad = Math.toRadians(-region.angle.toDouble())
        val cos = cos(rad).toFloat()
        val sin = sin(rad).toFloat()
        var minX = Float.MAX_VALUE
        var maxX = -Float.MAX_VALUE
        var minY = Float.MAX_VALUE
        var maxY = -Float.MAX_VALUE
        for (p in pts) {
            val dx = p.x - cx
            val dy = p.y - cy
            val rx = dx * cos - dy * sin
            val ry = dx * sin + dy * cos
            if (rx < minX) minX = rx
            if (rx > maxX) maxX = rx
            if (ry < minY) minY = ry
            if (ry > maxY) maxY = ry
        }
        return floatArrayOf(cx, cy, maxX - minX, maxY - minY)
    }

    /** Text color (fill, outline): auto = from the original ink colour and the background after inpaint; mono = black text white outline; other = fixed color. */
    private fun textColors(page: Bitmap, r: TextRegion, cfg: RenderConfig): Pair<Int, Int> {
        if (cfg.colorMode == "mono") return Color.BLACK to Color.WHITE
        val lum = bgLuminance(page, r.x0, r.y0, r.x1, r.y1)
        if (cfg.colorMode == "auto") {
            // On art (busy reconstructed background): always black text + thick white outline, aligned with m-i-t.
            if (r.onArt) return Color.BLACK to Color.WHITE
            val ink = if (r.inkColor != 0) TextColorPolicy.Rgb.of(r.inkColor) else null
            // Only the background's luminance is known here; a grey of that luminance is all
            // the policy looks at for the outline decision.
            val v = lum.toInt().coerceIn(0, 255)
            val bg = TextColorPolicy.Rgb(v, v, v)
            val choice = if (ink != null) TextColorPolicy.decide(ink, bg) else TextColorPolicy.decideByBackground(bg, cfg.bgDark)
            return choice.text.argb to choice.outline.argb
        }
        // User-specified fixed text color (default pure black): outline still determined by background luminance to ensure readability on any background.
        return cfg.fixedTextColor to (if (lum < cfg.bgDark) Color.WHITE else Color.BLACK)
    }

    /** Average luminance of background after inpaint inside the text box (Rec.601). */
    private fun bgLuminance(page: Bitmap, rx0: Float, ry0: Float, rx1: Float, ry1: Float): Float {
        val w = page.width
        val h = page.height
        val x0 = rx0.toInt().coerceIn(0, w - 1)
        val y0 = ry0.toInt().coerceIn(0, h - 1)
        val x1 = rx1.toInt().coerceIn(x0 + 1, w)
        val y1 = ry1.toInt().coerceIn(y0 + 1, h)
        val bw = x1 - x0
        val bh = y1 - y0
        val px = IntArray(bw * bh)
        page.getPixels(px, 0, bw, x0, y0, bw, bh)
        var sum = 0.0
        for (p in px) {
            sum += 0.299 * ((p shr 16) and 0xFF) + 0.587 * ((p shr 8) and 0xFF) + 0.114 * (p and 0xFF)
        }
        return (sum / px.size).toFloat()
    }

    private fun isCjk(text: String): Boolean = text.any {
        val o = it.code
        o in 0x3040..0x30FF || o in 0x4E00..0x9FFF || o in 0x3400..0x4DBF || o in 0xFF00..0xFFEF
    }

    /**
     * Outline width as a fraction of the font size. The outline is a legibility aid for text on
     * reconstructed artwork, never a second weight: past ~0.14em it grows inward faster than the
     * glyph stem and closes the counters of 'e'/'a'/'o', which is what makes typeset translations
     * look like fat marker lettering. Large sizes therefore stay at (or below) 1x rather than being
     * boosted, and the result is hard-capped.
     */
    private fun strokeWidthFor(size: Int, onArt: Boolean, cfg: RenderConfig): Float {
        val base = if (onArt) cfg.artStrokeRatio else STROKE_RATIO
        val ratio = if (!cfg.adaptiveStroke || size > 12) base else base * 0.75f
        return maxOf(1.5f, size * ratio).coerceAtMost(size * MAX_STROKE_RATIO)
    }

    private fun drawVertical(canvas: Canvas, x0: Float, y0: Float, x1: Float, y1: Float, text: String, fill: Paint, stroke: Paint, cfg: RenderConfig, onArt: Boolean = false, originalSize: Int = 0, halo: Boolean = true) {
        val chars = text.filter { it != '\n' }
        if (chars.isEmpty()) return
        val cells = toVerticalCells(chars, cfg.tateChuYoko)  // Split into cells: normal char one cell, short ASCII strings merge into one tate-chu-yoko cell
        val bw = (x1 - x0) * cfg.expandW         // Width: enlarged text box width
        val colRoom = (y1 - y0) * cfg.expandH    // Vertical column available height (from top of text box downward)
        var size = cfg.fontSizeMin
        // Anchor start to original font size: translation should not be larger than original; long translations will shrink to fit.
        val cap = if (originalSize > 0) minOf(cfg.fontSizeMax, originalSize) else cfg.fontSizeMax
        var s = min(colRoom.toInt(), cap)
        while (s >= cfg.fontSizeMin) {
            val lh = s * 1.05f; val cw = s * 1.1f
            val cpc = maxOf(1, (colRoom / lh).toInt() - cfg.colTrim)
            if (ceil(cells.size / cpc.toFloat()).toInt() * cw <= bw) { size = s; break }
            s--
        }
        size = maxOf(cfg.fontSizeMin, (size * cfg.fontScale).roundToInt())  // Overall shrink, more fit
        // Emergency fit: if even min size overflows width, try shrinking below min down to 7 px rather than
        // overflowing the bubble. This only triggers for very long translations in a tiny box.
        var cpc = maxOf(1, (colRoom / (size * 1.05f)).toInt() - cfg.colTrim)
        var columns = splitColumnsV(cells, cpc)
        var cwTry = size * 1.1f
        if (columns.size * cwTry > bw) {
            for (emergency in (size - 1) downTo 7) {
                val lhE = emergency * 1.05f; val cwE = emergency * 1.1f
                val cpcE = maxOf(1, (colRoom / lhE).toInt() - cfg.colTrim)
                val colsE = splitColumnsV(cells, cpcE)
                if (colsE.size * cwE <= bw) {
                    size = emergency
                    break
                }
            }
        }
        fill.textSize = size.toFloat(); stroke.textSize = size.toFloat()
        stroke.strokeWidth = if (halo) strokeWidthFor(size, onArt, cfg) else 0f
        val border = cfg.fontBorder && halo
        val lh = size * cfg.lineSpacing; val cw = size * 1.1f
        cpc = maxOf(1, (colRoom / lh).toInt() - cfg.colTrim)
        val columnsFinal = splitColumnsV(cells, cpc)
        val cols = columnsFinal.size
        val tcx = (x0 + x1) / 2f
        val rightCx = tcx + cols * cw / 2f - cw / 2f
        val blockH = columnsFinal.maxOf { it.size } * lh
        val startCy = (y0 + y1) / 2f - blockH / 2f
        for (col in 0 until cols) {
            val cx = rightCx - col * cw
            var cy = startCy
            for (cell in columnsFinal[col]) {
                if (cell.length == 1) {
                    drawCharVertical(canvas, cell[0], cx, cy + lh / 2f, fill, stroke, border)
                } else {
                    drawTateChuYoko(canvas, cell, cx, cy + lh / 2f, cw, fill, stroke, border)
                }
                cy += lh
            }
        }
    }

    /**
     * Vertical cell splitting: normal char one cell; consecutive short ASCII strings (2-[MAX_TCY] chars digits/letters/!?) merge into one tate-chu-yoko cell.
     * Single ASCII (e.g., lone "5") stays single cell; overlong strings (> MAX_TCY, e.g., long English words) fall back to char-by-char (avoid over-compression).
     */
    private fun toVerticalCells(chars: String, enabled: Boolean): List<String> {
        if (!enabled) return chars.map { it.toString() }
        val cells = ArrayList<String>()
        var i = 0
        val n = chars.length
        while (i < n) {
            if (isTcyChar(chars[i])) {
                var j = i + 1
                while (j < n && isTcyChar(chars[j])) j++
                if (j - i in 2..MAX_TCY) {
                    cells.add(chars.substring(i, j))                       // One tate-chu-yoko cell
                } else {
                    for (k in i until j) cells.add(chars[k].toString())   // Single char or too long: char-by-char (keep original behavior)
                }
                i = j
            } else {
                cells.add(chars[i].toString()); i++
            }
        }
        return cells
    }

    private fun isTcyChar(c: Char): Boolean =
        c in '0'..'9' || c in 'A'..'Z' || c in 'a'..'z' || c == '!' || c == '?'

    /** Vertical column split + line-start kinsoku: forbidden start chars (single punctuation) should not start a column, merge back to previous column (max +2 to avoid explosion). */
    private fun splitColumnsV(cells: List<String>, cpc: Int): List<List<String>> {
        val cols = ArrayList<List<String>>()
        var i = 0
        val n = cells.size
        while (i < n) {
            var end = minOf(i + cpc, n)
            var ext = 0
            while (end < n && cells[end].length == 1 && cells[end][0] in NO_START && ext < 2) { end++; ext++ }
            cols.add(cells.subList(i, end).toList())
            i = end
        }
        return cols
    }

    /** Tate-chu-yoko: lay short ASCII strings horizontally within one vertical cell, centered at column center; if wider than cell only compress horizontally (height unchanged, visually consistent with neighbors). */
    private fun drawTateChuYoko(canvas: Canvas, group: String, cx: Float, cyc: Float, cellW: Float, fill: Paint, stroke: Paint, border: Boolean) {
        val w = fill.measureText(group)
        val fm = fill.fontMetrics
        val baseline = cyc - (fm.ascent + fm.descent) / 2f
        val target = cellW * 0.92f
        val scaleX = if (w > target) target / w else 1f
        canvas.save()
        if (scaleX != 1f) canvas.scale(scaleX, 1f, cx, baseline)  // Only scale horizontally, around column center
        val tx = cx - w / 2f
        if (border) canvas.drawText(group, tx, baseline, stroke)
        canvas.drawText(group, tx, baseline, fill)
        canvas.restore()
    }

    /**
     * Horizontal typesetting through Android's own text layout.
     *
     * [StaticLayout] is the same engine every Android app renders text with: it runs bidi,
     * shaping, kerning, CJK line breaking and whitespace collapsing, and it centres each line
     * inside the width it is given. The hand-rolled cell loop this replaces measured raw
     * character advances, so it had none of those - and it was also why a mixed
     * Latin/Japanese line wrapped differently from every other text surface on the device.
     *
     * The size search is the reader-visible half: the largest size whose laid-out block still
     * fits the region box (width and height), bounded above by the original glyph size. The
     * outline is a second layout drawn with the stroke paint first.
     */
    private fun drawHorizontal(canvas: Canvas, x0: Float, y0: Float, x1: Float, y1: Float, text: String, fill: Paint, stroke: Paint, cfg: RenderConfig, onArt: Boolean = false, originalSize: Int = 0, halo: Boolean = true) {
        val aspect = if ((x1 - x0) > 1f) (y1 - y0) / (x1 - x0) else 1f
        val portrait = !onArt && aspect > 2.5f && !isCjk(text)
        val wrapW = if (portrait) (y1 - y0) else (x1 - x0)
        val roomH = if (portrait) (x1 - x0) else (y1 - y0)
        val bw = wrapW * cfg.expandW
        val rowRoom = roomH * cfg.expandH
        if (bw < 4f || rowRoom < 4f) return
        val cap = if (originalSize > 0) minOf(cfg.fontSizeMax, originalSize) else cfg.fontSizeMax
        val capScaled = maxOf(cfg.fontSizeMin, (cap * cfg.fontScale).roundToInt())

        val fillPaint = TextPaint(fill)
        val strokePaint = TextPaint(stroke)
        var size = 0
        var layoutW = 0
        var fillLayout: StaticLayout? = null
        var s = min(rowRoom.toInt(), capScaled)
        while (s >= cfg.fontSizeMin) {
            val trim = if (bw < s * 8f) cfg.rowTrim * s * 0.3f else cfg.rowTrim * s.toFloat()
            val lw = ceil((bw - trim).coerceAtLeast(s * 2f)).toInt()
            fillPaint.textSize = s.toFloat()
            val candidate = layoutFor(text, fillPaint, lw, cfg)
            if (candidate.height <= rowRoom && maxLineWidth(candidate) <= bw) {
                size = s
                layoutW = lw
                fillLayout = candidate
                break
            }
            s--
        }
        if (fillLayout == null) {
            // Emergency fit: below the configured minimum, still inside the box rather than
            // overflowing the bubble.
            for (emergency in (cfg.fontSizeMin - 1) downTo 7) {
                val trim = if (bw < emergency * 8f) cfg.rowTrim * emergency * 0.3f else cfg.rowTrim * emergency.toFloat()
                val lw = ceil((bw - trim).coerceAtLeast(emergency * 2f)).toInt()
                fillPaint.textSize = emergency.toFloat()
                val candidate = layoutFor(text, fillPaint, lw, cfg)
                if (candidate.height <= rowRoom && maxLineWidth(candidate) <= bw) {
                    size = emergency
                    layoutW = lw
                    fillLayout = candidate
                    break
                }
            }
        }
        val finalLayout = fillLayout ?: return

        strokePaint.textSize = size.toFloat()
        strokePaint.strokeWidth = if (halo) strokeWidthFor(size, onArt, cfg) else 0f
        val strokeLayout = if (cfg.fontBorder && halo) layoutFor(text, strokePaint, layoutW, cfg) else null

        val cx = (x0 + x1) / 2f
        val cy = (y0 + y1) / 2f
        canvas.save()
        if (portrait) canvas.rotate(90f, cx, cy)
        canvas.translate(cx - layoutW / 2f, cy - finalLayout.height / 2f)
        strokeLayout?.draw(canvas)
        finalLayout.draw(canvas)
        canvas.restore()
    }

    private fun layoutFor(text: String, paint: TextPaint, width: Int, cfg: RenderConfig): StaticLayout =
        StaticLayout.Builder.obtain(text, 0, text.length, paint, width.coerceAtLeast(1))
            .setAlignment(Layout.Alignment.ALIGN_CENTER)
            .setIncludePad(false)
            .setLineSpacing(0f, cfg.lineSpacing)
            .build()

    private fun maxLineWidth(layout: StaticLayout): Float {
        var max = 0f
        for (i in 0 until layout.lineCount) max = maxOf(max, layout.getLineWidth(i))
        return max
    }

    private fun drawCharVertical(canvas: Canvas, ch: Char, cx: Float, cyc: Float, fill: Paint, stroke: Paint, border: Boolean) {
        val s = ch.toString()
        val w = fill.measureText(s)
        val fm = fill.fontMetrics
        val baseline = cyc - (fm.ascent + fm.descent) / 2f
        val rotate = ch in ROTATE_CHARS
        if (rotate) { canvas.save(); canvas.rotate(90f, cx, cyc) }
        if (border) canvas.drawText(s, cx - w / 2f, baseline, stroke)
        canvas.drawText(s, cx - w / 2f, baseline, fill)
        if (rotate) canvas.restore()
    }

    private const val STROKE_RATIO = 0.10f  // Stroke width = font size * this ratio (scales with size)
    private const val MAX_STROKE_RATIO = 0.14f  // Hard ceiling on the outline as a fraction of font size (see strokeWidthFor)
    private const val MAX_TCY = 4  // Max ASCII chars merged into one tate-chu-yoko cell (covers 2-digit age, 4-digit year; longer falls back to char-by-char to avoid over-compression)
    private const val ROTATE_CHARS = "ー－—―‐~〜～…‥（）()「」『』【】〔〕［］｛｝〈〉《》＜＞<>｜|：;"
    // Line-start kinsoku: must not appear at column/line start (closing punctuation, small kana) -> merge back to previous column/line (kinsoku)
    private const val NO_START = "、。，．：；！？”’）〕】｝」』》〉…‥ーゝゞヽヾ々ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ"
}
