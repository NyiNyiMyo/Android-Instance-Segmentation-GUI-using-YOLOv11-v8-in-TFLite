package com.makers.yolov11instancesegmentation

// =====================================================================================
//  📟 Makers - YOLO Segmentation TFLite
//  ONE logic file: model + pre/post-processing + renderer + image/video/live + Kotlin UI
//  (no XML layout, no extra logic files). Replace the old MainActivity.kt with this file
//  and delete: InstanceSegmentation.kt, DrawImages.kt, ImageUtils.kt, MetaData.kt,
//  Output0.kt, SegmentationResult.kt.
// =====================================================================================

import android.Manifest
import android.content.ContentValues
import android.content.res.ColorStateList
import android.content.res.Configuration
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.media.Image as MImage
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import android.util.Size
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.view.ViewOutlineProvider
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraFilter
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.core.graphics.ColorUtils
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.concurrent.thread
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.metadata.MetadataExtractor
import java.io.FileInputStream
import java.nio.channels.FileChannel

// ------------------------------------------------------------------ CONFIG
private const val MODEL_PATH = "yolo11n-seg_float16.tflite"   // in app/src/main/assets
private val LABELS_PATH: String? = null                       // e.g. "labels.txt" if model has no metadata
private const val IOU_THRESHOLD = 0.5f
private const val MAX_IMAGE_SIDE = 1600                       // big photos are downscaled for speed

// ------------------------------------------------------------------ PALETTE
private val C_BG = Color.parseColor("#EEF1F7")
private val C_BLACK = Color.parseColor("#0E1117")
private val C_PANEL2 = Color.parseColor("#1C2230")
private val C_MUTED = Color.parseColor("#8B94A7")
private val C_BLUE = Color.parseColor("#3B82F6")
private val C_VIOLET = Color.parseColor("#8B5CF6")
private val C_ROSE = Color.parseColor("#F43F5E")
private val C_GREEN = Color.parseColor("#22C55E")
private val C_AMBER = Color.parseColor("#F59E0B")
private val C_CYAN = Color.parseColor("#22D3EE")
private val C_PINK = Color.parseColor("#EC4899")
private val C_SLATE = Color.parseColor("#64748B")
private val C_TEAL = Color.parseColor("#14B8A6")
private val C_INDIGO = Color.parseColor("#6366F1")
private val C_RED = Color.parseColor("#EF4444")

// ------------------------------------------------------------------ VIDEO CONSTANTS
private const val VIDEO_DECODE_SIDE = 720     // decoded video frames are subsampled to this (speed)
private const val DROP_LATE_MS = 60L          // frame later than this behind the video clock => skipped

/** Distinct, stable color for every class (golden-angle hue walk). */
fun classColor(cls: Int): Int {
    val hue = (cls * 137.508f) % 360f
    val sat = if (cls % 2 == 0) 0.78f else 0.62f
    val v = if (cls % 3 == 0) 0.95f else 0.85f
    return Color.HSVToColor(floatArrayOf(hue, sat, v))
}

// =====================================================================================
//  DATA
// =====================================================================================
class Detection(
    val x1: Float, val y1: Float, val x2: Float, val y2: Float,   // source-image pixels
    val score: Float, val cls: Int, val label: String,
    val logits: FloatArray                                        // mask logits on the proto grid
)

class SegResult(
    val dets: List<Detection>,
    val kx: Float, val ky: Float, val ox: Float, val oy: Float,   // source px -> proto grid mapping
    val pw: Int, val ph: Int,
    val preMs: Long, val infMs: Long, val postMs: Long
)

// =====================================================================================
//  SEGMENTER  (TFLite YOLOv11 / YOLOv8 -seg, letterbox, NMS, mask decoding)
// =====================================================================================
class Segmenter(context: android.content.Context, modelPath: String, labelPath: String?) {

    private val interpreter: Interpreter
    val labels: List<String>
    var inW = 0; private set
    var inH = 0; private set
    private var inputNchw = false

    private var detIdx = -1
    private var protoIdx = -1
    private var nCh = 0          // 4 + nc + nm
    private var nEl = 0          // anchors (8400 ...)
    private var chFirst = true
    private var pw = 0
    private var ph = 0
    private var nm = 32
    private var nc = 0
    private var protoNhwc = true

    private val lbBitmap: Bitmap
    private val lbCanvas: Canvas
    private val lbPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val lbMatrix = Matrix()
    private val pix: IntArray
    private val inFloats: FloatArray
    private val inBuf: ByteBuffer
    private val detBuf: ByteBuffer
    private val protoBuf: ByteBuffer
    private val detArr: FloatArray
    private val protoArr: FloatArray

    init {
        val afd = context.assets.openFd(modelPath)
        val mapped = FileInputStream(afd.fileDescriptor).channel
            .map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
        afd.close()
        interpreter = Interpreter(mapped, Interpreter.Options().apply { setNumThreads(4) })

        // ---- input
        val inT = interpreter.getInputTensor(0)
        val s = inT.shape()
        check(inT.dataType() == DataType.FLOAT32) { "Only float32-input models are supported (use float32/float16 export)" }
        inputNchw = s.size == 4 && s[1] == 3 && s[3] != 3
        if (inputNchw) { inH = s[2]; inW = s[3] } else { inH = s[1]; inW = s[2] }

        // ---- outputs: rank-3 = detections, rank-4 = prototypes
        for (i in 0 until interpreter.outputTensorCount) {
            val sh = interpreter.getOutputTensor(i).shape()
            if (sh.size == 3) {
                detIdx = i
                chFirst = sh[1] < sh[2]
                nCh = min(sh[1], sh[2]); nEl = max(sh[1], sh[2])
            } else if (sh.size == 4) {
                protoIdx = i
                protoNhwc = sh[3] <= sh[1]
                if (protoNhwc) { ph = sh[1]; pw = sh[2]; nm = sh[3] } else { nm = sh[1]; ph = sh[2]; pw = sh[3] }
            }
        }
        check(detIdx >= 0 && protoIdx >= 0) { "Not a segmentation model (need detection + prototype outputs)" }
        nc = nCh - 4 - nm

        // ---- labels
        var names = extractNames(mapped)
        if (names.isEmpty() && labelPath != null) names = readLabelFile(context, labelPath)
        if (names.isEmpty()) names = List(max(nc, 1)) { "class${it + 1}" }
        labels = names

        // ---- reusable buffers
        lbBitmap = Bitmap.createBitmap(inW, inH, Bitmap.Config.ARGB_8888)
        lbCanvas = Canvas(lbBitmap)
        pix = IntArray(inW * inH)
        inFloats = FloatArray(inW * inH * 3)
        inBuf = ByteBuffer.allocateDirect(inFloats.size * 4).order(ByteOrder.nativeOrder())
        detArr = FloatArray(nCh * nEl)
        detBuf = ByteBuffer.allocateDirect(detArr.size * 4).order(ByteOrder.nativeOrder())
        protoArr = FloatArray(pw * ph * nm)
        protoBuf = ByteBuffer.allocateDirect(protoArr.size * 4).order(ByteOrder.nativeOrder())
    }

    val classCount: Int get() = nc

    fun close() { interpreter.close() }

    private fun extractNames(model: java.nio.MappedByteBuffer): List<String> = try {
        val txt = MetadataExtractor(model).getAssociatedFile("temp_meta.txt")
            ?.bufferedReader()?.use { it.readText() } ?: ""
        val body = Regex("'names': \\{(.*?)\\}", RegexOption.DOT_MATCHES_ALL).find(txt)?.groups?.get(1)?.value ?: ""
        Regex("\"([^\"]*)\"|'([^']*)'").findAll(body).map { it.groupValues[1].ifEmpty { it.groupValues[2] } }.toList()
    } catch (_: Exception) { emptyList() }

    private fun readLabelFile(ctx: android.content.Context, path: String): List<String> = try {
        ctx.assets.open(path).bufferedReader().readLines().filter { it.isNotBlank() }
    } catch (_: IOException) { emptyList() }

    private fun v(ch: Int, i: Int): Float = if (chFirst) detArr[ch * nEl + i] else detArr[i * nCh + ch]

    private class Cand(val i: Int, val x1: Float, val y1: Float, val x2: Float, val y2: Float,
                       val xi1: Float, val yi1: Float, val xi2: Float, val yi2: Float,
                       val score: Float, val cls: Int)

    @Synchronized
    fun segment(src: Bitmap, confThr: Float): SegResult {
        val t0 = SystemClock.elapsedRealtime()
        val sw = src.width; val sh = src.height

        // ---- letterbox
        val r = min(inW.toFloat() / sw, inH.toFloat() / sh)
        val padX = (inW - sw * r) / 2f
        val padY = (inH - sh * r) / 2f
        lbCanvas.drawColor(Color.rgb(114, 114, 114))
        lbMatrix.reset(); lbMatrix.setScale(r, r); lbMatrix.postTranslate(padX, padY)
        lbCanvas.drawBitmap(src, lbMatrix, lbPaint)
        lbBitmap.getPixels(pix, 0, inW, 0, 0, inW, inH)
        val area = inW * inH
        if (inputNchw) {
            for (i in 0 until area) {
                val p = pix[i]
                inFloats[i] = ((p shr 16) and 255) / 255f
                inFloats[area + i] = ((p shr 8) and 255) / 255f
                inFloats[2 * area + i] = (p and 255) / 255f
            }
        } else {
            var o = 0
            for (i in 0 until area) {
                val p = pix[i]
                inFloats[o++] = ((p shr 16) and 255) / 255f
                inFloats[o++] = ((p shr 8) and 255) / 255f
                inFloats[o++] = (p and 255) / 255f
            }
        }
        inBuf.rewind(); inBuf.asFloatBuffer().put(inFloats); inBuf.rewind()
        detBuf.rewind(); protoBuf.rewind()
        val t1 = SystemClock.elapsedRealtime()

        // ---- inference
        interpreter.runForMultipleInputsOutputs(
            arrayOf<Any>(inBuf),
            mutableMapOf<Int, Any>(detIdx to detBuf, protoIdx to protoBuf)
        )
        detBuf.rewind(); detBuf.asFloatBuffer().get(detArr)
        protoBuf.rewind(); protoBuf.asFloatBuffer().get(protoArr)
        val t2 = SystemClock.elapsedRealtime()

        // ---- decode boxes (auto-detect normalized vs pixel coordinates)
        var mx = 0f
        for (i in 0 until nEl) mx = max(mx, max(v(2, i), v(3, i)))
        val sx = if (mx <= 2f) inW.toFloat() else 1f
        val sy = if (mx <= 2f) inH.toFloat() else 1f

        val cands = ArrayList<Cand>()
        for (i in 0 until nEl) {
            var best = -1; var bs = confThr
            for (c in 0 until nc) {
                val sc = v(4 + c, i)
                if (sc > bs) { bs = sc; best = c }
            }
            if (best < 0) continue
            val cx = v(0, i) * sx; val cy = v(1, i) * sy
            val w = v(2, i) * sx; val h = v(3, i) * sy
            if (w < 2f || h < 2f) continue
            val xi1 = (cx - w / 2f).coerceIn(0f, inW.toFloat()); val yi1 = (cy - h / 2f).coerceIn(0f, inH.toFloat())
            val xi2 = (cx + w / 2f).coerceIn(0f, inW.toFloat()); val yi2 = (cy + h / 2f).coerceIn(0f, inH.toFloat())
            cands.add(Cand(i,
                ((xi1 - padX) / r).coerceIn(0f, sw.toFloat()), ((yi1 - padY) / r).coerceIn(0f, sh.toFloat()),
                ((xi2 - padX) / r).coerceIn(0f, sw.toFloat()), ((yi2 - padY) / r).coerceIn(0f, sh.toFloat()),
                xi1, yi1, xi2, yi2, bs, best))
        }
        cands.sortByDescending { it.score }
        val pool = if (cands.size > 300) cands.subList(0, 300) else cands

        // ---- class-aware NMS
        val keep = ArrayList<Cand>()
        for (c in pool) {
            var ok = true
            for (k in keep) {
                if (k.cls == c.cls && iou(k, c) >= IOU_THRESHOLD) { ok = false; break }
            }
            if (ok) { keep.add(c); if (keep.size >= 100) break }
        }

        // ---- masks (only inside each box, on the proto grid)
        val gx = pw.toFloat() / inW; val gy = ph.toFloat() / inH
        val dets = keep.map { c ->
            val coef = FloatArray(nm) { k -> v(4 + nc + k, c.i) }
            val logits = FloatArray(pw * ph).also { it.fill(-20f) }
            val bx1 = floor(c.xi1 * gx).toInt().coerceIn(0, pw - 1)
            val by1 = floor(c.yi1 * gy).toInt().coerceIn(0, ph - 1)
            val bx2 = ceil(c.xi2 * gx).toInt().coerceIn(bx1 + 1, pw)
            val by2 = ceil(c.yi2 * gy).toInt().coerceIn(by1 + 1, ph)
            val plane = ph * pw
            for (y in by1 until by2) {
                for (x in bx1 until bx2) {
                    var sum = 0f
                    if (protoNhwc) {
                        val base = (y * pw + x) * nm
                        for (k in 0 until nm) sum += coef[k] * protoArr[base + k]
                    } else {
                        val o = y * pw + x
                        for (k in 0 until nm) sum += coef[k] * protoArr[k * plane + o]
                    }
                    logits[y * pw + x] = sum
                }
            }
            Detection(c.x1, c.y1, c.x2, c.y2, c.score, c.cls,
                labels.getOrElse(c.cls) { "class${c.cls}" }, logits)
        }
        val t3 = SystemClock.elapsedRealtime()
        return SegResult(dets, r * gx, r * gy, padX * gx, padY * gy, pw, ph, t1 - t0, t2 - t1, t3 - t2)
    }

    private fun iou(a: Cand, b: Cand): Float {
        val ix = max(0f, min(a.x2, b.x2) - max(a.x1, b.x1))
        val iy = max(0f, min(a.y2, b.y2) - max(a.y1, b.y1))
        val inter = ix * iy
        val ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
        return if (ua <= 0f) 0f else inter / ua
    }
}

// =====================================================================================
//  RENDERER  (fast per-pixel mask blend + boxes + labels, scaled to image size)
// =====================================================================================
fun renderResult(src: Bitmap, res: SegResult, alpha: Float): Bitmap {
    val out = src.copy(Bitmap.Config.ARGB_8888, true)
    val w = out.width; val h = out.height
    val px = IntArray(w * h)
    out.getPixels(px, 0, w, 0, 0, w, h)
    val a = (alpha.coerceIn(0f, 1f) * 255).toInt()
    val inv = 255 - a

    if (a > 0) for (d in res.dets) {
        val col = classColor(d.cls)
        val cr = Color.red(col); val cg = Color.green(col); val cb = Color.blue(col)
        val xs = floor(d.x1).toInt().coerceIn(0, w); val xe = ceil(d.x2).toInt().coerceIn(0, w)
        val ys = floor(d.y1).toInt().coerceIn(0, h); val ye = ceil(d.y2).toInt().coerceIn(0, h)
        if (xe <= xs || ye <= ys) continue
        val n = xe - xs
        val ix0 = IntArray(n); val ix1 = IntArray(n); val tx = FloatArray(n)
        for (i in 0 until n) {
            val fx = (xs + i + 0.5f) * res.kx + res.ox - 0.5f
            val f = floor(fx)
            tx[i] = fx - f
            ix0[i] = f.toInt().coerceIn(0, res.pw - 1)
            ix1[i] = (f.toInt() + 1).coerceIn(0, res.pw - 1)
        }
        val lg = d.logits
        for (y in ys until ye) {
            val fy = (y + 0.5f) * res.ky + res.oy - 0.5f
            val f = floor(fy)
            val ty = fy - f
            val r0 = f.toInt().coerceIn(0, res.ph - 1) * res.pw
            val r1 = (f.toInt() + 1).coerceIn(0, res.ph - 1) * res.pw
            val rowBase = y * w + xs
            for (i in 0 until n) {
                val t = tx[i]
                val top = lg[r0 + ix0[i]] * (1 - t) + lg[r0 + ix1[i]] * t
                val bot = lg[r1 + ix0[i]] * (1 - t) + lg[r1 + ix1[i]] * t
                if (top * (1 - ty) + bot * ty > 0f) {
                    val p = px[rowBase + i]
                    val rr = (((p shr 16) and 255) * inv + cr * a) / 255
                    val gg = (((p shr 8) and 255) * inv + cg * a) / 255
                    val bb = ((p and 255) * inv + cb * a) / 255
                    px[rowBase + i] = (0xFF shl 24) or (rr shl 16) or (gg shl 8) or bb
                }
            }
        }
    }
    out.setPixels(px, 0, w, 0, 0, w, h)

    // boxes + labels (sizes scale with the image)
    val canvas = Canvas(out)
    val unit = max(1f, min(w, h) / 480f)
    val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 2.5f * unit }
    val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    val text = Paint(Paint.ANTI_ALIAS_FLAG).apply { textSize = 14f * unit; typeface = Typeface.DEFAULT_BOLD }
    val fm = text.fontMetrics
    val th = fm.descent - fm.ascent
    val pad = 4f * unit
    for (d in res.dets) {
        val col = classColor(d.cls)
        boxPaint.color = col
        canvas.drawRect(d.x1, d.y1, d.x2, d.y2, boxPaint)
        val label = "${d.label} ${(d.score * 100).toInt()}%"
        val tw = text.measureText(label)
        var top = d.y1 - th - pad
        if (top < 0f) top = d.y1
        fill.color = col
        canvas.drawRect(d.x1, top, d.x1 + tw + 2 * pad, top + th + pad, fill)
        text.color = if (ColorUtils.calculateLuminance(col) > 0.5) Color.BLACK else Color.WHITE
        canvas.drawText(label, d.x1 + pad, top + pad / 2f - fm.ascent, text)
    }
    return out
}

// =====================================================================================
//  VIDEO HELPERS  (YUV decoder output -> bitmap, rotation)
// =====================================================================================
private fun rotateBmp(src: Bitmap, deg: Int): Bitmap {
    if (deg % 360 == 0) return src
    return Bitmap.createBitmap(src, 0, 0, src.width, src.height, Matrix().apply { postRotate(deg.toFloat()) }, true)
}

private fun planeBytes(b: ByteBuffer): ByteArray {
    val a = ByteArray(b.remaining()); b.duplicate().get(a); return a
}

/** YUV_420_888 -> ARGB, subsampled so the longest side is <= maxDim (plane data copied once -> fast). */
private fun yuvToBitmap(img: MImage, maxDim: Int): Bitmap {
    val crop = img.cropRect
    val w = crop.width(); val h = crop.height()
    val step = max(1, (max(w, h) + maxDim - 1) / maxDim)
    val ow = w / step; val oh = h / step
    val yP = img.planes[0]; val uP = img.planes[1]; val vP = img.planes[2]
    val yA = planeBytes(yP.buffer); val uA = planeBytes(uP.buffer); val vA = planeBytes(vP.buffer)
    val yRow = yP.rowStride; val yPix = yP.pixelStride
    val uvRow = uP.rowStride; val uvPix = uP.pixelStride
    val out = IntArray(ow * oh)
    var o = 0
    for (j in 0 until oh) {
        val sy = crop.top + j * step
        val yBase = sy * yRow
        val cBase = (sy shr 1) * uvRow
        for (i in 0 until ow) {
            val sx = crop.left + i * step
            val y = (yA[yBase + sx * yPix].toInt() and 0xFF) - 16
            val ci = cBase + (sx shr 1) * uvPix
            val u = (uA[ci].toInt() and 0xFF) - 128
            val v = (vA[ci].toInt() and 0xFF) - 128
            val yy = 298 * (if (y < 0) 0 else y)
            var r = (yy + 409 * v + 128) shr 8
            var g = (yy - 100 * u - 208 * v + 128) shr 8
            var b = (yy + 516 * u + 128) shr 8
            if (r < 0) r = 0 else if (r > 255) r = 255
            if (g < 0) g = 0 else if (g > 255) g = 255
            if (b < 0) b = 0 else if (b > 255) b = 255
            out[o++] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
    }
    return Bitmap.createBitmap(out, ow, oh, Bitmap.Config.ARGB_8888)
}

/**
 * SeekBar that only reacts when the THUMB is grabbed. Touches that start elsewhere are passed on,
 * so scrolling the page with a finger over a slider no longer changes its value.
 */
private class SafeSeekBar(context: android.content.Context) : SeekBar(context) {
    private var grabbed = false

    override fun onTouchEvent(e: MotionEvent): Boolean {
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                val span = (width - paddingLeft - paddingRight).coerceAtLeast(1)
                val rng = (getMax() - getMin()).coerceAtLeast(1)
                val cx = paddingLeft + span * (progress - getMin()).toFloat() / rng
                val reach = 28f * resources.displayMetrics.density
                grabbed = kotlin.math.abs(e.x - cx) <= reach
                if (!grabbed) return false
                parent?.requestDisallowInterceptTouchEvent(true)
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                if (!grabbed) return false
                val r = super.onTouchEvent(e)
                grabbed = false
                return r
            }
            else -> if (!grabbed) return false
        }
        return super.onTouchEvent(e)
    }
}

// =====================================================================================
//  ACTIVITY  (all UI is built in Kotlin, rotation-safe, buttons always visible)
// =====================================================================================
class MainActivity : ComponentActivity() {

    private enum class Mode { IMAGE, VIDEO, LIVE }
    private class Act(val label: () -> String, val color: Int, val enabled: () -> Boolean, val onClick: () -> Unit)
    private class CamEntry(val id: String, val label: String, val facing: Int)

    // ---------------- engine / state
    @Volatile private var segmenter: Segmenter? = null
    private val work = Executors.newSingleThreadExecutor()
    private var mode = Mode.IMAGE
    @Volatile private var conf = 0.30f
    @Volatile private var maskAlpha = 0.55f

    @Volatile private var stillSrc: Bitmap? = null
    @Volatile private var stillRes: SegResult? = null
    @Volatile private var shown: Bitmap? = null
    private val rerenderPending = AtomicBoolean(false)

    private var statusMsg = "Loading model…"
    private var statusLevel = 0
    private var metricsText = ""
    private var modelInfo = "Loading model…"

    // ---------------- video  (sequential MediaCodec decode, real-time clock, auto-play)
    private var videoUri: Uri? = null
    private var videoLoaded = false
    @Volatile private var videoDurUs = 0L            // 0 = unknown (still plays)
    @Volatile private var videoPosUs = 0L
    @Volatile private var videoPlaying = false       // frames are advancing
    @Volatile private var videoPaused = false
    @Volatile private var videoAlive = false         // decode thread is running
    @Volatile private var videoGen = 0
    @Volatile private var userSeeking = false
    @Volatile private var frameSkip = false          // false = "Original Speed", true = "Frame skip"
    @Volatile private var skipN = 2                  // analyse every N-th frame when frame skip is on
    @Volatile private var videoSkipped = 0

    // ---------------- live
    private var cameraProvider: ProcessCameraProvider? = null
    private var analysis: ImageAnalysis? = null
    private val camExecutor = Executors.newSingleThreadExecutor()
    private var cams: List<CamEntry> = emptyList()
    private var camIndex = 0
    @Volatile private var liveRunning = false
    private var liveLast = 0L
    private var liveFps = 0f

    // ---------------- views (rebuilt on rotation)
    private lateinit var imageView: ImageView
    private lateinit var placeholder: TextView
    private lateinit var fpsChip: TextView
    private lateinit var objChip: TextView
    private lateinit var subtitleTv: TextView
    private lateinit var statusTv: TextView
    private lateinit var statusDot: View
    private lateinit var metricsTv: TextView
    private lateinit var buttonsHost: LinearLayout
    private lateinit var confSeek: SeekBar
    private lateinit var alphaSeek: SeekBar
    private lateinit var videoRow: LinearLayout
    private lateinit var videoSeek: SeekBar
    private lateinit var videoTime: TextView
    private lateinit var camLabel: TextView
    private lateinit var pbOriginal: TextView
    private lateinit var pbSkip: TextView
    private lateinit var pbNRow: LinearLayout
    private lateinit var pbHint: TextView
    private var pbNViews: List<TextView> = emptyList()
    private var tabViews: List<TextView> = emptyList()
    private var actionViews: List<Pair<Act, TextView>> = emptyList()

    // ---------------- launchers
    private val pickImage = registerForActivityResult(ActivityResultContracts.GetContent()) { onImagePicked(it) }
    private val pickVideo = registerForActivityResult(ActivityResultContracts.GetContent()) { onVideoPicked(it) }
    private val camPerm = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) startLive() else setStatus("Camera permission denied", ERROR)
    }
    private var pendingSave: (() -> Unit)? = null
    private val storagePerm = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) pendingSave?.invoke() else setStatus("Storage permission denied", ERROR)
        pendingSave = null
    }

    // =================================================================== lifecycle
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = C_BLACK
        window.navigationBarColor = Color.WHITE
        setContentView(buildUi())
        loadModelAsync()
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        setContentView(buildUi())
        analysis?.targetRotation = displayRotation()
    }

    override fun onPause() {
        super.onPause()
        if (liveRunning) { stopLive(); setStatus("Camera released (app paused)", WARN) }
        if (videoPlaying) pauseVideo()
    }

    override fun onDestroy() {
        super.onDestroy()
        liveRunning = false; videoPlaying = false; videoAlive = false; videoGen++
        cameraProvider?.unbindAll()
        camExecutor.shutdown(); work.shutdown()
        segmenter?.close()
    }

    @Suppress("DEPRECATION")
    private fun displayRotation(): Int = windowManager.defaultDisplay.rotation

    private fun loadModelAsync() {
        thread(name = "model-load") {
            try {
                val s = Segmenter(applicationContext, MODEL_PATH, LABELS_PATH)
                segmenter = s
                modelInfo = "${MODEL_PATH} · input ${s.inW}×${s.inH} · ${s.labels.size} classes"
                runOnUiThread { subtitleTv.text = modelInfo; refreshButtons() }
                setStatus("Model ready — choose a mode and press a button", OK)
            } catch (t: Throwable) {
                Log.e("Seg", "model load failed", t)
                modelInfo = "Model failed to load"
                runOnUiThread { subtitleTv.text = modelInfo }
                setStatus("Model load failed: ${t.message}", ERROR)
            }
        }
    }

    // =================================================================== actions per mode
    private fun actionsFor(m: Mode): List<Act> = when (m) {
        Mode.IMAGE -> listOf(
            Act({ "🖼 Select" }, C_BLUE, { segmenter != null }, { pickImage.launch("image/*") }),
            Act({ "🧹 Clear" }, C_SLATE, { stillSrc != null }, { clearAll(); setStatus("Cleared", INFO) }),
            Act({ "💾 Save" }, C_GREEN, { shown != null }, { shown?.let { saveToGallery(it, "makers_seg") } })
        )
        Mode.VIDEO -> listOf(
            Act({ "🎞 Select" }, C_BLUE, { segmenter != null }, { pickVideo.launch("video/*") }),
            Act({ if (videoPlaying) "⏸ Pause" else "▶ Play" }, C_AMBER, { videoLoaded }, { togglePlay() }),
            Act({ "⏹ Stop" }, C_RED, { videoLoaded && (videoAlive || videoPosUs > 0) }, { stopVideo() }),
            Act({ "🧹 Clear" }, C_SLATE, { videoLoaded || stillSrc != null }, { clearAll(); setStatus("Cleared", INFO) })
        )
        Mode.LIVE -> listOf(
            Act({ "📷 Start" }, C_GREEN, { segmenter != null && !liveRunning }, { startLive() }),
            Act({ "🔄 Swap" }, C_INDIGO, { cams.size > 1 }, { swapCamera() }),
            Act({ "⏹ Stop" }, C_RED, { liveRunning }, { stopLive(); setStatus("Camera stopped", INFO) }),
            Act({ "🧹 Clear" }, C_SLATE, { liveRunning || shown != null }, { clearAll(); setStatus("Cleared", INFO) }),
            Act({ "📸 Capture" }, C_TEAL, { shown != null }, { shown?.let { saveToGallery(it, "makers_live") } }),
            Act({ "🔍 Rescan" }, C_VIOLET, { true }, { rescanCameras() })
        )
    }

    private fun modeColor(m: Mode) = when (m) { Mode.IMAGE -> C_BLUE; Mode.VIDEO -> C_VIOLET; Mode.LIVE -> C_ROSE }

    private fun switchMode(m: Mode) {
        if (m == mode) return
        clearAll()
        mode = m
        applyMode()
        setStatus(
            when (m) {
                Mode.IMAGE -> "Image mode — select a picture"
                Mode.VIDEO -> "Video mode — select a video (it starts playing automatically)"
                Mode.LIVE -> "Live mode — press Start (use Swap / Rescan for other cameras)"
            }, INFO
        )
        if (m == Mode.LIVE && cams.isEmpty()) rescanCameras(silent = true)
    }

    private fun clearAll() {
        stopLive()
        videoPlaying = false; videoPaused = false; videoAlive = false; videoGen++
        videoUri = null; videoLoaded = false; videoPosUs = 0; videoDurUs = 0; videoSkipped = 0
        stillSrc = null; stillRes = null; shown = null
        metricsText = ""
        runOnUiThread {
            imageView.setImageDrawable(null)
            updatePlaceholder()
            objChip.visibility = View.GONE
            fpsChip.text = "⚡ — FPS"
            metricsTv.text = ""
            videoSeek.progress = 0
            videoTime.text = "00:00 / 00:00"
            keepScreen(false)
            refreshButtons()
        }
    }

    // =================================================================== IMAGE
    private fun onImagePicked(uri: Uri?) {
        uri ?: return
        if (segmenter == null) { setStatus("Model not ready", WARN); return }
        setStatus("Loading image…", INFO)
        work.execute {
            try {
                val bmp = decodeImage(uri)
                stillSrc = bmp; stillRes = null
                processStill(true)
            } catch (t: Throwable) {
                Log.e("Seg", "image failed", t)
                setStatus("Image failed: ${t.message}", ERROR)
            }
        }
    }

    private fun decodeImage(uri: Uri): Bitmap {
        val src = ImageDecoder.createSource(contentResolver, uri)
        return ImageDecoder.decodeBitmap(src) { dec, info, _ ->
            dec.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            dec.isMutableRequired = true
            val m = max(info.size.width, info.size.height)
            if (m > MAX_IMAGE_SIDE) {
                val s = MAX_IMAGE_SIDE.toFloat() / m
                dec.setTargetSize((info.size.width * s).toInt().coerceAtLeast(1), (info.size.height * s).toInt().coerceAtLeast(1))
            }
        }
    }

    /** Runs on the work thread: (re)infer and/or re-render the current still frame. */
    private fun processStill(reinfer: Boolean) {
        val src = stillSrc ?: return
        val seg = segmenter ?: return
        var res = stillRes
        if (reinfer || res == null) { res = seg.segment(src, conf); stillRes = res }
        val out = renderResult(src, res, maskAlpha)
        publish(out, res, null)
        setStatus("${res.dets.size} object(s) · ${src.width}×${src.height} · conf ≥ ${"%.2f".format(conf)}", OK)
    }

    private fun requestStill(reinfer: Boolean) {
        if (stillSrc == null) return
        if (mode == Mode.LIVE || (mode == Mode.VIDEO && videoPlaying)) return
        if (reinfer) work.execute { processStill(true) }
        else if (rerenderPending.compareAndSet(false, true)) work.execute { rerenderPending.set(false); processStill(false) }
    }

    // =================================================================== VIDEO
    // Sequential decode (MediaExtractor + MediaCodec): needs NO duration and NO seeking, starts
    // automatically, and plays at the real speed. Two modes:
    //   Original Speed : a real-time clock; frames already too late are dropped BEFORE any heavy work
    //   Frame skip     : no clock; every N-th decoded frame is analysed (slower than real time, but
    //                    every analysed frame is shown until the video ends)
    private fun onVideoPicked(uri: Uri?) {
        uri ?: return
        if (segmenter == null) { setStatus("Model not ready", WARN); return }
        clearAll()
        videoUri = uri; videoLoaded = true
        runOnUiThread { videoTime.text = "00:00 / --:--"; refreshButtons() }
        startVideo(0L)                                  // auto-play right after selecting
    }

    private fun startVideo(startMs: Long) {
        val uri = videoUri ?: return
        val gen = ++videoGen
        videoPaused = false; videoPlaying = true; videoAlive = true; videoSkipped = 0
        videoPosUs = startMs * 1000
        keepScreen(true); refreshButtons(); setStatus("Playing…", OK)
        thread(name = "video-decoder", isDaemon = true) { videoLoop(uri, gen, startMs) }
    }

    private fun togglePlay() {
        if (!videoLoaded) return
        if (videoAlive) {
            if (videoPaused) {
                videoPaused = false; videoPlaying = true
                keepScreen(true); refreshButtons(); setStatus("Playing…", OK)
            } else pauseVideo()
        } else startVideo(0L)                           // stopped / finished -> from the start
    }

    private fun pauseVideo() {
        if (!videoAlive || videoPaused) return
        videoPaused = true; videoPlaying = false
        keepScreen(false); refreshButtons()
        setStatus("Paused at ${fmtTime(videoPosUs)}", INFO)
    }

    private fun stopVideo() {
        if (!videoLoaded) return
        videoGen++
        videoPlaying = false; videoPaused = false; videoAlive = false
        videoPosUs = 0
        runOnUiThread { videoSeek.progress = 0; videoTime.text = "00:00 / ${durText()}"; keepScreen(false); refreshButtons() }
        setStatus("Stopped", INFO)
    }

    private fun seekVideo(progress: Int) {
        if (!videoLoaded || videoDurUs <= 0) return
        val pos = (progress / 1000.0 * videoDurUs).toLong()
        startVideo(pos / 1000)                          // restart the decoder at that position
    }

    private fun setFrameSkip(on: Boolean) {
        frameSkip = on
        refreshPlayback()
        setStatus(
            if (on) "Frame skip ${skipN}x — every ${skipN}th frame is analysed (slower than real time)"
            else "Original Speed — real-time playback, late frames are dropped", INFO
        )
    }

    private fun setSkipN(n: Int) {
        skipN = n
        refreshPlayback()
        if (frameSkip) setStatus("Frame skip ${n}x — every ${n}th frame is analysed (slower than real time)", INFO)
    }

    private fun durText() = if (videoDurUs > 0) fmtTime(videoDurUs) else "--:--"

    private fun videoLoop(uri: Uri, gen: Int, startMs: Long) {
        val seg = segmenter
        if (seg == null) { videoAlive = false; videoPlaying = false; return }
        val ex = MediaExtractor()
        var codec: MediaCodec? = null
        var ended = false
        try {
            try { ex.setDataSource(this, uri, null) } catch (e: Exception) {
                contentResolver.openFileDescriptor(uri, "r")?.use { ex.setDataSource(it.fileDescriptor) } ?: throw e
            }
            var track = -1
            var found: MediaFormat? = null
            for (i in 0 until ex.trackCount) {
                val tf = ex.getTrackFormat(i)
                if ((tf.getString(MediaFormat.KEY_MIME) ?: "").startsWith("video/")) { track = i; found = tf; break }
            }
            val format = found ?: throw IllegalStateException("no video track found")
            ex.selectTrack(track)
            val mime = format.getString(MediaFormat.KEY_MIME) ?: throw IllegalStateException("bad video format")
            val rotation = if (format.containsKey("rotation-degrees")) format.getInteger("rotation-degrees") else 0
            videoDurUs = if (format.containsKey(MediaFormat.KEY_DURATION)) format.getLong(MediaFormat.KEY_DURATION) else 0L
            runOnUiThread { videoTime.text = "${fmtTime(videoPosUs)} / ${durText()}" }
            format.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)

            val dec = MediaCodec.createDecoderByType(mime)
            codec = dec
            dec.configure(format, null, null, 0)
            dec.start()
            if (startMs > 0) ex.seekTo(startMs * 1000, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)

            val info = MediaCodec.BufferInfo()
            var clockStart = 0L            // wall-clock instant at which media time 0 "would have" played
            var clockSet = false
            var pausedAt = 0L
            var lastTick = SystemClock.elapsedRealtime()
            var fps = 0f
            var skipped = 0
            var inputDone = false
            var idle = 0
            var decoded = 0L
            var usedSkip = false

            while (gen == videoGen && !ended) {
                if (videoPaused) {
                    if (pausedAt == 0L) pausedAt = SystemClock.elapsedRealtime()
                    Thread.sleep(30); continue
                }
                if (pausedAt != 0L) {
                    val t = SystemClock.elapsedRealtime()
                    clockStart += t - pausedAt; pausedAt = 0L; lastTick = t
                }

                if (!inputDone) {
                    val ii = dec.dequeueInputBuffer(5000)
                    if (ii >= 0) {
                        val buf = dec.getInputBuffer(ii)
                        val n = if (buf != null) ex.readSampleData(buf, 0) else -1
                        if (n < 0) {
                            dec.queueInputBuffer(ii, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            dec.queueInputBuffer(ii, 0, n, ex.sampleTime, 0)
                            ex.advance()
                        }
                    }
                }

                val oi = dec.dequeueOutputBuffer(info, 5000)
                if (oi < 0) { if (inputDone && ++idle > 200) ended = true; continue }
                idle = 0
                val eos = (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                val ptsMs = info.presentationTimeUs / 1000

                var frame: Bitmap? = null
                if (info.size > 0 && ptsMs >= startMs) {
                    decoded++
                    val n = if (frameSkip) skipN else 1
                    if (n > 1) {
                        // FRAME SKIP: no real-time clock, analyse every n-th decoded frame
                        usedSkip = true
                        if ((decoded - 1) % n != 0L) {
                            skipped++                                      // skipped by design (not even converted)
                        } else {
                            val img = dec.getOutputImage(oi)
                            if (img != null) {
                                try { frame = rotateBmp(yuvToBitmap(img, VIDEO_DECODE_SIDE), rotation) } finally { img.close() }
                            }
                        }
                    } else {
                        // ORIGINAL SPEED: real-time clock, late frames dropped before any heavy work
                        if (usedSkip) { clockSet = false; usedSkip = false }
                        val nowMs = SystemClock.elapsedRealtime()
                        if (!clockSet) { clockStart = nowMs - ptsMs; clockSet = true }
                        var wall = nowMs - clockStart
                        if (wall - ptsMs > DROP_LATE_MS) {
                            skipped++                                      // too late -> skip (almost free)
                        } else {
                            while (ptsMs > wall && gen == videoGen && !videoPaused) {   // early -> wait for its time
                                Thread.sleep(min(ptsMs - wall, 20L))
                                wall = SystemClock.elapsedRealtime() - clockStart
                            }
                            val img = dec.getOutputImage(oi)
                            if (img != null) {
                                try { frame = rotateBmp(yuvToBitmap(img, VIDEO_DECODE_SIDE), rotation) } finally { img.close() }
                            }
                        }
                    }
                }
                dec.releaseOutputBuffer(oi, false)

                val fr = frame
                if (fr != null && gen == videoGen) {
                    val res = seg.segment(fr, conf)
                    val out = renderResult(fr, res, maskAlpha)
                    if (gen != videoGen) break
                    val now = SystemClock.elapsedRealtime()
                    val inst = 1000f / max(1L, now - lastTick)
                    lastTick = now
                    fps = if (fps == 0f) inst else 0.85f * fps + 0.15f * inst
                    stillSrc = fr; stillRes = res
                    videoPosUs = ptsMs * 1000
                    videoSkipped = skipped
                    publish(out, res, fps)
                    updateVideoTime(videoPosUs)
                }
                if (eos) ended = true
            }
            if (ended && gen == videoGen) {
                videoPosUs = 0
                runOnUiThread {
                    videoSeek.progress = if (videoDurUs > 0) 1000 else 0
                    videoTime.text = "${durText()} / ${durText()}"
                }
                setStatus("Video finished — press Play to replay", OK)
            }
        } catch (e: InterruptedException) {
        } catch (t: Throwable) {
            Log.e("Seg", "video loop failed", t)
            if (gen == videoGen) setStatus("Video error: ${t.message ?: t.javaClass.simpleName}", ERROR)
        } finally {
            try { codec?.stop() } catch (_: Throwable) {}
            try { codec?.release() } catch (_: Throwable) {}
            try { ex.release() } catch (_: Throwable) {}
            if (gen == videoGen) {
                videoAlive = false; videoPlaying = false; videoPaused = false
                keepScreen(false); refreshButtons()
            }
        }
    }

    private fun updateVideoTime(pos: Long) = runOnUiThread {
        videoTime.text = "${fmtTime(pos)} / ${durText()}"
        if (!userSeeking && videoDurUs > 0) videoSeek.progress = (pos * 1000 / videoDurUs).toInt().coerceIn(0, 1000)
    }

    private fun fmtTime(us: Long): String {
        val s = (us / 1_000_000).coerceAtLeast(0)
        return "%02d:%02d".format(s / 60, s % 60)
    }

    // =================================================================== LIVE
    private fun hasCamPermission() =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    private fun getProvider(cb: (ProcessCameraProvider) -> Unit) {
        cameraProvider?.let { cb(it); return }
        val f = ProcessCameraProvider.getInstance(this)
        f.addListener({
            try { cameraProvider = f.get(); cb(cameraProvider!!) }
            catch (t: Throwable) { setStatus("Camera init failed: ${t.message}", ERROR) }
        }, ContextCompat.getMainExecutor(this))
    }

    @OptIn(ExperimentalCamera2Interop::class)
    private fun scanCameras(then: () -> Unit) {
        getProvider { p ->
            val list = ArrayList<CamEntry>()
            for (info in p.availableCameraInfos) {
                val id = runCatching { Camera2CameraInfo.from(info).cameraId }.getOrNull() ?: continue
                if (list.any { it.id == id }) continue
                val facing = runCatching { info.lensFacing }.getOrDefault(CameraSelector.LENS_FACING_UNKNOWN)
                val kind = when (facing) {
                    CameraSelector.LENS_FACING_BACK -> "Back"
                    CameraSelector.LENS_FACING_FRONT -> "Front"
                    CameraSelector.LENS_FACING_EXTERNAL -> "USB/External"
                    else -> "Camera"
                }
                list.add(CamEntry(id, "$kind (id $id)", facing))
            }
            cams = list
            then()
        }
    }

    private fun rescanCameras(silent: Boolean = false) {
        val prev = cams.getOrNull(camIndex)?.id
        scanCameras {
            camIndex = cams.indexOfFirst { it.id == prev }.takeIf { it >= 0 } ?: 0
            updateCamLabel(); refreshButtons()
            if (!silent) setStatus(if (cams.isEmpty()) "No cameras found" else "Found ${cams.size} camera(s)", if (cams.isEmpty()) WARN else OK)
            if (liveRunning && cams.isNotEmpty()) bindLive()
        }
    }

    private fun updateCamLabel() = runOnUiThread {
        camLabel.text = if (cams.isEmpty()) "📷 Camera: not scanned yet (press Start or Rescan)"
        else "📷 Camera ${camIndex + 1}/${cams.size}: ${cams[camIndex].label}"
    }

    private fun startLive() {
        if (liveRunning) return
        if (segmenter == null) { setStatus("Model not ready", WARN); return }
        if (!hasCamPermission()) { camPerm.launch(Manifest.permission.CAMERA); return }
        if (cams.isEmpty()) {
            scanCameras {
                updateCamLabel()
                if (cams.isEmpty()) setStatus("No cameras found", ERROR) else bindLive()
            }
        } else bindLive()
    }

    @OptIn(ExperimentalCamera2Interop::class)
    private fun bindLive() {
        val cam = cams.getOrNull(camIndex) ?: return
        getProvider { p ->
            try {
                p.unbindAll()
                val selector = CameraSelector.Builder().addCameraFilter(CameraFilter { infos ->
                    infos.filter { runCatching { Camera2CameraInfo.from(it).cameraId }.getOrNull() == cam.id }
                }).build()
                val rs = ResolutionSelector.Builder().setResolutionStrategy(
                    ResolutionStrategy(Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)
                ).build()
                val a = ImageAnalysis.Builder()
                    .setResolutionSelector(rs)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .setTargetRotation(displayRotation())
                    .build()
                liveFps = 0f; liveLast = 0L
                a.setAnalyzer(camExecutor) { proxy -> analyze(proxy, cam) }
                p.bindToLifecycle(this, selector, a)
                analysis = a
                liveRunning = true
                keepScreen(true); updateCamLabel(); refreshButtons()
                setStatus("Live: ${cam.label}", OK)
            } catch (t: Throwable) {
                Log.e("Seg", "bind failed", t)
                liveRunning = false
                refreshButtons()
                setStatus("Cannot open ${cam.label}: ${t.message}", ERROR)
            }
        }
    }

    private fun analyze(proxy: ImageProxy, cam: CamEntry) {
        try {
            val seg = segmenter
            if (!liveRunning || seg == null) return
            val raw = proxy.toBitmap()
            // ROTATION FIX: rotate the frame by rotationDegrees so it is always upright,
            // and mirror front cameras. Result is shown in our own ImageView (no PreviewView).
            val m = Matrix()
            val rot = proxy.imageInfo.rotationDegrees
            if (rot != 0) m.postRotate(rot.toFloat())
            if (cam.facing == CameraSelector.LENS_FACING_FRONT) m.postScale(-1f, 1f)
            val bmp = if (m.isIdentity) raw else Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true)
            val res = seg.segment(bmp, conf)
            val out = renderResult(bmp, res, maskAlpha)
            if (!liveRunning) return
            val now = SystemClock.elapsedRealtime()
            if (liveLast != 0L) {
                val inst = 1000f / max(1L, now - liveLast)
                liveFps = if (liveFps == 0f) inst else liveFps * 0.85f + inst * 0.15f
            }
            liveLast = now
            publish(out, res, liveFps)
        } catch (t: Throwable) {
            Log.e("Seg", "analyze failed", t)
        } finally {
            proxy.close()
        }
    }

    private fun stopLive() {
        val was = liveRunning
        liveRunning = false
        if (was || analysis != null) {
            runCatching { analysis?.clearAnalyzer() }
            runCatching { cameraProvider?.unbindAll() }
            analysis = null
        }
        runOnUiThread { keepScreen(false); refreshButtons() }
    }

    private fun swapCamera() {
        if (cams.size < 2) return
        camIndex = (camIndex + 1) % cams.size
        updateCamLabel()
        if (liveRunning) bindLive() else setStatus("Selected ${cams[camIndex].label}", INFO)
    }

    // =================================================================== SAVE
    private fun saveToGallery(bmp: Bitmap, prefix: String) {
        if (Build.VERSION.SDK_INT < 29 &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.WRITE_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED
        ) {
            pendingSave = { saveToGallery(bmp, prefix) }
            storagePerm.launch(Manifest.permission.WRITE_EXTERNAL_STORAGE)
            return
        }
        thread(name = "save") {
            try {
                val name = "${prefix}_${SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())}.jpg"
                val cv = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, name)
                    put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                    if (Build.VERSION.SDK_INT >= 29) {
                        put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/MakersYOLO")
                        put(MediaStore.Images.Media.IS_PENDING, 1)
                    }
                }
                val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv)
                    ?: throw IOException("MediaStore insert failed")
                contentResolver.openOutputStream(uri)!!.use { bmp.compress(Bitmap.CompressFormat.JPEG, 95, it) }
                if (Build.VERSION.SDK_INT >= 29) {
                    cv.clear(); cv.put(MediaStore.Images.Media.IS_PENDING, 0)
                    contentResolver.update(uri, cv, null, null)
                }
                setStatus("Saved: Pictures/MakersYOLO/$name", OK)
                runOnUiThread { Toast.makeText(this, "Saved to gallery", Toast.LENGTH_SHORT).show() }
            } catch (t: Throwable) {
                setStatus("Save failed: ${t.message}", ERROR)
            }
        }
    }

    // =================================================================== UI plumbing
    private fun publish(out: Bitmap, res: SegResult, fps: Float?) = runOnUiThread {
        shown = out
        imageView.setImageBitmap(out)
        placeholder.visibility = View.GONE
        objChip.visibility = View.VISIBLE
        objChip.text = "🎯 ${res.dets.size}"
        metricsText = "pre ${res.preMs} · inf ${res.infMs} · post ${res.postMs} ms"
        metricsTv.text = metricsText
        if (fps != null) {
            val sk = if (mode == Mode.VIDEO && videoSkipped > 0) "  ⏭ $videoSkipped" else ""
            fpsChip.text = "⚡ %.1f FPS$sk".format(fps)
        }
        refreshButtons()
    }

    private fun setStatus(msg: String, level: Int = INFO) {
        statusMsg = msg; statusLevel = level
        runOnUiThread { applyStatus() }
    }

    private fun applyStatus() {
        if (!::statusTv.isInitialized) return
        statusTv.text = statusMsg
        statusDot.background = GradientDrawable().apply {
            shape = GradientDrawable.OVAL
            setColor(when (statusLevel) { OK -> C_GREEN; WARN -> C_AMBER; ERROR -> C_RED; else -> C_CYAN })
        }
    }

    private fun keepScreen(on: Boolean) = runOnUiThread {
        if (on) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }

    private fun refreshButtons() {
        if (android.os.Looper.myLooper() != android.os.Looper.getMainLooper()) { runOnUiThread { refreshButtons() }; return }
        for ((act, tv) in actionViews) {
            val en = act.enabled()
            tv.text = act.label()
            tv.isEnabled = en
            tv.alpha = if (en) 1f else 0.35f
        }
    }

    private fun updatePlaceholder() {
        placeholder.text = when (mode) {
            Mode.IMAGE -> "🖼\nTap “Select” to choose an image"
            Mode.VIDEO -> "🎞\nTap “Select” to choose a video"
            Mode.LIVE -> "📷\nTap “Start” to open the camera"
        }
        placeholder.visibility = if (shown == null) View.VISIBLE else View.GONE
    }

    private fun styleChip(t: TextView, selected: Boolean) {
        t.background = round(if (selected) C_VIOLET else C_PANEL2, 10)
        t.setTextColor(if (selected) Color.WHITE else C_MUTED)
    }

    private fun refreshPlayback() = runOnUiThread {
        if (!::pbOriginal.isInitialized) return@runOnUiThread
        styleChip(pbOriginal, !frameSkip)
        styleChip(pbSkip, frameSkip)
        val opts = listOf(2, 3, 5)
        pbNViews.forEachIndexed { i, v -> styleChip(v, skipN == opts[i]) }
        pbNRow.visibility = if (frameSkip) View.VISIBLE else View.GONE
        pbHint.visibility = if (frameSkip) View.VISIBLE else View.GONE
        pbHint.text = "Analyses every ${skipN}th frame. Runs slower than real time; each analysed frame stays on screen until the video ends."
    }

    // ---- mode / buttons layout (3 -> 1 row, 4 -> 2+2, 6 -> 3+3)
    private fun applyMode() {
        tabViews.forEachIndexed { i, t ->
            val m = Mode.values()[i]
            val sel = m == mode
            t.background = round(if (sel) modeColor(m) else Color.TRANSPARENT, 12)
            t.setTextColor(if (sel) Color.WHITE else C_MUTED)
        }
        videoRow.visibility = if (mode == Mode.VIDEO) View.VISIBLE else View.GONE
        camLabel.visibility = if (mode == Mode.LIVE) View.VISIBLE else View.GONE
        fpsChip.visibility = if (mode == Mode.IMAGE) View.GONE else View.VISIBLE
        updateCamLabel()
        updatePlaceholder()
        refreshPlayback()
        rebuildButtons()
    }

    private fun rebuildButtons() {
        buttonsHost.removeAllViews()
        val acts = actionsFor(mode)
        val rows = if (acts.size <= 3) 1 else 2
        val perRow = ceil(acts.size / rows.toDouble()).toInt()
        val views = ArrayList<Pair<Act, TextView>>()
        for (r in 0 until rows) {
            val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
            for (a in acts.drop(r * perRow).take(perRow)) {
                val b = TextView(this).apply {
                    text = a.label(); textSize = 13.5f; typeface = Typeface.DEFAULT_BOLD
                    setTextColor(Color.WHITE); gravity = Gravity.CENTER; maxLines = 1
                    ellipsize = android.text.TextUtils.TruncateAt.END
                    background = RippleDrawable(ColorStateList.valueOf(0x44FFFFFF), round(a.color, 14), null)
                    isClickable = true; isFocusable = true
                    setOnClickListener { a.onClick() }
                }
                row.addView(b, LinearLayout.LayoutParams(0, dp(50), 1f).apply { setMargins(dp(4), dp(4), dp(4), dp(4)) })
                views.add(a to b)
            }
            buttonsHost.addView(row, LinearLayout.LayoutParams(-1, -2))
        }
        actionViews = views
        refreshButtons()
    }

    // =================================================================== UI builder
    private fun buildUi(): View {
        val landscape = resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE
        val screenH = resources.displayMetrics.heightPixels

        // ---- header
        val header = vbox(C_BLACK, 18, dp(14)).apply {
            addView(TextView(context).apply {
                text = "📟 Makers - YOLO Segmentation TFLite"
                textSize = 17f; typeface = Typeface.DEFAULT_BOLD; setTextColor(Color.WHITE)
            })
            subtitleTv = TextView(context).apply { textSize = 11.5f; setTextColor(C_CYAN); text = modelInfo }
            addView(subtitleTv, LinearLayout.LayoutParams(-2, -2).apply { topMargin = dp(3) })
        }

        // ---- tabs
        val tabs = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            background = round(C_BLACK, 16); setPadding(dp(4), dp(4), dp(4), dp(4))
        }
        tabViews = Mode.values().map { m ->
            TextView(this).apply {
                text = when (m) { Mode.IMAGE -> "🖼 Image"; Mode.VIDEO -> "🎞 Video"; Mode.LIVE -> "📷 Live" }
                textSize = 14f; typeface = Typeface.DEFAULT_BOLD; gravity = Gravity.CENTER
                setOnClickListener { switchMode(m) }
            }.also { tabs.addView(it, LinearLayout.LayoutParams(0, dp(42), 1f).apply { setMargins(dp(2), 0, dp(2), 0) }) }
        }

        // ---- display
        imageView = ImageView(this).apply { scaleType = ImageView.ScaleType.FIT_CENTER }
        placeholder = TextView(this).apply {
            gravity = Gravity.CENTER; setTextColor(C_MUTED); textSize = 15f
            setLineSpacing(0f, 1.2f)
        }
        fpsChip = chip(C_GREEN).apply { text = "⚡ — FPS" }
        objChip = chip(C_CYAN).apply { visibility = View.GONE }
        val frame = FrameLayout(this).apply {
            background = round(C_BLACK, 18)
            clipToOutline = true; outlineProvider = ViewOutlineProvider.BACKGROUND
            addView(imageView, FrameLayout.LayoutParams(-1, -1))
            addView(placeholder, FrameLayout.LayoutParams(-1, -1))
            addView(fpsChip, FrameLayout.LayoutParams(-2, -2, Gravity.TOP or Gravity.START).apply { setMargins(dp(10), dp(10), 0, 0) })
            addView(objChip, FrameLayout.LayoutParams(-2, -2, Gravity.TOP or Gravity.END).apply { setMargins(0, dp(10), dp(10), 0) })
        }

        // ---- controls
        val controls = vbox(C_BLACK, 18, dp(14))
        controls.addView(sliderRow("🎯 Confidence", C_CYAN, 5, 95, (conf * 100).toInt(), { "%.2f".format(it / 100f) },
            onChange = { p, user -> if (user) conf = p / 100f }, onStop = { requestStill(true) }
        ).also { confSeek = it.second }.first)
        controls.addView(sliderRow("🎨 Mask opacity", C_PINK, 0, 100, (maskAlpha * 100).toInt(), { "$it%" },
            onChange = { p, user -> if (user) { maskAlpha = p / 100f; requestStill(false) } }, onStop = { requestStill(false) }
        ).also { alphaSeek = it.second }.first, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(14) })

        videoTime = TextView(this).apply { textSize = 12f; setTextColor(C_VIOLET.lighten()); text = "00:00 / 00:00" }
        videoSeek = SafeSeekBar(this).apply {
            max = 1000; tint(C_VIOLET)
            setPadding(dp(16), dp(10), dp(16), dp(10))
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(s: SeekBar?, p: Int, fromUser: Boolean) {}
                override fun onStartTrackingTouch(s: SeekBar?) { userSeeking = true }
                override fun onStopTrackingTouch(s: SeekBar?) { userSeeking = false; seekVideo(s?.progress ?: 0) }
            })
        }

        // playback mode (video tab): Original Speed | Frame skip  (+ 2x / 3x / 5x)
        pbOriginal = pill("Original Speed") { setFrameSkip(false) }
        pbSkip = pill("Frame skip") { setFrameSkip(true) }
        val modeRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            addView(pbOriginal, LinearLayout.LayoutParams(0, dp(40), 1f).apply { rightMargin = dp(4) })
            addView(pbSkip, LinearLayout.LayoutParams(0, dp(40), 1f).apply { leftMargin = dp(4) })
        }
        pbNViews = listOf(2, 3, 5).map { n -> pill("${n}x") { setSkipN(n) } }
        pbNRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            pbNViews.forEachIndexed { i, v ->
                addView(v, LinearLayout.LayoutParams(0, dp(38), 1f).apply {
                    leftMargin = if (i == 0) 0 else dp(4); rightMargin = if (i == pbNViews.size - 1) 0 else dp(4)
                })
            }
        }
        pbHint = TextView(this).apply { textSize = 11f; setTextColor(C_MUTED) }

        videoRow = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(TextView(context).apply { text = "🎞 Timeline"; textSize = 13f; setTextColor(Color.WHITE); typeface = Typeface.DEFAULT_BOLD })
            addView(videoSeek, LinearLayout.LayoutParams(-1, dp(44)))
            addView(videoTime)
            addView(TextView(context).apply { text = "⏱ Playback mode"; textSize = 13f; setTextColor(Color.WHITE); typeface = Typeface.DEFAULT_BOLD },
                LinearLayout.LayoutParams(-2, -2).apply { topMargin = dp(12); bottomMargin = dp(6) })
            addView(modeRow, LinearLayout.LayoutParams(-1, -2))
            addView(TextView(context).apply { text = "Analyse every N-th frame"; textSize = 11.5f; setTextColor(C_MUTED) },
                LinearLayout.LayoutParams(-2, -2).apply { topMargin = dp(8); bottomMargin = dp(4) })
            addView(pbNRow, LinearLayout.LayoutParams(-1, -2))
            addView(pbHint, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(6) })
        }
        controls.addView(videoRow, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(14) })
        camLabel = TextView(this).apply { textSize = 12.5f; setTextColor(C_AMBER); typeface = Typeface.DEFAULT_BOLD }
        controls.addView(camLabel, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10) })

        // ---- bottom: action buttons (never scroll) + status bar
        buttonsHost = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        statusDot = View(this)
        statusTv = TextView(this).apply {
            textSize = 12.5f; setTextColor(Color.WHITE); maxLines = 2
            ellipsize = android.text.TextUtils.TruncateAt.END
        }
        metricsTv = TextView(this).apply { textSize = 11f; setTextColor(C_CYAN); typeface = Typeface.MONOSPACE; gravity = Gravity.END }
        val statusBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
            background = round(C_BLACK, 14); setPadding(dp(12), dp(9), dp(12), dp(9))
            addView(statusDot, LinearLayout.LayoutParams(dp(10), dp(10)).apply { rightMargin = dp(10) })
            addView(statusTv, LinearLayout.LayoutParams(0, -2, 1f))
            addView(metricsTv, LinearLayout.LayoutParams(-2, -2).apply { leftMargin = dp(8) })
        }
        val bottom = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.WHITE); elevation = dp(8).toFloat()
            setPadding(dp(8), dp(6), dp(8), dp(8))
            addView(buttonsHost, LinearLayout.LayoutParams(-1, -2))
            addView(statusBar, LinearLayout.LayoutParams(-1, -2).apply { setMargins(dp(4), dp(4), dp(4), 0) })
        }

        // ---- assemble (portrait: column, landscape: display | controls)
        val root = LinearLayout(this).apply { setBackgroundColor(C_BG) }
        fun scrollOf(vararg items: Pair<View, LinearLayout.LayoutParams>) = ScrollView(this).apply {
            isVerticalScrollBarEnabled = false
            addView(LinearLayout(context).apply {
                orientation = LinearLayout.VERTICAL; setPadding(dp(12), dp(10), dp(12), dp(8))
                items.forEach { addView(it.first, it.second) }
            })
        }
        val gap = { LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10) } }
        if (!landscape) {
            root.orientation = LinearLayout.VERTICAL
            val h = (screenH * 0.36f).toInt().coerceAtLeast(dp(200))
            root.addView(
                scrollOf(
                    header to LinearLayout.LayoutParams(-1, -2),
                    tabs to gap(),
                    frame to LinearLayout.LayoutParams(-1, h).apply { topMargin = dp(10) },
                    controls to gap()
                ), LinearLayout.LayoutParams(-1, 0, 1f)
            )
            root.addView(bottom, LinearLayout.LayoutParams(-1, -2))
        } else {
            root.orientation = LinearLayout.HORIZONTAL
            root.addView(frame, LinearLayout.LayoutParams(0, -1, 1.25f).apply { setMargins(dp(12), dp(12), 0, dp(12)) })
            val right = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
            right.addView(
                scrollOf(header to LinearLayout.LayoutParams(-1, -2), tabs to gap(), controls to gap()),
                LinearLayout.LayoutParams(-1, 0, 1f)
            )
            right.addView(bottom, LinearLayout.LayoutParams(-1, -2))
            root.addView(right, LinearLayout.LayoutParams(0, -1, 1f))
        }

        // ---- restore state into the freshly built views
        confSeek.progress = (conf * 100).toInt()
        alphaSeek.progress = (maskAlpha * 100).toInt()
        metricsTv.text = metricsText
        shown?.let { imageView.setImageBitmap(it); objChip.visibility = View.VISIBLE }
        if (videoLoaded) {
            videoTime.text = "${fmtTime(videoPosUs)} / ${durText()}"
            if (videoDurUs > 0) videoSeek.progress = (videoPosUs * 1000 / videoDurUs).toInt().coerceIn(0, 1000)
        }
        applyMode()
        applyStatus()
        return root
    }

    // ---- small view helpers
    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    private fun round(color: Int, radiusDp: Int) = GradientDrawable().apply {
        setColor(color); cornerRadius = dp(radiusDp).toFloat()
    }

    private fun vbox(color: Int, radiusDp: Int, pad: Int) = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL; background = round(color, radiusDp); setPadding(pad, pad, pad, pad)
    }

    private fun chip(textColor: Int) = TextView(this).apply {
        textSize = 12.5f; typeface = Typeface.DEFAULT_BOLD; setTextColor(textColor)
        background = round(0xB0000000.toInt(), 10); setPadding(dp(9), dp(4), dp(9), dp(4))
    }

    private fun pill(label: String, onClick: () -> Unit) = TextView(this).apply {
        text = label; textSize = 12.5f; typeface = Typeface.DEFAULT_BOLD; gravity = Gravity.CENTER
        setOnClickListener { onClick() }
    }

    private fun Int.lighten(): Int = ColorUtils.blendARGB(this, Color.WHITE, 0.45f)

    private fun SeekBar.tint(c: Int) {
        progressTintList = ColorStateList.valueOf(c)
        thumbTintList = ColorStateList.valueOf(c)
        progressBackgroundTintList = ColorStateList.valueOf(C_PANEL2)
    }

    /** Slider with a tall (44dp) row; it only reacts when the thumb itself is dragged (see SafeSeekBar). */
    private fun sliderRow(
        title: String, accent: Int, min: Int, max: Int, value: Int, fmt: (Int) -> String,
        onChange: (Int, Boolean) -> Unit, onStop: () -> Unit
    ): Pair<View, SeekBar> {
        val valueTv = TextView(this).apply {
            textSize = 13f; typeface = Typeface.DEFAULT_BOLD; setTextColor(accent); text = fmt(value)
        }
        val seek = SafeSeekBar(this).apply {
            this.min = min; this.max = max; progress = value; tint(accent)
            setPadding(dp(16), dp(10), dp(16), dp(10))
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(s: SeekBar?, p: Int, fromUser: Boolean) {
                    valueTv.text = fmt(p); onChange(p, fromUser)
                }
                override fun onStartTrackingTouch(s: SeekBar?) {}
                override fun onStopTrackingTouch(s: SeekBar?) { onStop() }
            })
        }
        val titleRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            addView(TextView(context).apply { text = title; textSize = 13f; setTextColor(Color.WHITE); typeface = Typeface.DEFAULT_BOLD },
                LinearLayout.LayoutParams(0, -2, 1f))
            addView(valueTv)
        }
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(titleRow); addView(seek, LinearLayout.LayoutParams(-1, dp(44)))
        }
        return box to seek
    }

    companion object {
        private const val INFO = 0
        private const val OK = 1
        private const val WARN = 2
        private const val ERROR = 3
    }
}