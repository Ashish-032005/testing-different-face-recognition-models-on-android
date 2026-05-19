package com.example.facedetection.models

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min

class MTCNNDetector(context: Context) : FaceDetector {

    override var isReady: Boolean = false
        private set
    override var initializationError: String? = null
        private set

    private val pNet: Interpreter?
    private val rNet: Interpreter?
    private val oNet: Interpreter?

    private val minFaceSize = 80f
    private val factor = 0.6f
    private val pThreshold = 0.5f   // lowered for diagnostic
    private val rThreshold = 0.6f
    private val oThreshold = 0.6f

    private var pClsIdx = 0
    private var pRegIdx = 1
    private var pClsChannels = 2

    // Diagnostic counters
    private var frameCount = 0

    init {
        var p: Interpreter? = null
        var r: Interpreter? = null
        var o: Interpreter? = null
        try {
            val opts = Interpreter.Options().apply { numThreads = 4 }
            p = Interpreter(FileUtil.loadMappedFile(context, "pnet.tflite"), opts)
            r = Interpreter(FileUtil.loadMappedFile(context, "rnet.tflite"), opts)
            o = Interpreter(FileUtil.loadMappedFile(context, "onet.tflite"), opts)

            // === LOG ALL TENSOR SHAPES ===
            Log.d(TAG, "=== MTCNN model inspection ===")
            for ((name, itp) in listOf("PNet" to p, "RNet" to r, "ONet" to o)) {
                Log.d(TAG, "--- $name ---")
                Log.d(TAG, "  Input[0] shape: ${itp.getInputTensor(0).shape().toList()}")
                Log.d(TAG, "  Output count: ${itp.outputTensorCount}")
                for (i in 0 until itp.outputTensorCount) {
                    Log.d(TAG, "  Output[$i] shape: ${itp.getOutputTensor(i).shape().toList()}")
                }
            }
            Log.d(TAG, "=== end inspection ===")

            // Identify P-Net outputs
            val n = p.outputTensorCount
            for (i in 0 until n) {
                val shape = p.getOutputTensor(i).shape()
                val last = shape.last()
                if (last == 4) {
                    pRegIdx = i
                } else {
                    pClsIdx = i
                    pClsChannels = last
                }
            }
            Log.d(TAG, "PNet: clsIdx=$pClsIdx (channels=$pClsChannels), regIdx=$pRegIdx")
            isReady = true
        } catch (e: Exception) {
            initializationError = "MTCNN: place pnet/rnet/onet.tflite in assets/. (${e.message})"
            Log.e(TAG, "MTCNN init failed", e)
        }
        pNet = p; rNet = r; oNet = o
    }

    private data class Box(
        var x1: Float, var y1: Float, var x2: Float, var y2: Float,
        var score: Float,
        var reg: FloatArray = FloatArray(4),
        var landmarks: FloatArray = FloatArray(10)
    )

    override fun detect(bitmap: Bitmap): List<DetectedFace> {
        if (!isReady) return emptyList()
        frameCount++
        val verbose = frameCount % 30 == 1  // log every ~30 frames

        val w = bitmap.width
        val h = bitmap.height
        val minLen = min(w, h).toFloat()
        var scale = 12f / minFaceSize
        var curLen = minLen * scale

        val allBoxes = mutableListOf<Box>()
        var pyramidLevels = 0
        try {
            while (curLen >= 12f) {
                val sw = ceil(w * scale).toInt()
                val sh = ceil(h * scale).toInt()
                if (sw < 12 || sh < 12) break
                val scaled = Bitmap.createScaledBitmap(bitmap, sw, sh, true)
                val stageBoxes = runPNet(scaled, scale)
                allBoxes.addAll(stageBoxes)
                pyramidLevels++
                scale *= factor
                curLen *= factor
            }
        } catch (e: Exception) {
            Log.e(TAG, "P-Net pyramid failed: ${e.message}", e)
            return emptyList()
        }

        if (verbose) Log.d(TAG, "Frame $frameCount: ${pyramidLevels} pyramid levels, ${allBoxes.size} P-Net candidates")

        if (allBoxes.isEmpty()) return emptyList()

        var boxes = nms(allBoxes, 0.7f, "union")
        boxes = calibrate(boxes)
        boxes = toSquare(boxes)
        if (verbose) Log.d(TAG, "After P-Net NMS+calibrate: ${boxes.size} boxes")

        boxes = runRNet(bitmap, boxes)
        if (verbose) Log.d(TAG, "After R-Net: ${boxes.size} boxes")
        if (boxes.isEmpty()) return emptyList()
        boxes = nms(boxes, 0.7f, "union")
        boxes = calibrate(boxes)
        boxes = toSquare(boxes)

        boxes = runONet(bitmap, boxes)
        if (verbose) Log.d(TAG, "After O-Net: ${boxes.size} boxes")
        if (boxes.isEmpty()) return emptyList()
        boxes = calibrate(boxes)
        boxes = nms(boxes, 0.7f, "min")

        return boxes.map { b ->
            val landmarks = mutableListOf<Landmark>()
            val bw = b.x2 - b.x1
            val bh = b.y2 - b.y1
            val types = arrayOf(
                LandmarkType.LEFT_EYE, LandmarkType.RIGHT_EYE,
                LandmarkType.NOSE, LandmarkType.MOUTH_LEFT, LandmarkType.MOUTH_RIGHT
            )
            for (i in 0 until 5) {
                val lx = b.x1 + b.landmarks[i] * bw
                val ly = b.y1 + b.landmarks[i + 5] * bh
                landmarks.add(Landmark(lx, ly, types[i]))
            }
            DetectedFace(
                boundingBox = RectF(b.x1, b.y1, b.x2, b.y2),
                landmarks = landmarks,
                confidence = b.score
            )
        }
    }

    private fun runPNet(scaled: Bitmap, scale: Float): List<Box> {
        val itp = pNet ?: return emptyList()
        val sw = scaled.width
        val sh = scaled.height
        itp.resizeInput(0, intArrayOf(1, sh, sw, 3))
        itp.allocateTensors()

        val input = bitmapToBuffer(scaled, sw, sh)
        val outputs = HashMap<Int, Any>()
        for (i in 0 until itp.outputTensorCount) {
            val s = itp.getOutputTensor(i).shape()
            outputs[i] = alloc4D(s)
        }
        itp.runForMultipleInputsOutputs(arrayOf<Any>(input), outputs)

        @Suppress("UNCHECKED_CAST")
        val cls = outputs[pClsIdx] as Array<Array<Array<FloatArray>>>
        @Suppress("UNCHECKED_CAST")
        val reg = outputs[pRegIdx] as Array<Array<Array<FloatArray>>>

        val oH = cls[0].size
        val oW = cls[0][0].size

        // Diagnostic: log min/max score on first scale
        if (scale > 0.29f && scale < 0.31f) {
            var minS = Float.MAX_VALUE; var maxS = -Float.MAX_VALUE
            for (y in 0 until oH) for (x in 0 until oW) {
                val s = if (pClsChannels >= 2) cls[0][y][x][1] else cls[0][y][x][0]
                if (s < minS) minS = s
                if (s > maxS) maxS = s
            }
            if (frameCount % 30 == 1) {
                Log.d(TAG, "PNet scores at scale=$scale: min=$minS max=$maxS (threshold=$pThreshold)")
            }
        }

        val boxes = mutableListOf<Box>()
        val stride = 2
        val cellSize = 12
        for (y in 0 until oH) {
            for (x in 0 until oW) {
                val score = if (pClsChannels >= 2) cls[0][y][x][1] else cls[0][y][x][0]
                if (score < pThreshold) continue
                val x1 = (stride * x + 1f) / scale
                val y1 = (stride * y + 1f) / scale
                val x2 = (stride * x + cellSize) / scale
                val y2 = (stride * y + cellSize) / scale
                boxes.add(Box(x1, y1, x2, y2, score, reg[0][y][x].copyOf()))
            }
        }
        return nms(boxes, 0.5f, "union")
    }

    private fun runRNet(src: Bitmap, boxes: List<Box>): List<Box> {
        val itp = rNet ?: return emptyList()
        if (boxes.isEmpty()) return emptyList()
        val result = mutableListOf<Box>()

        var clsIdx = 0; var regIdx = 1; var clsCh = 2
        for (i in 0 until itp.outputTensorCount) {
            val s = itp.getOutputTensor(i).shape()
            val last = s.last()
            if (last == 4) regIdx = i else { clsIdx = i; clsCh = last }
        }

        for (b in boxes) {
            val input = ByteBuffer.allocateDirect(4 * 24 * 24 * 3).order(ByteOrder.nativeOrder())
            fillCropToBuffer(src, b, 24, input)
            input.rewind()

            val outputs = HashMap<Int, Any>()
            for (i in 0 until itp.outputTensorCount) {
                val s = itp.getOutputTensor(i).shape()
                outputs[i] = alloc2D(s)
            }

            try {
                itp.runForMultipleInputsOutputs(arrayOf<Any>(input), outputs)
            } catch (e: Exception) {
                continue
            }

            @Suppress("UNCHECKED_CAST")
            val cls = outputs[clsIdx] as Array<FloatArray>
            @Suppress("UNCHECKED_CAST")
            val reg = outputs[regIdx] as Array<FloatArray>

            val score = if (clsCh >= 2) cls[0][1] else cls[0][0]
            if (score >= rThreshold) {
                b.score = score
                b.reg = reg[0].copyOf()
                result.add(b)
            }
        }
        return result
    }

    private fun runONet(src: Bitmap, boxes: List<Box>): List<Box> {
        val itp = oNet ?: return emptyList()
        if (boxes.isEmpty()) return emptyList()
        val result = mutableListOf<Box>()

        var clsIdx = 0; var regIdx = 1; var lmkIdx = 2; var clsCh = 2
        for (i in 0 until itp.outputTensorCount) {
            val s = itp.getOutputTensor(i).shape()
            when (s.last()) {
                4 -> regIdx = i
                10 -> lmkIdx = i
                else -> { clsIdx = i; clsCh = s.last() }
            }
        }

        for (b in boxes) {
            val input = ByteBuffer.allocateDirect(4 * 48 * 48 * 3).order(ByteOrder.nativeOrder())
            fillCropToBuffer(src, b, 48, input)
            input.rewind()

            val outputs = HashMap<Int, Any>()
            for (i in 0 until itp.outputTensorCount) {
                val s = itp.getOutputTensor(i).shape()
                outputs[i] = alloc2D(s)
            }

            try {
                itp.runForMultipleInputsOutputs(arrayOf<Any>(input), outputs)
            } catch (e: Exception) {
                continue
            }

            @Suppress("UNCHECKED_CAST")
            val cls = outputs[clsIdx] as Array<FloatArray>
            @Suppress("UNCHECKED_CAST")
            val reg = outputs[regIdx] as Array<FloatArray>
            @Suppress("UNCHECKED_CAST")
            val lmk = outputs[lmkIdx] as Array<FloatArray>

            val score = if (clsCh >= 2) cls[0][1] else cls[0][0]
            if (score >= oThreshold) {
                b.score = score
                b.reg = reg[0].copyOf()
                b.landmarks = lmk[0].copyOf()
                result.add(b)
            }
        }
        if (frameCount % 30 == 1 && result.isNotEmpty()) {
            val first = result[0]
            Log.d(TAG, "O-Net final box: (${first.x1}, ${first.y1}) - (${first.x2}, ${first.y2}) in image ${src.width}x${src.height}")
        }
        return result
    }

    private fun fillCropToBuffer(src: Bitmap, box: Box, size: Int, buf: ByteBuffer) {
        val x1 = box.x1.toInt().coerceAtLeast(0)
        val y1 = box.y1.toInt().coerceAtLeast(0)
        val x2 = box.x2.toInt().coerceAtMost(src.width)
        val y2 = box.y2.toInt().coerceAtMost(src.height)
        val cw = max(1, x2 - x1)
        val ch = max(1, y2 - y1)
        val crop = Bitmap.createBitmap(src, x1, y1, cw, ch)
        val resized = Bitmap.createScaledBitmap(crop, size, size, true)
        val pixels = IntArray(size * size)
        resized.getPixels(pixels, 0, size, 0, 0, size, size)
        for (p in pixels) {
            val r = ((p shr 16) and 0xFF).toFloat()
            val g = ((p shr 8) and 0xFF).toFloat()
            val b = (p and 0xFF).toFloat()
            buf.putFloat((r - 127.5f) * 0.0078125f)
            buf.putFloat((g - 127.5f) * 0.0078125f)
            buf.putFloat((b - 127.5f) * 0.0078125f)
        }
    }

    private fun bitmapToBuffer(bm: Bitmap, w: Int, h: Int): ByteBuffer {
        val buf = ByteBuffer.allocateDirect(4 * w * h * 3).order(ByteOrder.nativeOrder())
        val pixels = IntArray(w * h)
        bm.getPixels(pixels, 0, w, 0, 0, w, h)
        for (p in pixels) {
            val r = ((p shr 16) and 0xFF).toFloat()
            val g = ((p shr 8) and 0xFF).toFloat()
            val b = (p and 0xFF).toFloat()
            buf.putFloat((r - 127.5f) * 0.0078125f)
            buf.putFloat((g - 127.5f) * 0.0078125f)
            buf.putFloat((b - 127.5f) * 0.0078125f)
        }
        buf.rewind()
        return buf
    }

    private fun alloc4D(shape: IntArray): Any = when (shape.size) {
        4 -> Array(shape[0]) { Array(shape[1]) { Array(shape[2]) { FloatArray(shape[3]) } } }
        3 -> Array(shape[0]) { Array(shape[1]) { FloatArray(shape[2]) } }
        2 -> Array(shape[0]) { FloatArray(shape[1]) }
        else -> FloatArray(shape.fold(1) { a, b -> a * b })
    }

    private fun alloc2D(shape: IntArray): Any = when (shape.size) {
        2 -> Array(shape[0]) { FloatArray(shape[1]) }
        1 -> FloatArray(shape[0])
        else -> alloc4D(shape)
    }

    private fun calibrate(boxes: List<Box>): List<Box> = boxes.map { b ->
        val w = b.x2 - b.x1
        val h = b.y2 - b.y1
        b.copy(
            x1 = b.x1 + b.reg[0] * w,
            y1 = b.y1 + b.reg[1] * h,
            x2 = b.x2 + b.reg[2] * w,
            y2 = b.y2 + b.reg[3] * h
        )
    }

    private fun toSquare(boxes: List<Box>): List<Box> = boxes.map { b ->
        val w = b.x2 - b.x1
        val h = b.y2 - b.y1
        val side = max(w, h)
        val cx = b.x1 + w / 2f
        val cy = b.y1 + h / 2f
        b.copy(
            x1 = cx - side / 2f,
            y1 = cy - side / 2f,
            x2 = cx + side / 2f,
            y2 = cy + side / 2f
        )
    }

    private fun nms(boxes: List<Box>, thresh: Float, mode: String): List<Box> {
        val sorted = boxes.sortedByDescending { it.score }.toMutableList()
        val kept = mutableListOf<Box>()
        while (sorted.isNotEmpty()) {
            val top = sorted.removeAt(0)
            kept.add(top)
            sorted.removeAll { iou(it, top, mode) > thresh }
        }
        return kept
    }

    private fun iou(a: Box, b: Box, mode: String): Float {
        val interL = max(a.x1, b.x1)
        val interT = max(a.y1, b.y1)
        val interR = min(a.x2, b.x2)
        val interB = min(a.y2, b.y2)
        val interW = max(0f, interR - interL)
        val interH = max(0f, interB - interT)
        val inter = interW * interH
        val areaA = (a.x2 - a.x1) * (a.y2 - a.y1)
        val areaB = (b.x2 - b.x1) * (b.y2 - b.y1)
        return if (mode == "min") inter / min(areaA, areaB).coerceAtLeast(1e-6f)
        else inter / (areaA + areaB - inter).coerceAtLeast(1e-6f)
    }

    override fun close() {
        try { pNet?.close() } catch (_: Throwable) {}
        try { rNet?.close() } catch (_: Throwable) {}
        try { oNet?.close() } catch (_: Throwable) {}
    }

    companion object { private const val TAG = "MTCNN" }
}