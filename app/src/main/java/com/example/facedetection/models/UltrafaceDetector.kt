package com.example.facedetection.models

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * Ultraface RFB-320 face detector.
 *
 * Expects model file at: assets/version-RFB-320.tflite
 * Download from: https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB
 * (or any TFLite-converted variant of RFB-320)
 *
 * Input:  1 x 240 x 320 x 3, RGB float [-1, 1] (normalized as (x - 127) / 128)
 * Output: scores [1, N, 2]  and  boxes [1, N, 4]  where N = 4420
 *
 * This decoder generates the same anchor set as the original repo so the
 * locations output can be interpreted as (cx, cy, w, h) variances and decoded
 * back to corner coordinates.
 */
class UltrafaceDetector(context: Context) : FaceDetector {

    override var isReady: Boolean = false
        private set
    override var initializationError: String? = null
        private set

    private val interpreter: Interpreter?
    private val anchors: FloatArray  // [N * 4] -> (cx, cy, w, h) in normalized coords
    private val numAnchors: Int

    private val inputW = 320
    private val inputH = 240
    private val scoreThreshold = 0.6f
    private val nmsIouThreshold = 0.3f
    private val centerVariance = 0.1f
    private val sizeVariance = 0.2f

    init {
        var loadedInterpreter: Interpreter? = null
        try {
            val buf = FileUtil.loadMappedFile(context, "version-RFB-320.tflite")
            val opts = Interpreter.Options().apply { numThreads = 4 }
            loadedInterpreter = Interpreter(buf, opts)
            isReady = true
        } catch (e: Exception) {
            initializationError = "Ultraface: place 'version-RFB-320.tflite' in assets/. (${e.message})"
        }
        interpreter = loadedInterpreter
        anchors = if (isReady) generateAnchors() else FloatArray(0)
        numAnchors = anchors.size / 4
    }

    /** RFB-320 anchor generation (matches the original PyTorch repo). */
    private fun generateAnchors(): FloatArray {
        val featureMapSizes = arrayOf(
            intArrayOf(40, 30), intArrayOf(20, 15), intArrayOf(10, 8), intArrayOf(5, 4)
        )
        val minBoxes = arrayOf(
            floatArrayOf(10f, 16f, 24f),
            floatArrayOf(32f, 48f),
            floatArrayOf(64f, 96f),
            floatArrayOf(128f, 192f, 256f)
        )
        val strides = floatArrayOf(8f, 16f, 32f, 64f)
        val imgSize = floatArrayOf(inputW.toFloat(), inputH.toFloat())
        val result = ArrayList<Float>(4420 * 4)

        for (i in featureMapSizes.indices) {
            val fmW = featureMapSizes[i][0]
            val fmH = featureMapSizes[i][1]
            val stride = strides[i]
            for (j in 0 until fmH) {
                for (k in 0 until fmW) {
                    val cx = (k + 0.5f) * stride / imgSize[0]
                    val cy = (j + 0.5f) * stride / imgSize[1]
                    for (size in minBoxes[i]) {
                        val w = size / imgSize[0]
                        val h = size / imgSize[1]
                        result.add(cx); result.add(cy); result.add(w); result.add(h)
                    }
                }
            }
        }
        return result.toFloatArray()
    }

    override fun detect(bitmap: Bitmap): List<DetectedFace> {
        val itp = interpreter ?: return emptyList()

        val scaled = Bitmap.createScaledBitmap(bitmap, inputW, inputH, true)
        val inputBuffer = ByteBuffer.allocateDirect(4 * inputW * inputH * 3).order(ByteOrder.nativeOrder())
        val pixels = IntArray(inputW * inputH)
        scaled.getPixels(pixels, 0, inputW, 0, 0, inputW, inputH)
        for (p in pixels) {
            val r = ((p shr 16) and 0xFF).toFloat()
            val g = ((p shr 8) and 0xFF).toFloat()
            val b = (p and 0xFF).toFloat()
            inputBuffer.putFloat((r - 127f) / 128f)
            inputBuffer.putFloat((g - 127f) / 128f)
            inputBuffer.putFloat((b - 127f) / 128f)
        }
        inputBuffer.rewind()

        val scores = Array(1) { Array(numAnchors) { FloatArray(2) } }
        val boxes = Array(1) { Array(numAnchors) { FloatArray(4) } }
        // In Linzaer's "without_postprocessing" TFLite conversion, the output
        // order is [boxes, scores] (opposite of the ONNX original).
        val outputs = mapOf(0 to boxes, 1 to scores)
        itp.runForMultipleInputsOutputs(arrayOf<Any>(inputBuffer), outputs)

        // Decode + filter
        val candidates = mutableListOf<DetectedFace>()
        val imgW = bitmap.width.toFloat()
        val imgH = bitmap.height.toFloat()
        for (i in 0 until numAnchors) {
            val faceScore = scores[0][i][1]
            if (faceScore < scoreThreshold) continue

            val anchorCx = anchors[i * 4]
            val anchorCy = anchors[i * 4 + 1]
            val anchorW = anchors[i * 4 + 2]
            val anchorH = anchors[i * 4 + 3]

            val px = boxes[0][i][0] * centerVariance * anchorW + anchorCx
            val py = boxes[0][i][1] * centerVariance * anchorH + anchorCy
            val pw = exp(boxes[0][i][2] * sizeVariance) * anchorW
            val ph = exp(boxes[0][i][3] * sizeVariance) * anchorH

            val left = (px - pw / 2f) * imgW
            val top = (py - ph / 2f) * imgH
            val right = (px + pw / 2f) * imgW
            val bottom = (py + ph / 2f) * imgH

            candidates.add(
                DetectedFace(
                    boundingBox = RectF(
                        max(0f, left), max(0f, top),
                        min(imgW, right), min(imgH, bottom)
                    ),
                    confidence = faceScore
                )
            )
        }

        return nms(candidates, nmsIouThreshold)
    }

    private fun nms(boxes: List<DetectedFace>, iouThresh: Float): List<DetectedFace> {
        val sorted = boxes.sortedByDescending { it.confidence }.toMutableList()
        val kept = mutableListOf<DetectedFace>()
        while (sorted.isNotEmpty()) {
            val top = sorted.removeAt(0)
            kept.add(top)
            sorted.removeAll { iou(it.boundingBox, top.boundingBox) > iouThresh }
        }
        return kept
    }

    private fun iou(a: RectF, b: RectF): Float {
        val interLeft = max(a.left, b.left)
        val interTop = max(a.top, b.top)
        val interRight = min(a.right, b.right)
        val interBottom = min(a.bottom, b.bottom)
        val interW = max(0f, interRight - interLeft)
        val interH = max(0f, interBottom - interTop)
        val interArea = interW * interH
        val areaA = (a.right - a.left) * (a.bottom - a.top)
        val areaB = (b.right - b.left) * (b.bottom - b.top)
        val union = areaA + areaB - interArea
        return if (union <= 0f) 0f else interArea / union
    }

    override fun close() {
        interpreter?.close()
    }
}
