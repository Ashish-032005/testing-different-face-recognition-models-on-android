package com.example.facedetection.analyzer

import android.annotation.SuppressLint
import android.graphics.Bitmap
import android.graphics.Matrix
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import com.example.facedetection.models.DetectedFace
import com.example.facedetection.models.DetectionResult
import com.example.facedetection.models.FaceDetector
import com.example.facedetection.utils.PoseEstimator
import com.example.facedetection.utils.YuvToRgbConverter

/**
 * CameraX analyzer that runs the currently-selected face detector on each frame.
 *
 * Thread safety: `analyze()` runs on the camera analyzer thread, while
 * `setDetector()` is called from the UI thread. Both touch the same native
 * interpreter, so we hold a lock across the entire detect() call. Closing
 * a detector mid-inference triggers SIGSEGVs from native code that bypass
 * Kotlin try/catch — only this synchronization prevents that crash.
 */
class FaceAnalyzer(
    private val yuvConverter: YuvToRgbConverter,
    private val onResult: (DetectionResult) -> Unit,
    private val onError: (String) -> Unit
) : ImageAnalysis.Analyzer {

    private val lock = Any()
    private var detector: FaceDetector? = null
    private var bitmapBuffer: Bitmap? = null

    fun setDetector(newDetector: FaceDetector?) {
        val old: FaceDetector?
        synchronized(lock) {
            old = detector
            detector = newDetector
        }
        // Close the old detector outside the lock so we don't block the
        // analyzer thread for the duration of the native cleanup.
        try { old?.close() } catch (_: Throwable) {}
    }

    @SuppressLint("UnsafeOptInUsageError")
    override fun analyze(image: ImageProxy) {
        try {
            synchronized(lock) {
                val det = detector
                if (det == null || !det.isReady) return

                val buf = bitmapBuffer
                    ?: Bitmap.createBitmap(image.width, image.height, Bitmap.Config.ARGB_8888)
                        .also { bitmapBuffer = it }

                yuvConverter.yuvToRgb(image.image!!, buf)

                val rotation = image.imageInfo.rotationDegrees
                val rotated = if (rotation != 0) {
                    val m = Matrix().apply { postRotate(rotation.toFloat()) }
                    Bitmap.createBitmap(buf, 0, 0, buf.width, buf.height, m, true)
                } else buf

                val start = System.nanoTime()
                val rawFaces = det.detect(rotated)
                val elapsed = (System.nanoTime() - start) / 1_000_000

                // Compute pose (tilt / yaw / distance) for each face from
                // whichever landmarks are available. Detectors that return no
                // landmarks (Ultraface) will get pose with null fields.
                val enriched: List<DetectedFace> = rawFaces.map { f ->
                    f.copy(pose = PoseEstimator.computePose(f, rotated.width))
                }

                onResult(
                    DetectionResult(
                        faces = enriched,
                        imageWidth = rotated.width,
                        imageHeight = rotated.height,
                        rotationDegrees = 0,
                        inferenceTimeMs = elapsed
                    )
                )
            }
        } catch (e: Exception) {
            onError(e.message ?: "analyzer error")
        } finally {
            image.close()
        }
    }
}
