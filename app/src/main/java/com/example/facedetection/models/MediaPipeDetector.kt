package com.example.facedetection.models

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facedetector.FaceDetector as MpFaceDetector
import com.google.mediapipe.tasks.vision.facedetector.FaceDetector.FaceDetectorOptions

class MediaPipeDetector(context: Context) : FaceDetector {

    override var isReady: Boolean = false
        private set
    override var initializationError: String? = null
        private set

    private val detector: MpFaceDetector? = try {
        val baseOpts = BaseOptions.builder()
            .setModelAssetPath("face_detection_short_range.tflite")
            .build()

        val opts = FaceDetectorOptions.builder()
            .setBaseOptions(baseOpts)
            .setMinDetectionConfidence(0.5f)
            .setRunningMode(RunningMode.IMAGE)
            .build()

        MpFaceDetector.createFromOptions(context, opts).also { isReady = true }
    } catch (e: Exception) {
        initializationError = "MediaPipe init failed (place 'face_detection_short_range.tflite' in assets/): ${e.message}"
        null
    }

    override fun detect(bitmap: Bitmap): List<DetectedFace> {
        val client = detector ?: return emptyList()

        // MediaPipe's native code requires a clean, non-premultiplied ARGB_8888
        // bitmap. Bitmaps produced by Bitmap.createBitmap(..., matrix, ...) for
        // our rotation step can crash MediaPipe's nativeCreateRgbaImage with
        // SIGSEGV. Defensive copy avoids it.
        val safeBitmap = bitmap.copy(Bitmap.Config.ARGB_8888, false)
        val mpImage = BitmapImageBuilder(safeBitmap).build()
        val result = client.detect(mpImage)

        return result.detections().mapNotNull { d ->
            val box = d.boundingBox()
            val keypoints = d.keypoints().orElse(null)
            val landmarks = mutableListOf<Landmark>()
            if (keypoints != null) {
                // In MediaPipe Tasks (this version), keypoints are emitted in
                // image pixel coordinates already — same coordinate space as
                // boundingBox. No multiplication by image size needed.
                keypoints.forEachIndexed { idx, kp ->
                    val type = when (idx) {
                        0 -> LandmarkType.RIGHT_EYE
                        1 -> LandmarkType.LEFT_EYE
                        2 -> LandmarkType.NOSE
                        3 -> LandmarkType.MOUTH_CENTER
                        else -> LandmarkType.UNKNOWN
                    }
                    if (type != LandmarkType.UNKNOWN) {
                        landmarks.add(Landmark(kp.x() * safeBitmap.width, kp.y() * safeBitmap.height, type))
                    }
                }
            }
            DetectedFace(
                boundingBox = RectF(box.left, box.top, box.right, box.bottom),
                landmarks = landmarks,
                confidence = d.categories().firstOrNull()?.score() ?: 1f
            )
        }
    }

    override fun close() {
        try { detector?.close() } catch (_: Throwable) {}
    }
}
