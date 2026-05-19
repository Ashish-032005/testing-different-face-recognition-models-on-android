package com.example.facedetection.models

import android.graphics.Bitmap
import android.graphics.RectF
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

class MLKitDetector : FaceDetector {

    override var isReady: Boolean = false
        private set
    override var initializationError: String? = null
        private set

    private val detector = try {
        val opts = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .setMinFaceSize(0.1f)
            .build()
        FaceDetection.getClient(opts).also { isReady = true }
    } catch (e: Exception) {
        initializationError = "ML Kit init failed: ${e.message}"
        null
    }

    override fun detect(bitmap: Bitmap): List<DetectedFace> {
        val client = detector ?: return emptyList()
        val image = InputImage.fromBitmap(bitmap, 0)
        val faces = mutableListOf<DetectedFace>()
        val latch = CountDownLatch(1)

        client.process(image)
            .addOnSuccessListener { result ->
                for (f in result) {
                    val bb = f.boundingBox
                    val landmarks = mutableListOf<Landmark>()
                    f.getLandmark(FaceLandmark.LEFT_EYE)?.let {
                        landmarks.add(Landmark(it.position.x, it.position.y, LandmarkType.LEFT_EYE))
                    }
                    f.getLandmark(FaceLandmark.RIGHT_EYE)?.let {
                        landmarks.add(Landmark(it.position.x, it.position.y, LandmarkType.RIGHT_EYE))
                    }
                    f.getLandmark(FaceLandmark.NOSE_BASE)?.let {
                        landmarks.add(Landmark(it.position.x, it.position.y, LandmarkType.NOSE))
                    }
                    f.getLandmark(FaceLandmark.MOUTH_LEFT)?.let {
                        landmarks.add(Landmark(it.position.x, it.position.y, LandmarkType.MOUTH_LEFT))
                    }
                    f.getLandmark(FaceLandmark.MOUTH_RIGHT)?.let {
                        landmarks.add(Landmark(it.position.x, it.position.y, LandmarkType.MOUTH_RIGHT))
                    }
                    f.getLandmark(FaceLandmark.MOUTH_BOTTOM)?.let {
                        landmarks.add(Landmark(it.position.x, it.position.y, LandmarkType.MOUTH_CENTER))
                    }
                    faces.add(
                        DetectedFace(
                            boundingBox = RectF(
                                bb.left.toFloat(), bb.top.toFloat(),
                                bb.right.toFloat(), bb.bottom.toFloat()
                            ),
                            landmarks = landmarks,
                            confidence = f.trackingId?.let { 1f } ?: 1f
                        )
                    )
                }
                latch.countDown()
            }
            .addOnFailureListener { latch.countDown() }

        // ML Kit's API is async. We block here because the detector is called
        // from a background analyzer thread; this keeps the interface uniform.
        latch.await(2, TimeUnit.SECONDS)
        return faces
    }

    override fun close() {
        detector?.close()
    }
}
