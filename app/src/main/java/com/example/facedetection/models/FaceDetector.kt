package com.example.facedetection.models

import android.graphics.Bitmap

/**
 * Common interface all detector implementations must satisfy.
 */
interface FaceDetector {
    /**
     * Run inference on the given bitmap.
     * Returns a list of detected faces in image coordinates.
     * Throws if the detector is not initialized (e.g. missing model file).
     */
    fun detect(bitmap: Bitmap): List<DetectedFace>

    /** Release native resources. */
    fun close()

    /** Whether the detector loaded successfully and is ready to run. */
    val isReady: Boolean

    /** Human-readable error if the detector failed to initialize. */
    val initializationError: String?
}

enum class ModelType(val displayName: String) {
    ML_KIT("ML Kit"),
    MEDIAPIPE("MediaPipe"),
    ULTRAFACE("Ultraface (RFB-320)"),
    MTCNN("MTCNN"),
    YUNET("YuNet");

    companion object {
        fun fromDisplayName(name: String): ModelType =
            values().first { it.displayName == name }
    }
}
