package com.example.facedetection.models

import android.graphics.RectF

/**
 * A detected face with bounding box, optional landmarks, and derived pose info.
 *
 * Pose fields are computed from landmarks where possible; for detectors that
 * return no landmarks (e.g. Ultraface), pose fields are null and the UI shows
 * "—".
 */
data class DetectedFace(
    val boundingBox: RectF,
    val landmarks: List<Landmark> = emptyList(),
    val confidence: Float = 1f,
    val pose: FacePose? = null
)

data class Landmark(
    val x: Float,
    val y: Float,
    val type: LandmarkType = LandmarkType.UNKNOWN
)

enum class LandmarkType {
    LEFT_EYE, RIGHT_EYE, NOSE, MOUTH_LEFT, MOUTH_RIGHT, MOUTH_CENTER, UNKNOWN
}

/**
 * Approximate head pose and distance.
 *
 * - rollDeg: in-plane tilt (degrees, +/- 90). Positive = head tilted to subject's right.
 * - yawDeg: rough left/right rotation estimate from horizontal nose offset.
 *           Positive = head turned to subject's right.
 * - pitchDeg: rough up/down rotation from vertical nose position between
 *             eyes and mouth. Positive = head tilted down.
 * - distanceCm: estimated distance from camera, using face width vs. average
 *               adult interocular/face width. Rough estimate (+/- 20%).
 */
data class FacePose(
    val rollDeg: Float? = null,
    val yawDeg: Float? = null,
    val pitchDeg: Float? = null,
    val distanceCm: Float? = null
)

/**
 * Result of running detection on a single frame.
 */
data class DetectionResult(
    val faces: List<DetectedFace>,
    val imageWidth: Int,
    val imageHeight: Int,
    val rotationDegrees: Int,
    val inferenceTimeMs: Long
)
