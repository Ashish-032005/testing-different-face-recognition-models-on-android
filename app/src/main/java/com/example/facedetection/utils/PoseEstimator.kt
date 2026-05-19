package com.example.facedetection.utils

import com.example.facedetection.models.DetectedFace
import com.example.facedetection.models.FacePose
import com.example.facedetection.models.Landmark
import com.example.facedetection.models.LandmarkType
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.sqrt

/**
 * Heuristic head-pose and distance estimator from 2D landmarks.
 *
 * These are rough estimates suitable for showing the user "how far away" and
 * "how tilted" their face is. Not accurate enough for serious pose tasks.
 *
 * Roll  — angle of the eye line vs. horizontal. Accurate.
 * Yaw   — based on nose offset from the eye midpoint, normalized by eye
 *         separation. Caps at +/- 60 deg.
 * Pitch — based on nose position vertically between eyes and mouth. Caps at
 *         +/- 45 deg.
 * Distance — face width in image pixels vs. average adult bizygomatic
 *            face width (~14cm) and a guessed focal length.
 */
object PoseEstimator {

    // Average distance between human eye pupils in cm. Used for distance estimation
    // when interocular distance is available.
    private const val AVG_INTEROCULAR_CM = 6.3f
    // Average bizygomatic (face) width in cm. Used as a fallback for distance.
    private const val AVG_FACE_WIDTH_CM = 14f

    /**
     * Estimate device focal length in pixels, given:
     * focalPx = (objectWidthPx * distanceCm) / objectWidthCm
     *
     * We don't know focal length precisely, so we assume a typical phone
     * camera horizontal FOV ~60 degrees, which gives focalPx ~ imgWidth / 1.15.
     * Good enough for an indicator; not a metrology tool.
     */
    private fun estimateFocalPx(imageWidth: Int): Float = imageWidth / 1.15f

    fun computePose(face: DetectedFace, imageWidth: Int): FacePose {
        val landmarks = face.landmarks
        val leftEye = landmarks.firstOrNull { it.type == LandmarkType.LEFT_EYE }
        val rightEye = landmarks.firstOrNull { it.type == LandmarkType.RIGHT_EYE }
        val nose = landmarks.firstOrNull { it.type == LandmarkType.NOSE }
        val mouthCenter = landmarks.firstOrNull { it.type == LandmarkType.MOUTH_CENTER }
        val mouthLeft = landmarks.firstOrNull { it.type == LandmarkType.MOUTH_LEFT }
        val mouthRight = landmarks.firstOrNull { it.type == LandmarkType.MOUTH_RIGHT }

        val effectiveMouth = mouthCenter ?: run {
            if (mouthLeft != null && mouthRight != null)
                Landmark((mouthLeft.x + mouthRight.x) / 2f, (mouthLeft.y + mouthRight.y) / 2f, LandmarkType.MOUTH_CENTER)
            else null
        }

        // Roll: angle of the eye line.
        val roll = if (leftEye != null && rightEye != null) {
            val dx = rightEye.x - leftEye.x
            val dy = rightEye.y - leftEye.y
            Math.toDegrees(atan2(dy, dx).toDouble()).toFloat()
        } else null

        val focalPx = estimateFocalPx(imageWidth)

        // Distance estimate.
        val distance = when {
            leftEye != null && rightEye != null -> {
                val interocularPx = dist(leftEye, rightEye)
                if (interocularPx > 1f) (AVG_INTEROCULAR_CM * focalPx) / interocularPx else null
            }
            else -> {
                val widthPx = face.boundingBox.width()
                if (widthPx > 1f) (AVG_FACE_WIDTH_CM * focalPx) / widthPx else null
            }
        }

        // Yaw: nose horizontal offset from eye-midpoint, normalized by half eye-separation.
        // Negative offset → head turned to subject's left (camera's right).
        val yaw = if (leftEye != null && rightEye != null && nose != null) {
            val eyeMidX = (leftEye.x + rightEye.x) / 2f
            val eyeSep = dist(leftEye, rightEye)
            if (eyeSep > 1f) {
                val ratio = (nose.x - eyeMidX) / (eyeSep / 2f)
                (ratio * 60f).coerceIn(-90f, 90f)
            } else null
        } else null

        // Pitch: nose vertical position between eyes (top) and mouth (bottom).
        // Expected nose-y is ~50% between eye-y and mouth-y. Above is positive pitch (looking down).
        val pitch = if (leftEye != null && rightEye != null && nose != null && effectiveMouth != null) {
            val eyeY = (leftEye.y + rightEye.y) / 2f
            val mouthY = effectiveMouth.y
            val span = mouthY - eyeY
            if (abs(span) > 1f) {
                val expected = eyeY + span * 0.5f
                val ratio = (expected - nose.y) / span
                (ratio * 90f).coerceIn(-90f, 90f)
            } else null
        } else null

        return FacePose(rollDeg = roll, yawDeg = yaw, pitchDeg = pitch, distanceCm = distance)
    }

    private fun dist(a: Landmark, b: Landmark): Float {
        val dx = a.x - b.x
        val dy = a.y - b.y
        return sqrt(dx * dx + dy * dy)
    }
}
