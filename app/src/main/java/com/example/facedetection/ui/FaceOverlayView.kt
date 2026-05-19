package com.example.facedetection.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import com.example.facedetection.models.DetectionResult
import kotlin.math.abs

/**
 * Draws bounding boxes, landmarks, and per-face pose (roll/yaw/pitch + distance)
 * on top of the camera preview.
 */
class FaceOverlayView @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null, defStyle: Int = 0
) : View(context, attrs, defStyle) {

    private val boxPaint = Paint().apply {
        color = Color.parseColor("#00E676")
        style = Paint.Style.STROKE
        strokeWidth = 6f
        isAntiAlias = true
    }
    private val landmarkPaint = Paint().apply {
        color = Color.parseColor("#FFD600")
        style = Paint.Style.FILL
        isAntiAlias = true
    }
    private val confidencePaint = Paint().apply {
        color = Color.WHITE
        textSize = 36f
        isAntiAlias = true
        setShadowLayer(4f, 0f, 0f, Color.BLACK)
    }
    private val infoBgPaint = Paint().apply {
        color = Color.parseColor("#CC000000")
        style = Paint.Style.FILL
        isAntiAlias = true
    }
    private val infoTextPaint = Paint().apply {
        color = Color.WHITE
        textSize = 30f
        isAntiAlias = true
    }
    private val infoLabelPaint = Paint().apply {
        color = Color.parseColor("#80FFFFFF")
        textSize = 26f
        isAntiAlias = true
    }

    private var result: DetectionResult? = null
    private var mirror: Boolean = false

    fun update(result: DetectionResult, mirror: Boolean) {
        this.result = result
        this.mirror = mirror
        postInvalidate()
    }

    fun clear() {
        result = null
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val r = result ?: return
        if (r.imageWidth == 0 || r.imageHeight == 0) return

        val viewW = width.toFloat()
        val viewH = height.toFloat()
        val imgW = r.imageWidth.toFloat()
        val imgH = r.imageHeight.toFloat()

        // FILL_CENTER scale: max of the two ratios so the smaller side fills
        val scale = maxOf(viewW / imgW, viewH / imgH)
        val dx = (viewW - imgW * scale) / 2f
        val dy = (viewH - imgH * scale) / 2f

        for (face in r.faces) {
            val bb = face.boundingBox
            var left = bb.left * scale + dx
            var top = bb.top * scale + dy
            var right = bb.right * scale + dx
            var bottom = bb.bottom * scale + dy

            if (mirror) {
                val mLeft = viewW - right
                val mRight = viewW - left
                left = mLeft; right = mRight
            }

            canvas.drawRect(RectF(left, top, right, bottom), boxPaint)

            // Confidence label (top-left of the box)
            canvas.drawText(
                "%.0f%%".format(face.confidence * 100),
                left + 6f, top - 10f, confidencePaint
            )

            // Landmarks
            for (lm in face.landmarks) {
                var lx = lm.x * scale + dx
                val ly = lm.y * scale + dy
                val drawX = if (mirror) viewW - lx else lx
                canvas.drawCircle(drawX, ly, 8f, landmarkPaint)
            }

            // Pose info panel to the right of the bounding box (or to the
            // left if there's no room on the right).
            drawPosePanel(canvas, face.pose, left, top, right, bottom, viewW)
        }
    }

    private fun drawPosePanel(
        canvas: Canvas,
        pose: com.example.facedetection.models.FacePose?,
        left: Float, top: Float, right: Float, bottom: Float, viewW: Float
    ) {
        if (pose == null) return

        val rows = listOf(
            "Roll" to fmtAngle(pose.rollDeg),
            "Yaw" to fmtAngle(pose.yawDeg),
            "Pitch" to fmtAngle(pose.pitchDeg),
            "Dist" to fmtDistance(pose.distanceCm)
        )

        val panelW = 200f
        val rowH = 38f
        val pad = 10f
        val panelH = rows.size * rowH + pad * 2

        // Prefer right of box; if no space, put it to the left.
        var px = right + 12f
        if (px + panelW > viewW) px = (left - panelW - 12f).coerceAtLeast(0f)
        val py = top.coerceAtMost((bottom - panelH).coerceAtLeast(0f))

        canvas.drawRoundRect(
            RectF(px, py, px + panelW, py + panelH),
            10f, 10f, infoBgPaint
        )

        var ty = py + pad + rowH * 0.75f
        for ((label, value) in rows) {
            canvas.drawText(label, px + pad, ty, infoLabelPaint)
            canvas.drawText(value, px + pad + 70f, ty, infoTextPaint)
            ty += rowH
        }
    }

    private fun fmtAngle(deg: Float?): String {
        if (deg == null) return "—"
        val v = if (abs(deg) < 0.5f) 0f else deg
        return "%+.0f°".format(v)
    }

    private fun fmtDistance(cm: Float?): String {
        if (cm == null) return "—"
        return if (cm >= 100f) "%.1f m".format(cm / 100f) else "%.0f cm".format(cm)
    }
}
