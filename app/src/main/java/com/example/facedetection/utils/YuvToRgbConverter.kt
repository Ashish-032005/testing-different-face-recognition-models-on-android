package com.example.facedetection.utils

import android.graphics.Bitmap
import android.media.Image
import java.nio.ByteBuffer

/**
 * Converts a CameraX YUV_420_888 Image to an ARGB Bitmap.
 *
 * Uses a direct YUV→RGB conversion in Kotlin. Slower than RenderScript was,
 * but RenderScript is deprecated and this works on all API levels we target.
 * Performance is fine for analysis (low-res) frames.
 */
class YuvToRgbConverter {

    fun yuvToRgb(image: Image, output: Bitmap) {
        val width = image.width
        val height = image.height

        val planes = image.planes
        val yPlane = planes[0]
        val uPlane = planes[1]
        val vPlane = planes[2]

        val yBuffer: ByteBuffer = yPlane.buffer
        val uBuffer: ByteBuffer = uPlane.buffer
        val vBuffer: ByteBuffer = vPlane.buffer

        val yRowStride = yPlane.rowStride
        val uvRowStride = uPlane.rowStride
        val uvPixelStride = uPlane.pixelStride

        val argb = IntArray(width * height)

        for (y in 0 until height) {
            val yRow = y * yRowStride
            val uvRow = (y shr 1) * uvRowStride
            for (x in 0 until width) {
                val yIndex = yRow + x
                val uvCol = (x shr 1) * uvPixelStride
                val yVal = (yBuffer.get(yIndex).toInt() and 0xFF)
                val uVal = (uBuffer.get(uvRow + uvCol).toInt() and 0xFF) - 128
                val vVal = (vBuffer.get(uvRow + uvCol).toInt() and 0xFF) - 128

                // BT.601 conversion
                val r = (yVal + 1.402f * vVal).toInt().coerceIn(0, 255)
                val g = (yVal - 0.344136f * uVal - 0.714136f * vVal).toInt().coerceIn(0, 255)
                val b = (yVal + 1.772f * uVal).toInt().coerceIn(0, 255)

                argb[y * width + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        output.setPixels(argb, 0, width, 0, 0, width, height)
    }
}
