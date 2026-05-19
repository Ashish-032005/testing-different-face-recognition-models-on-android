package com.example.facedetection.models

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import android.util.Log
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.objdetect.FaceDetectorYN
import java.io.File
import java.io.FileOutputStream
import org.opencv.imgproc.Imgproc
class YuNetDetector(context: Context) : FaceDetector {

    override var isReady = false
        private set

    override var initializationError: String? = null
        private set

    private var detector: FaceDetectorYN? = null

    init {

        try {

            val modelFile = File(
                context.filesDir,
                "yunet.onnx"
            )

            if (!modelFile.exists()) {

                context.assets.open(
                    "face_detection_yunet_2023mar.onnx"
                ).use { input ->

                    FileOutputStream(modelFile).use { output ->
                        input.copyTo(output)
                    }
                }
            }

            detector = FaceDetectorYN.create(
                modelFile.absolutePath,
                "",
                Size(320.0, 320.0)
            )

            isReady = true

            Log.d(TAG, "YuNet initialized")

        } catch (e: Exception) {

            initializationError = e.message

            Log.e(TAG, "YuNet init failed", e)
        }
    }

    override fun detect(bitmap: Bitmap): List<DetectedFace> {

        val d = detector ?: return emptyList()

        return try {

            val mat = Mat()

            Utils.bitmapToMat(bitmap, mat)
            org.opencv.imgproc.Imgproc.cvtColor(
                mat,
                mat,
                org.opencv.imgproc.Imgproc.COLOR_RGBA2BGR
            )
            d.setInputSize(
                Size(
                    bitmap.width.toDouble(),
                    bitmap.height.toDouble()
                )
            )

            val faces = Mat()

            d.detect(mat, faces)

            val results = mutableListOf<DetectedFace>()

            for (i in 0 until faces.rows()) {

                val data = FloatArray(15)

                faces.get(i, 0, data)

                val score = data[14]

                val rect = RectF(
                    data[0],
                    data[1],
                    data[0] + data[2],
                    data[1] + data[3]
                )

                val landmarks = listOf(

                    Landmark(
                        data[4],
                        data[5],
                        LandmarkType.RIGHT_EYE
                    ),

                    Landmark(
                        data[6],
                        data[7],
                        LandmarkType.LEFT_EYE
                    ),

                    Landmark(
                        data[8],
                        data[9],
                        LandmarkType.NOSE
                    ),

                    Landmark(
                        data[10],
                        data[11],
                        LandmarkType.MOUTH_RIGHT
                    ),

                    Landmark(
                        data[12],
                        data[13],
                        LandmarkType.MOUTH_LEFT
                    )
                )

                results.add(

                    DetectedFace(
                        boundingBox = rect,
                        landmarks = landmarks,
                        confidence = score
                    )
                )
            }

            results

        } catch (e: Exception) {

            Log.e(TAG, "Detection failed", e)

            emptyList()
        }
    }

    override fun close() {
    }

    companion object {
        private const val TAG = "YuNet"
    }
}