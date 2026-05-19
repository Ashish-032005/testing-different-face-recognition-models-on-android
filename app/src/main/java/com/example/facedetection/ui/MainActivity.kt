package com.example.facedetection.ui

import org.opencv.android.OpenCVLoader
import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.util.Log
import android.util.Size
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import com.example.facedetection.analyzer.FaceAnalyzer
import com.example.facedetection.databinding.ActivityMainBinding
import com.example.facedetection.models.FaceDetector
import com.example.facedetection.models.MLKitDetector
import com.example.facedetection.models.MTCNNDetector
import com.example.facedetection.models.MediaPipeDetector
import com.example.facedetection.models.ModelType
import com.example.facedetection.models.UltrafaceDetector
import com.example.facedetection.models.YuNetDetector
import com.example.facedetection.utils.YuvToRgbConverter
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var cameraExecutor: ExecutorService
    private lateinit var modelLoaderExecutor: ExecutorService
    private lateinit var analyzer: FaceAnalyzer

    private var lensFacing = CameraSelector.LENS_FACING_FRONT

    // Token used to discard stale model-load results when the user spams the
    // dropdown. Only the highest-valued token's detector is installed.
    private val latestRequest = AtomicLong(0L)

    // FPS smoothing (EWMA)
    private var smoothedFps: Float = 0f
    private var lastFrameTime: Long = 0L

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startCamera()
        else {
            Toast.makeText(this, "Camera permission required.", Toast.LENGTH_LONG).show()
            finish()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        if (OpenCVLoader.initDebug()) {

            Log.d(TAG, "OpenCV initialized")

        } else {

            Log.e(TAG, "OpenCV initialization failed")
        }

        cameraExecutor = Executors.newSingleThreadExecutor()
        modelLoaderExecutor = Executors.newSingleThreadExecutor()

        analyzer = FaceAnalyzer(
            yuvConverter = YuvToRgbConverter(),
            onResult = { result ->
                runOnUiThread {
                    binding.overlay.update(
                        result = result,
                        mirror = lensFacing == CameraSelector.LENS_FACING_FRONT
                    )
                    updateStats(result.faces.size, result.inferenceTimeMs)
                }
            },
            onError = { msg ->
                Log.e(TAG, "Analyzer error: $msg")
            }
        )

        setupSpinner()
        setupFlipButton()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) startCamera()
        else permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    private fun setupSpinner() {
        val names = ModelType.values().map { it.displayName }
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, names)
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        binding.modelSpinner.adapter = adapter
        binding.modelSpinner.setSelection(0)
        binding.modelSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) {
                switchModel(ModelType.values()[pos])
            }
            override fun onNothingSelected(p: AdapterView<*>?) {}
        }
    }

    private fun setupFlipButton() {
        binding.flipButton.setOnClickListener {
            lensFacing = if (lensFacing == CameraSelector.LENS_FACING_FRONT)
                CameraSelector.LENS_FACING_BACK
            else CameraSelector.LENS_FACING_FRONT
            startCamera()
        }
    }

    private fun switchModel(type: ModelType) {
        val token = latestRequest.incrementAndGet()
        binding.overlay.clear()
        binding.statusText.text = "Loading ${type.displayName}…"

        modelLoaderExecutor.execute {
            val newDetector: FaceDetector = try {
                when (type) {
                    ModelType.ML_KIT -> MLKitDetector()
                    ModelType.MEDIAPIPE -> MediaPipeDetector(applicationContext)
                    ModelType.ULTRAFACE -> UltrafaceDetector(applicationContext)
                    ModelType.MTCNN -> MTCNNDetector(applicationContext)
                    ModelType.YUNET -> YuNetDetector(applicationContext)
                }
            } catch (t: Throwable) {
                runOnUiThread {
                    if (latestRequest.get() == token) {
                        binding.statusText.text = "Failed to load ${type.displayName}: ${t.message}"
                    }
                }
                return@execute
            }

            // Only install this detector if it's still the user's latest pick.
            if (latestRequest.get() == token) {
                analyzer.setDetector(newDetector)
                runOnUiThread {
                    if (newDetector.isReady) {
                        binding.statusText.text = "${type.displayName} ready"
                    } else {
                        binding.statusText.text =
                            newDetector.initializationError ?: "Model failed to load"
                    }
                }
            } else {
                // Newer request superseded us — discard.
                try { newDetector.close() } catch (_: Throwable) {}
            }
        }
    }

    private fun updateStats(faceCount: Int, inferenceMs: Long) {
        val now = System.nanoTime()
        if (lastFrameTime != 0L) {
            val dt = (now - lastFrameTime) / 1_000_000_000f
            if (dt > 0) {
                val instFps = 1f / dt
                smoothedFps = if (smoothedFps == 0f) instFps else 0.8f * smoothedFps + 0.2f * instFps
            }
        }
        lastFrameTime = now
        binding.statsText.text =
            "Faces: $faceCount   •   Inference: ${inferenceMs}ms   •   ${"%.1f".format(smoothedFps)} FPS"
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val cameraProvider = providerFuture.get()

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(binding.previewView.surfaceProvider)
            }

            val resolutionSelector = ResolutionSelector.Builder()
                .setResolutionStrategy(
                    ResolutionStrategy(Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER)
                )
                .build()

            val imageAnalysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setResolutionSelector(resolutionSelector)
                .build()
                .also { it.setAnalyzer(cameraExecutor, analyzer) }

            val selector = CameraSelector.Builder().requireLensFacing(lensFacing).build()

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(this, selector, preview, imageAnalysis)
                // Trigger initial model load if needed.
                if (latestRequest.get() == 0L) {
                    switchModel(ModelType.values()[binding.modelSpinner.selectedItemPosition])
                }
            } catch (e: Exception) {
                Log.e(TAG, "Camera bind failed", e)
                Toast.makeText(this, "Camera bind failed: ${e.message}", Toast.LENGTH_LONG).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        modelLoaderExecutor.shutdown()
        analyzer.setDetector(null)
    }

    companion object {
        private const val TAG = "FaceDetection"
    }
}
