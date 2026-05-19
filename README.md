# Face Detection App (Android, Kotlin)

Real-time face detection app where you switch between 5 detection models on
the fly via a dropdown. Each detected face also shows estimated tilt (roll/yaw/
pitch) and distance from the camera.

## Features

- Live camera preview (CameraX), front camera by default with flip-to-rear
- Dropdown to pick the active detection model on the fly
- Bounding boxes + landmarks drawn over the preview
- Per-face info panel: **Roll**, **Yaw**, **Pitch**, **Distance**
- Global stats: FPS, inference time, face count

## Supported models

| Model         | Engine          | Landmarks      | Setup |
|---------------|-----------------|----------------|-------|
| ML Kit        | Google ML Kit   | 6              | Works out of the box |
| MediaPipe     | MediaPipe Tasks | 4 (eyes/nose/mouth) | Needs `face_detection_short_range.tflite` |
| Ultraface     | TFLite          | None           | Needs `version-RFB-320.tflite` |
| MTCNN         | TFLite cascade  | 5              | Needs `pnet/rnet/onet.tflite` |
| YuNet         | ONNX Runtime    | 5              | Needs `face_detection_yunet_2023mar.onnx` |

See `app/src/main/assets/README.txt` for direct download URLs for every model.

## Pose and distance estimation

The app shows four numbers next to each detected face:

- **Roll** — in-plane tilt, computed from the angle of the line between the
  eyes. Accurate within a couple of degrees.
- **Yaw** — left/right head turn, derived from the horizontal offset of the
  nose from the eye midpoint. Rough estimate.
- **Pitch** — up/down head tilt, derived from the vertical position of the
  nose between eyes and mouth. Rough estimate.
- **Dist** — approximate distance from the camera, derived from face width
  (or interocular distance when landmarks are available) and an assumed phone
  camera focal length (~60° horizontal FOV). Within roughly ±20%.

Detectors that don't return landmarks (Ultraface) will show "—" for the
angles. Distance still works from the bounding-box width.

## Setup

1. Open the `FaceDetectionApp` folder in Android Studio Hedgehog or newer.
   Android Studio will fetch the missing gradle-wrapper.jar automatically.
2. (Optional) Drop the `.tflite`/`.onnx` files into `app/src/main/assets/`.
   See the assets README for links.
3. Run on a physical Android device (API 24+).

## Project structure

```
app/src/main/java/com/example/facedetection/
├── analyzer/FaceAnalyzer.kt           CameraX hook + pose enrichment
├── models/
│   ├── DetectionTypes.kt              DetectedFace, FacePose, etc.
│   ├── FaceDetector.kt                Common interface + ModelType enum
│   ├── MLKitDetector.kt
│   ├── MediaPipeDetector.kt
│   ├── UltrafaceDetector.kt
│   ├── MTCNNDetector.kt
│   └── YuNetDetector.kt
├── ui/
│   ├── MainActivity.kt                camera, dropdown, FPS, flip
│   └── FaceOverlayView.kt             boxes, landmarks, pose panel
└── utils/
    ├── YuvToRgbConverter.kt
    └── PoseEstimator.kt               tilt/yaw/distance heuristics
```

## How model switching is crash-proof

The previous version crashed when switching models, because closing a native
TFLite/MediaPipe interpreter while another thread was still running inference
caused SIGSEGV inside `libtensorflowlite_jni.so` or MediaPipe's native code.

The fix is two-part:

1. **Lock around detect/close.** `FaceAnalyzer` holds a Kotlin `synchronized`
   lock around the entire `detect()` call. `setDetector()` swaps the detector
   reference under the same lock, then closes the old one *outside* the lock.
   This guarantees the old detector is never closed mid-inference.
2. **Defensive bitmap copy for MediaPipe.** MediaPipe's `BitmapImageBuilder`
   crashes natively on bitmaps produced by `Bitmap.createBitmap(src, 0, 0, w,
   h, matrix, true)` (used for rotation). MediaPipeDetector now does a
   `bitmap.copy(ARGB_8888, false)` first.

The MainActivity also uses a `latestRequest` atomic counter so spamming the
dropdown doesn't queue up model loads — only the latest selection's detector
is installed; superseded ones are closed immediately.
