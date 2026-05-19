MODEL FILES — DOWNLOAD LINKS
=============================

Place these files in this directory (app/src/main/assets/). ML Kit downloads
its own model automatically, so the app always works at minimum.


1. ML Kit
---------
No file needed.


2. MediaPipe → face_detection_short_range.tflite
------------------------------------------------
  https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite

Save as: face_detection_short_range.tflite   (~230 KB)


3. Ultraface → version-RFB-320.tflite
-------------------------------------
  https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/raw/master/tflite/pretrained/version-RFB-320_without_postprocessing.tflite

Save as: version-RFB-320.tflite   (~1.2 MB)


4. MTCNN → pnet.tflite, rnet.tflite, onet.tflite
------------------------------------------------
  https://github.com/syaringan357/Android-MobileFaceNet-MTCNN-FaceAntiSpoofing/raw/master/app/src/main/assets/pnet.tflite
  https://github.com/syaringan357/Android-MobileFaceNet-MTCNN-FaceAntiSpoofing/raw/master/app/src/main/assets/rnet.tflite
  https://github.com/syaringan357/Android-MobileFaceNet-MTCNN-FaceAntiSpoofing/raw/master/app/src/main/assets/onet.tflite


5. YuNet → face_detection_yunet_2023mar.onnx
--------------------------------------------
OpenCV Zoo's official YuNet 2023mar model. It's an ONNX file (the project
uses ONNX Runtime for this model, the others use TFLite).

  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx

Save as: face_detection_yunet_2023mar.onnx   (~233 KB)


QUICK DOWNLOAD ALL (Linux/macOS shell)
=======================================
From the project root:

  cd app/src/main/assets

  curl -L -o face_detection_short_range.tflite \
    https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite

  curl -L -o version-RFB-320.tflite \
    https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/raw/master/tflite/pretrained/version-RFB-320_without_postprocessing.tflite

  curl -L -o pnet.tflite \
    https://github.com/syaringan357/Android-MobileFaceNet-MTCNN-FaceAntiSpoofing/raw/master/app/src/main/assets/pnet.tflite

  curl -L -o rnet.tflite \
    https://github.com/syaringan357/Android-MobileFaceNet-MTCNN-FaceAntiSpoofing/raw/master/app/src/main/assets/rnet.tflite

  curl -L -o onet.tflite \
    https://github.com/syaringan357/Android-MobileFaceNet-MTCNN-FaceAntiSpoofing/raw/master/app/src/main/assets/onet.tflite

  curl -L -o face_detection_yunet_2023mar.onnx \
    https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
