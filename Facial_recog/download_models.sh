#!/bin/sh
# Run once from this folder: sh download_models.sh
cd "$(dirname "$0")/models" || exit 1
wget -nc https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
wget -nc https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
ls -lh *.onnx
