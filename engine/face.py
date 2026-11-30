"""Phát hiện khuôn mặt + 478 điểm mốc bằng MediaPipe Face Landmarker (Apache 2.0)."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from . import paths

MODEL_REL = "face/face_landmarker.task"

# Chỉ số điểm trên Face Mesh (chuẩn MediaPipe)
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
             400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
             54, 103, 67, 109]
LEFT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_BROW = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
RIGHT_BROW = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
NOSTRILS = [[79, 166, 75, 60, 20, 238, 239], [309, 392, 305, 290, 250, 458, 459]]

# Viền hàm/má hai bên (dùng cho thon mặt)
JAW_RIGHT = [93, 132, 58, 172, 136, 150, 149]   # phía trái ảnh
JAW_LEFT = [323, 361, 288, 397, 365, 379, 378]  # phía phải ảnh
CHIN = 152
NOSE_TIP = 4
NOSE_WINGS = (129, 358)


@dataclass
class Face:
    pts: np.ndarray  # (478, 2) toạ độ pixel float32

    @property
    def width(self) -> float:
        oval = self.pts[FACE_OVAL]
        return float(oval[:, 0].max() - oval[:, 0].min())

    @property
    def center(self) -> np.ndarray:
        return self.pts[FACE_OVAL].mean(axis=0)


_landmarker = None


def _get_landmarker():
    global _landmarker
    if _landmarker is None:
        from mediapipe.tasks.python import BaseOptions, vision

        opts = vision.FaceLandmarkerOptions(
            # đọc thành bytes: MediaPipe trên Windows lỗi với đường dẫn có dấu tiếng Việt
            base_options=BaseOptions(model_asset_buffer=open(paths.model(MODEL_REL), "rb").read()),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=10,
            min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4,
        )
        _landmarker = vision.FaceLandmarker.create_from_options(opts)
    return _landmarker


def detect_faces(rgb: np.ndarray) -> list[Face]:
    """rgb: uint8 HxWx3."""
    import mediapipe as mp

    h, w = rgb.shape[:2]
    # MediaPipe chạy tốt ở cỡ vừa phải; toạ độ trả về là chuẩn hoá nên phóng lại được.
    scale = min(1.0, 1600 / max(h, w))
    small = rgb
    if scale < 1.0:
        import cv2
        small = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small))
    res = _get_landmarker().detect(img)
    faces = []
    for lms in res.face_landmarks:
        pts = np.array([[p.x * w, p.y * h] for p in lms], dtype=np.float32)
        faces.append(Face(pts))
    return faces
