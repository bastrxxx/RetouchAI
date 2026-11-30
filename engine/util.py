"""Tiện ích dùng chung."""
from __future__ import annotations

import cv2
import numpy as np


def fblur(src: np.ndarray, ksize=(0, 0), sigma: float = 1.0) -> np.ndarray:
    """GaussianBlur nhanh cho sigma lớn: thu nhỏ -> làm mờ -> phóng lại.

    Với sigma >= 8 sai khác so với GaussianBlur thật < 0.5%, nhưng nhanh hơn hàng chục lần trên ảnh 20MP.
    Cùng chữ ký với cv2.GaussianBlur(src, (0, 0), sigma).
    """
    sigma = float(sigma)
    if sigma < 8 or min(src.shape[:2]) < 64:
        return cv2.GaussianBlur(src, ksize, sigma)
    f = sigma / 4.0
    h, w = src.shape[:2]
    sw, sh = max(8, int(round(w / f))), max(8, int(round(h / f)))
    small = cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma * sw / w)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
