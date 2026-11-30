"""Chỉnh khuôn mặt bằng biến dạng cục bộ (local warping) dựa trên điểm mốc.

Mọi phép biến dạng được gộp vào MỘT bản đồ toạ độ (dst -> src) rồi remap một lần,
nên ảnh chỉ bị nội suy một lần, không mờ dần. Bản đồ này cũng dùng để biến dạng
alpha của background cho khớp.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import face as F


class WarpMap:
    def __init__(self, h, w):
        self.h, self.w = h, w
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        self.mx, self.my = xs, ys
        self.changed = False

    def _compose(self, wx, wy, x0, y0, x1, y1):
        """M'(x) = M(W(x)) trong vùng ROI để tiết kiệm thời gian."""
        sub_x = cv2.remap(self.mx, wx, wy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        sub_y = cv2.remap(self.my, wx, wy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        self.mx[y0:y1, x0:x1] = sub_x
        self.my[y0:y1, x0:x1] = sub_y
        self.changed = True

    def _roi(self, c, r):
        x0, y0 = max(0, int(c[0] - r)), max(0, int(c[1] - r))
        x1, y1 = min(self.w, int(c[0] + r) + 1), min(self.h, int(c[1] + r) + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        xs, ys = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
        return x0, y0, x1, y1, xs, ys

    def translate(self, c, m, r):
        """Đẩy vùng tròn tâm c bán kính r về phía điểm m.

        Hệ số suy giảm k = (1 - d²/r²)² mượt tới biên (không tạo vết cắt). Không gập ảnh
        khi |m - c| < ~0.65 r, nên độ dịch được giới hạn ở 0.5 r.
        """
        roi = self._roi(c, r)
        if roi is None:
            return
        x0, y0, x1, y1, xs, ys = roi
        dx, dy = xs - c[0], ys - c[1]
        d2 = dx * dx + dy * dy
        r2 = r * r
        vx, vy = float(m[0] - c[0]), float(m[1] - c[1])
        vn = (vx * vx + vy * vy) ** 0.5
        if vn > 0.5 * r:
            vx, vy = vx * 0.5 * r / vn, vy * 0.5 * r / vn
        k = np.clip(1 - d2 / r2, 0, 1) ** 2
        self._compose(xs - k * vx, ys - k * vy, x0, y0, x1, y1)

    def scale(self, c, r, s):
        """Phóng to (s>0) / thu nhỏ (s<0) vùng tròn – dùng cho mắt to."""
        roi = self._roi(c, r)
        if roi is None:
            return
        x0, y0, x1, y1, xs, ys = roi
        dx, dy = xs - c[0], ys - c[1]
        d = np.sqrt(dx * dx + dy * dy) / r
        f = 1 - s * (1 - d * d)
        f[d >= 1] = 1
        self._compose(c[0] + dx * f, c[1] + dy * f, x0, y0, x1, y1)

    def apply(self, img, interp=cv2.INTER_LINEAR):
        if not self.changed:
            return img
        return cv2.remap(img, self.mx, self.my, interp, borderMode=cv2.BORDER_REFLECT)


def build_warp(shape, faces: list[F.Face], slim=0.0, chin=0.0, eyes=0.0, nose=0.0) -> WarpMap:
    """slim/eyes/nose: 0..1 ; chin: -1..1 (âm = ngắn lại, dương = dài ra)."""
    h, w = shape[:2]
    wm = WarpMap(h, w)
    for f in faces:
        p = f.pts
        fw = f.width
        center = p[F.NOSE_TIP]

        if slim > 0:
            # đẩy các điểm viền hàm/má vào phía trục giữa mặt
            for side in (F.JAW_RIGHT, F.JAW_LEFT):
                for i in side:
                    c = p[i]
                    target = c + (center - c) * (0.09 * slim)
                    wm.translate(c, target, fw * 0.22)

        if chin != 0:
            c = p[F.CHIN]
            v = c - center
            wm.translate(c, c + v * (0.08 * chin), fw * 0.25)

        if eyes > 0:
            for idx in (F.LEFT_EYE, F.RIGHT_EYE):
                pts = p[idx]
                ec = pts.mean(axis=0)
                ew = pts[:, 0].max() - pts[:, 0].min()
                wm.scale(ec, ew * 1.1, 0.25 * eyes)

        if nose > 0:
            mid = (p[F.NOSE_WINGS[0]] + p[F.NOSE_WINGS[1]]) / 2
            for i in F.NOSE_WINGS:
                c = p[i]
                wm.translate(c, c + (mid - c) * (0.25 * nose), fw * 0.10)
    return wm
