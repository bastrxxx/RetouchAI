# RetouchAI

Ứng dụng chỉnh ảnh chân dung bằng AI cho macOS, quy trình lấy cảm hứng từ các phần mềm như Evoto:
preset bên trái, ảnh ở giữa, công cụ bên phải, dải ảnh bên dưới, đồng bộ thông số, so sánh trước/sau.

Giao diện flat design, font Manrope (nhúng sẵn, chạy offline).

## Mở app

`~/Applications/RetouchAI.app` (bấm đúp). Nhật ký lỗi: `~/Library/Logs/RetouchAI.log`.

Chạy từ mã nguồn: `.venv/bin/python desktop.py` (cửa sổ app) hoặc `--serve` (mở bằng trình duyệt ở cổng 7870).

## Tính năng

- **Chân dung**: xoá mụn/khuyết điểm · làm mịn da giữ texture · đều màu · sáng da · hồng hào ·
  quầng thâm & bọng mắt · sáng mắt · mắt to · trắng răng · son môi · thon mặt · cằm · thon mũi
- **Màu (kiểu Lightroom)**: cân bằng trắng · phơi sáng, tương phản, vùng sáng/tối, trắng/đen · Texture, Clarity,
  Dehaze, độ tươi, bão hoà · đường cong tông màu RGB/R/G/B · HSL 8 dải màu · Color Grading 3 vùng + toàn cục
  (bánh xe màu, hoà trộn, cân bằng) · làm nét, khử nhiễu, khử nhiễu màu · vignette, hạt film · histogram
- **Nền**: xoá nền (PNG), màu trơn, xoá phông, thay ảnh nền — BiRefNet Matting → closed-form matting từng sợi
  tóc ở 2048px → Blur-Fusion khử màu nền dính viền (tuỳ chọn BiRefNet HR Matting 2048 cho độ nét cao nhất) · cọ **Giữ lại** / **Xoá nền** để sửa vùng chọn bằng tay
- **Nâng cấp (Upscale AI 2×/4×)**: mặc định **SeedVR2** (diffusion transformer 1 bước) tạo chi tiết thật như ảnh chụp độ phân giải cao
  (~3 phút cho ảnh kết quả 8MP); chế độ **Nhanh**: DAT2 dựng lại chi tiết thật (tóc, mi, kết cấu da, vải), tự nhận biết ảnh sạch hay ảnh nén/nhiễu
  để chọn mô hình; GFPGAN phục hồi khuôn mặt nhỏ/mờ (giữ đường nét và màu da); xem thử trước/sau; áp khi xuất ảnh
- **Xoá** (giống Remove Tool của Photoshop): tô lên vật cần xoá, AI LaMa lấp lại; nốt nhỏ được vá tức thì
- 9 preset đề xuất + lưu preset riêng · lịch sử & hoàn tác · đồng bộ thông số theo nhóm
- Nhập JPG/PNG/TIFF/HEIC/RAW (CR2, NEF, ARW, DNG…) · xuất JPG/PNG/TIFF hàng loạt, chọn kích thước

Phím tắt: cuộn chuột / pinch để zoom quanh con trỏ (Shift + cuộn để kéo ảnh) · ⌘O nhập · ⌘E xuất · ⌘Z / ⇧⌘Z · giữ B xem ảnh gốc · ←/→ chuyển ảnh · ⌘0 vừa khung · ⌘1 100% ·
bấm đúp ảnh để zoom · khi dùng cọ: `[` `]` đổi cỡ, giữ Space để kéo ảnh.

## Mô hình (đều cho phép dùng thương mại)

| Việc | Mô hình | Giấy phép |
|---|---|---|
| Điểm mốc khuôn mặt | MediaPipe Face Landmarker | Apache 2.0 |
| Tách nền | BiRefNet Matting, BiRefNet HR Matting (ONNX), Portrait / General (rembg) | MIT |
| Viền tóc | pymatting (closed-form matting) | MIT |
| Khử màu nền dính viền | Blur-Fusion (Forte & Pitié 2021) | thuật toán, tự cài đặt |
| Upscale ảnh | 4xBHI_dat2_real, 4xNomos2_hq_dat2 (Philip Hofmann, DAT2) | CC-BY-4.0 (ghi công tác giả) |
| Upscale tạo chi tiết | SeedVR2 3B (ByteDance Seed) qua numz/ComfyUI-SeedVR2_VideoUpscaler | Apache 2.0 |
| Phục hồi khuôn mặt | GFPGAN v1.4 (TencentARC) | Apache 2.0 |
| Xoá vật thể | LaMa (ONNX, Carve/LaMa-ONNX) | Apache 2.0 |
| Đọc RAW | rawpy (LibRaw) | MIT / LGPL |

## Cấu trúc

- `desktop.py` – khởi chạy server + cửa sổ (pywebview), hộp thoại chọn tệp/thư mục
- `server.py` – FastAPI: nhập ảnh, render preview, xuất hàng loạt, preset
- `static/` – giao diện (HTML/CSS/JS thuần, font Manrope)
- `engine/` – `skin` (da, xoá mụn), `inpaint` (cọ Xoá), `features` (mắt/răng/môi), `reshape` (khuôn mặt), `color`, `background`, `pipeline`

Hiệu năng (M1 Max): preview ~0,26 giây mỗi lần kéo slider; xuất ảnh 24MP ~5 giây (thêm ~40 giây nếu tách nền).

## Máy chủ riêng cho nhóm

Bấm **Máy này** trên thanh trên cùng → bật **Cho nhóm dùng máy này làm máy chủ** → thêm thành viên. Thành viên mở địa chỉ
(hoặc quét mã QR) bằng trình duyệt trên máy tính / điện thoại, hoặc bấm **Máy này** trong app của họ rồi nhập địa chỉ.

- Cùng Wi-Fi: dùng địa chỉ mạng nội bộ. Từ xa: cài Tailscale ở cả hai đầu, không mở cổng trên modem.
- Mỗi người chỉ thấy ảnh của mình; ảnh tự xoá sau 2 giờ không dùng, ảnh đã xuất giữ 1 giờ.
- CodeFormer mặc định tắt với thành viên (giấy phép phi thương mại).
- Kiểm thử: `python tests/test_share.py`
