# RetouchAI cho Windows – bộ cài online

**Bộ cài ~20MB.** Khi cài, nó tự tải phần còn lại:

| Lúc nào | Tải gì | Dung lượng |
|---|---|---|
| Trong lúc cài | Python 3.12 + thư viện (PyTorch bản CUDA nếu máy có card NVIDIA, bản CPU nếu không) | ~3GB / ~0,6GB |
| Lần đầu mở app | Mô hình cơ bản: tách nền, khuôn mặt, cọ Xoá, upscale nhanh | 1,8GB |
| Khi bấm dùng | Tách nền HR 2048 | 1,1GB |
| Khi bấm dùng (cần card NVIDIA) | Upscale tạo chi tiết SeedVR2 | 7,3GB |

Mô hình tải từ kho `huggingface.co/jackiekiller/RetouchAI-models`, mỗi tệp được kiểm tra SHA-256,
mất mạng thì tải tiếp từ chỗ dừng. Thêm nguồn dự phòng (máy chủ nội bộ…) bằng biến môi trường
`RETOUCHAI_MIRRORS="https://may-chu/RetouchAI-models/"` (cùng cấu trúc thư mục với kho).

Cài cho người dùng hiện tại vào `%LOCALAPPDATA%\Programs\RetouchAI` (không cần quyền quản trị).
Mô hình nằm ở `%LOCALAPPDATA%\RetouchAI\models`. Gỡ cài đặt sẽ hỏi có xoá mô hình không.

## Yêu cầu máy
- Windows 10 (1809+) hoặc 11, 64-bit; WebView2 (có sẵn trên Windows 11 và Windows 10 cập nhật).
- Ổ đĩa trống: ~6GB (thêm ~8GB nếu tải SeedVR2 và tách nền HR).
- SeedVR2: card NVIDIA, khuyên dùng ≥12GB VRAM (8GB chạy được nhưng chậm hơn). Tách nền, cọ Xoá chạy trên mọi
  card qua DirectML (NVIDIA / AMD / Intel), không có card vẫn chạy bằng CPU.

## Đóng gói bộ cài
**Cách 1 – trên một máy Windows:**
```
winget install JRSoftware.InnoSetup
powershell -ExecutionPolicy Bypass -File windows\build.ps1
```
Kết quả: `dist\V-Creative-Setup-1.2.0.exe`.

**Cách 2 – không cần máy Windows:** đẩy thư mục này lên một kho GitHub, vào tab *Actions* → *Build Windows installer*
→ *Run workflow*. Tải file `.exe` ở mục *Artifacts* khi chạy xong (~5 phút).

## Gỡ lỗi
- Cài thư viện lỗi (mất mạng): mở **“Sửa lỗi cài đặt RetouchAI”** trong menu Start để chạy lại.
- Nhật ký cài: `%LOCALAPPDATA%\Programs\RetouchAI\setup_env.log`; nhật ký app: `%LOCALAPPDATA%\RetouchAI\logs\RetouchAI.log`.
