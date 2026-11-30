# Dựng môi trường Python cho RetouchAI trên Windows (bộ cài gọi script này sau khi chép tệp).
# Tải Python 3.12 + thư viện (~0,5GB máy không có NVIDIA, ~3GB máy có NVIDIA vì kèm CUDA) bằng uv.
# Chạy lại được nhiều lần: phần đã có sẽ được bỏ qua. Mô hình AI tải sau, khi mở app lần đầu.
param([string]$AppDir = (Split-Path -Parent $PSScriptRoot))

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Host.UI.RawUI.WindowTitle = "RetouchAI - Đang cài thư viện"

$uv = Join-Path $AppDir "tools\uv.exe"
$venv = Join-Path $AppDir ".venv"
$log = Join-Path $AppDir "setup_env.log"
# Giữ Python, bộ nhớ đệm của uv trong thư mục app để gỡ cài đặt sạch sẽ
$env:UV_PYTHON_INSTALL_DIR = Join-Path $AppDir "python"
$env:UV_CACHE_DIR = Join-Path $AppDir "cache"
$env:UV_LINK_MODE = "copy"
$env:UV_HTTP_TIMEOUT = "300"

function Step($msg) { Write-Host ""; Write-Host "==> $msg" -ForegroundColor Cyan }

Start-Transcript -Path $log -Append | Out-Null
try {
    $gpu = ""
    try { $gpu = (Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join ", " } catch {}
    Write-Host "Card đồ hoạ: $gpu"
    if ($gpu -match "NVIDIA") { Write-Host "Có card NVIDIA: sẽ cài PyTorch bản CUDA (~2,5GB) để chạy AI nhanh." }
    else { Write-Host "Không có card NVIDIA: cài PyTorch bản CPU. Upscale tạo chi tiết (SeedVR2) sẽ không dùng được." }

    Step "Tải Python 3.12"
    & $uv python install 3.12
    if ($LASTEXITCODE) { throw "Không tải được Python (mã $LASTEXITCODE)" }

    if (-not (Test-Path (Join-Path $venv "Scripts\python.exe"))) {
        Step "Tạo môi trường"
        & $uv venv --python 3.12 --python-preference only-managed $venv
        if ($LASTEXITCODE) { throw "Không tạo được môi trường (mã $LASTEXITCODE)" }
    }

    Step "Tải và cài thư viện (có thể mất 5-15 phút tùy mạng)"
    $req = Join-Path $AppDir "windows\requirements-win.txt"
    for ($i = 1; $i -le 3; $i++) {
        & $uv pip install --python (Join-Path $venv "Scripts\python.exe") --torch-backend auto -r $req
        if (-not $LASTEXITCODE) { break }
        if ($i -eq 3) { throw "Cài thư viện thất bại sau 3 lần (mã $LASTEXITCODE). Kiểm tra mạng rồi chạy lại bộ cài." }
        Write-Host "Lỗi mạng? Thử lại sau 10 giây ($i/3)..." -ForegroundColor Yellow
        Start-Sleep 10
    }

    Step "Kiểm tra"
    & (Join-Path $venv "Scripts\python.exe") -c "import torch, onnxruntime, cv2, mediapipe, webview; print('torch', torch.__version__, 'CUDA:', torch.cuda.is_available()); print('onnxruntime', onnxruntime.get_available_providers())"
    if ($LASTEXITCODE) { throw "Thư viện cài chưa đúng (mã $LASTEXITCODE)" }

    # Dọn bộ nhớ đệm tải về (~2-3GB) để tiết kiệm ổ đĩa
    & $uv cache clean | Out-Null
    Write-Host ""; Write-Host "Xong. Mở RetouchAI để tải mô hình AI lần đầu." -ForegroundColor Green
    Stop-Transcript | Out-Null
    exit 0
}
catch {
    Write-Host ""; Write-Host "LỖI: $_" -ForegroundColor Red
    Write-Host "Nhật ký: $log"
    Stop-Transcript | Out-Null
    Start-Sleep 3
    exit 1
}
