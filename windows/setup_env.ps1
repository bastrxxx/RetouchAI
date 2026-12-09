# Dựng môi trường Python cho RetouchAI trên Windows (bộ cài gọi script này sau khi chép tệp).
# Tải Python 3.12 + thư viện (~0,5GB máy không có NVIDIA, ~3GB máy có NVIDIA vì kèm CUDA) bằng uv.
# Chạy lại được nhiều lần: phần đã có sẽ được bỏ qua. Mô hình AI tải sau, khi mở app lần đầu.
param([string]$AppDir = (Split-Path -Parent $PSScriptRoot))

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Host.UI.RawUI.WindowTitle = "RetouchAI - Đang cài thư viện"

$uv = Join-Path $AppDir "tools\uv.exe"
$venv = Join-Path $AppDir ".venv"
$py = Join-Path $venv "Scripts\python.exe"
$log = Join-Path $AppDir "setup_env.log"
# Giữ Python, bộ nhớ đệm của uv trong thư mục app để gỡ cài đặt sạch sẽ
$env:UV_PYTHON_INSTALL_DIR = Join-Path $AppDir "python"
$env:UV_CACHE_DIR = Join-Path $AppDir "cache"
$env:UV_LINK_MODE = "copy"
$env:UV_HTTP_TIMEOUT = "300"
$env:UV_NO_PROGRESS = "1"
$env:NO_COLOR = "1"

function Log($msg, $color = "Gray") {
    Write-Host $msg -ForegroundColor $color
    Add-Content -Path $log -Value $msg -Encoding UTF8
}
function Step($msg) { Log ""; Log "==> $msg" "Cyan" }
# Chạy lệnh ngoài, ghi cả stdout + stderr vào nhật ký; trả về mã thoát
function Run([string]$exe, [string[]]$argv) {
    Log ("> " + (Split-Path -Leaf $exe) + " " + ($argv -join " ")) "DarkGray"
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $exe @argv 2>&1 | ForEach-Object { Log "$_" }
    $code = $LASTEXITCODE
    $ErrorActionPreference = $old
    return $code
}
function Fail($msg) {
    Log ""; Log "LỖI: $msg" "Red"; Log "Nhật ký: $log"
    Start-Sleep 5
    exit 1
}

Set-Content -Path $log -Value "=== RetouchAI setup $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" -Encoding UTF8
Log ("Windows " + [Environment]::OSVersion.Version + ", thư mục: $AppDir")

$gpu = ""
try { $gpu = (Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join ", " } catch {}
Log "Card đồ hoạ: $gpu"
$nvidia = $gpu -match "NVIDIA"
if ($nvidia) {
    try { Log ("Driver NVIDIA: " + ((& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader) -join "; ")) } catch {}
    Log "Có card NVIDIA: sẽ cài PyTorch bản CUDA (~2,5GB) để chạy AI nhanh."
} else {
    Log "Không có card NVIDIA: cài PyTorch bản CPU. Một số tính năng AI nặng sẽ chạy chậm hoặc không dùng được."
}

Step "Tải Python 3.12"
if ((Run $uv @("python", "install", "3.12")) -ne 0) { Fail "Không tải được Python (kiểm tra Internet)" }

if (-not (Test-Path $py)) {
    Step "Tạo môi trường"
    if ((Run $uv @("venv", "--python", "3.12", "--python-preference", "only-managed", $venv)) -ne 0) { Fail "Không tạo được môi trường Python" }
}

Step "Tải và cài thư viện (có thể mất 5-15 phút tùy mạng)"
$req = Join-Path $AppDir "windows\requirements-win.txt"
# Thứ tự thử: CUDA hợp với driver (auto) -> CUDA 12.6 (driver cũ hơn) -> CPU (luôn chạy được)
$backends = if ($nvidia) { @("auto", "cu126", "cpu") } else { @("cpu") }
if ($env:RETOUCHAI_TORCH_BACKENDS) { $backends = $env:RETOUCHAI_TORCH_BACKENDS -split "," }  # để kiểm thử
$ok = $false
foreach ($b in $backends) {
    for ($i = 1; $i -le 2 -and -not $ok; $i++) {
        Log ""; Log "Cài thư viện với PyTorch '$b' (lần $i)..." "Yellow"
        $code = Run $uv @("pip", "install", "--python", $py, "--torch-backend", $b, "-r", $req)
        if ($code -eq 0) { $ok = $true; $used = $b }
        elseif ($i -lt 2) { Log "Thất bại (mã $code). Thử lại sau 10 giây..." "Yellow"; Start-Sleep 10 }
    }
    if ($ok) { break }
    Log "Không cài được với '$b', chuyển sang lựa chọn tiếp theo." "Yellow"
}
if (-not $ok) { Fail "Cài thư viện thất bại. Kiểm tra Internet rồi mở 'Sửa lỗi cài đặt RetouchAI' trong menu Start." }
if ($nvidia -and $used -eq "cpu") { Log "Chú ý: đã phải dùng PyTorch bản CPU. Hãy cập nhật driver NVIDIA rồi chạy 'Sửa lỗi cài đặt RetouchAI' để dùng GPU." "Yellow" }

Step "Kiểm tra"
$code = Run $py @("-c", "import torch, onnxruntime, cv2, mediapipe, webview, diffusers, transformers; print('torch', torch.__version__, 'CUDA:', torch.cuda.is_available()); print('onnxruntime', onnxruntime.get_available_providers())")
if ($code -ne 0) { Fail "Thư viện cài chưa đúng (mã $code)" }

# Dọn bộ nhớ đệm tải về (~2-3GB) để tiết kiệm ổ đĩa
Run $uv @("cache", "clean") | Out-Null
Log ""; Log "Xong. Mở RetouchAI để tải mô hình AI lần đầu." "Green"
exit 0
