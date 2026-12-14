# Dựng môi trường Python cho RetouchAI trên Windows (bộ cài gọi script này sau khi chép tệp).
# Tải Python 3.12 + thư viện (~0,5GB máy không có NVIDIA, ~3GB máy có NVIDIA vì kèm CUDA) bằng uv.
# Chạy lại được nhiều lần: phần đã có sẽ được bỏ qua. Mô hình AI tải sau, khi mở app lần đầu.
param([string]$AppDir = (Split-Path -Parent $PSScriptRoot), [switch]$Quiet)

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
try { $Host.UI.RawUI.WindowTitle = "RetouchAI - Đang cài thư viện" } catch {}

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
# Không tạo lối tắt python3.12.exe trong ~/.local/bin và không ghi Python vào Registry (app không cần;
# cài đè bản cũ có thể bị từ chối ở hai bước này)
$env:UV_PYTHON_INSTALL_BIN = "0"
$env:UV_PYTHON_INSTALL_REGISTRY = "0"

# Nhật ký: mở tệp một lần, cho phép chương trình khác (diệt virus, bộ cài) đọc cùng lúc -> không bị lỗi khoá tệp
$fs = [System.IO.File]::Open($log, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::ReadWrite)
$logw = New-Object System.IO.StreamWriter($fs, (New-Object System.Text.UTF8Encoding($true)))
$logw.AutoFlush = $true
$quiet = $Quiet -or [bool]$env:RETOUCHAI_QUIET  # bộ cài chạy ẩn: chỉ in dòng tiến độ cho bộ cài đọc
function Log($msg, $color = "Gray") {
    if (-not $quiet) { Write-Host $msg -ForegroundColor $color }
    try { $logw.WriteLine($msg) } catch {}
}
# Dòng tiến độ (ASCII) cho bộ cài: "##P <phần trăm> <giai đoạn> <chi tiết>"
function Progress([int]$pct, [string]$stage, [string]$detail = "") {
    [Console]::Out.WriteLine("##P $pct $stage $detail"); [Console]::Out.Flush()
}
$script:pct = 10
function Step($msg) { Log ""; Log "==> $msg" "Cyan" }
# Chạy lệnh ngoài, ghi cả stdout + stderr vào nhật ký; trả về mã thoát
function Run([string]$exe, [string[]]$argv) {
    Log ("> " + (Split-Path -Leaf $exe) + " " + ($argv -join " ")) "DarkGray"
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $exe @argv 2>&1 | ForEach-Object {
        $l = "$_"; Log $l
        if ($l -match '^\s*Resolved (\d+) packages') { $script:pct = 15; Progress 15 deps "" }
        elseif ($l -match '^\s*Downloading (\S+) \(([^)]+)\)') { $script:pct = [Math]::Min(75, $script:pct + 2); Progress $script:pct dl "$($Matches[1]) ($($Matches[2]))" }
        elseif ($l -match '^\s*Prepared \d+ packages') { $script:pct = 80; Progress 80 install "" }
        elseif ($l -match '^\s*Installed \d+ packages') { $script:pct = 90; Progress 90 installed "" }
    }
    $code = $LASTEXITCODE
    $ErrorActionPreference = $old
    return $code
}
function Fail($msg) {
    Log ""; Log "LỖI: $msg" "Red"; Log "Nhật ký: $log"
    Progress 100 fail ""
    $logw.Close()
    if (-not $quiet) { Start-Sleep 5 }
    exit 1
}

Log "=== RetouchAI setup $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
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

# Môi trường cũ (cài đè bản trước) còn chạy được thì dùng lại, bỏ qua bước tải Python
$venvOk = $false
if (Test-Path $py) {
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $py -c "import sys; assert sys.version_info[:2] == (3, 12)" 2>$null
    $venvOk = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $old
    Log "Môi trường Python có sẵn: $(if ($venvOk) { 'dùng lại' } else { 'hỏng, tạo lại' })"
}
if (-not $venvOk) {
    Progress 2 python ""
    Step "Tải Python 3.12"
    $pyOk = $false
    for ($i = 1; $i -le 3 -and -not $pyOk; $i++) {
        $code = Run $uv @("python", "install", "3.12")
        if ($code -eq 0) { $pyOk = $true } else { Log "Tải Python thất bại (mã $code), thử lại ($i/3)..." "Yellow"; Start-Sleep 5 }
    }
    if (Test-Path $venv) { Remove-Item -Recurse -Force $venv -ErrorAction SilentlyContinue }
    Progress 8 venv ""
    Step "Tạo môi trường"
    # Python do uv tải về; không có thì dùng Python 3.12 đã cài sẵn trên máy (nếu có)
    $pref = if ($pyOk) { "only-managed" } else { "system" }
    if (-not $pyOk) { Log "Thử dùng Python 3.12 có sẵn trên máy..." "Yellow" }
    if ((Run $uv @("venv", "--python", "3.12", "--python-preference", $pref, $venv)) -ne 0) {
        Fail "Không tải được Python 3.12 (kiểm tra Internet, tường lửa hoặc phần mềm diệt virus)"
    }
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
        $script:pct = 10; Progress 10 resolve $b
        $code = Run $uv @("pip", "install", "--python", $py, "--torch-backend", $b, "-r", $req)
        if ($code -eq 0) { $ok = $true; $used = $b }
        elseif ($i -lt 2) { Log "Thất bại (mã $code). Thử lại sau 10 giây..." "Yellow"; Start-Sleep 10 }
    }
    if ($ok) { break }
    Log "Không cài được với '$b', chuyển sang lựa chọn tiếp theo." "Yellow"
}
if (-not $ok) { Fail "Cài thư viện thất bại. Kiểm tra Internet rồi mở 'Sửa lỗi cài đặt RetouchAI' trong menu Start." }
if ($nvidia -and $used -eq "cpu") { Log "Chú ý: đã phải dùng PyTorch bản CPU. Hãy cập nhật driver NVIDIA rồi chạy 'Sửa lỗi cài đặt RetouchAI' để dùng GPU." "Yellow" }

Progress 93 check ""
Step "Kiểm tra"
$code = Run $py @("-c", "import torch, onnxruntime, cv2, mediapipe, webview, diffusers, transformers; print('torch', torch.__version__, 'CUDA:', torch.cuda.is_available()); print('onnxruntime', onnxruntime.get_available_providers())")
if ($code -ne 0) { Fail "Thư viện cài chưa đúng (mã $code)" }

# Dọn bộ nhớ đệm tải về (~2-3GB) để tiết kiệm ổ đĩa
Run $uv @("cache", "clean") | Out-Null
Log ""; Log "Xong. Mở RetouchAI để tải mô hình AI lần đầu." "Green"
Progress 100 done $(if ($nvidia -and $used -eq "cpu") { "cpu-fallback" } else { "" })
$logw.Close()
exit 0
