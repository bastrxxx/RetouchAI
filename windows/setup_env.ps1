# Dựng môi trường Python cho RetouchAI trên Windows (bộ cài gọi script này sau khi chép tệp).
# Tải Python 3.12 + thư viện (~0,5GB máy không có NVIDIA, ~3GB máy có NVIDIA vì kèm CUDA) bằng uv.
# Chạy lại được nhiều lần: phần đã có sẽ được bỏ qua. Mô hình AI tải sau, khi mở app lần đầu.
param([string]$AppDir = (Split-Path -Parent $PSScriptRoot), [switch]$Quiet)

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
try { $Host.UI.RawUI.WindowTitle = "V-Creative - Đang cài thư viện" } catch {}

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

# Python 3.12 chính thức (gói NuGet của python.org): giải nén thẳng vào thư mục app, không tạo junction.
# (Python do uv quản lý dùng junction "cpython-3.12-…" -> trên một số máy bị chặn: os error 448 untrusted mount point)
$PyVer = "3.12.10"
$PySha = "0eb85c2dfccccf1b17352de4c397f69194035b7d37149eacc16f1147d93de3b8"
$PyUrls = @("https://api.nuget.org/v3-flatcontainer/python/$PyVer/python.$PyVer.nupkg",
            "https://huggingface.co/jackiekiller/RetouchAI-models/resolve/main/python/python.$PyVer.nupkg")
$pyHome = Join-Path $AppDir "python\py$PyVer"
$basePy = Join-Path $pyHome "tools\python.exe"

function Get-Python {
    if (Test-Path $basePy) { return $true }
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $tmp = Join-Path $env:TEMP "retouchai-python-$PyVer.zip"
    foreach ($u in $PyUrls) {
        for ($i = 1; $i -le 2; $i++) {
            try {
                Log "Tải $u (lần $i)"
                $ProgressPreference = "SilentlyContinue"
                Invoke-WebRequest -Uri $u -OutFile $tmp -UseBasicParsing -TimeoutSec 300
                $fs = [IO.File]::OpenRead($tmp)
                try { $h = -join ([Security.Cryptography.SHA256]::Create().ComputeHash($fs) | ForEach-Object { $_.ToString("x2") }) } finally { $fs.Dispose() }
                if ($h -ne $PySha) { throw "sai SHA-256 ($h)" }
                if (Test-Path $pyHome) { Remove-Item -Recurse -Force $pyHome }
                Add-Type -AssemblyName System.IO.Compression.FileSystem
                [IO.Compression.ZipFile]::ExtractToDirectory($tmp, $pyHome)
                Remove-Item $tmp -Force -ErrorAction SilentlyContinue
                if (Test-Path $basePy) { return $true }
                throw "gói Python thiếu tools\python.exe"
            } catch { Log "  lỗi: $_" "Yellow"; Start-Sleep 3 }
        }
    }
    return $false
}

# Tắt RetouchAI đang mở (tiến trình chạy từ thư mục app) để thư viện không bị khoá khi cập nhật
$procs = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith($AppDir, [StringComparison]::OrdinalIgnoreCase) -and $_.Id -ne $PID })
foreach ($p in $procs) {
    Log "Tắt tiến trình đang chạy: $($p.ProcessName) ($($p.Id))"
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
}
if ($procs.Count) { Start-Sleep 2 }

# Môi trường cũ (cài đè bản trước) còn chạy được và không dựa vào junction của uv thì dùng lại
$venvOk = $false
$cfg = Join-Path $venv "pyvenv.cfg"
if ((Test-Path $py) -and (Test-Path $cfg)) {
    $home_ = (Get-Content $cfg | Where-Object { $_ -match '^home\s*=' }) -join ""
    if ($home_ -match [regex]::Escape($pyHome)) {
        $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
        & $py -c "import sys; assert sys.version_info[:2] == (3, 12)" 2>$null
        $venvOk = ($LASTEXITCODE -eq 0)
        $ErrorActionPreference = $old
    }
    Log "Môi trường Python có sẵn: $(if ($venvOk) { 'dùng lại' } else { 'tạo lại' }) ($home_)"
}
if (-not $venvOk) {
    Progress 2 python ""
    Step "Tải Python $PyVer"
    if (-not (Get-Python)) { Fail "Không tải được Python $PyVer (kiểm tra Internet, tường lửa hoặc phần mềm diệt virus)" }
    # Dọn môi trường và Python cũ do uv quản lý (có junction) từ các bản trước
    if (Test-Path $venv) {
        # Xoá bằng uv/cmd (Remove-Item của PowerShell 5.1 lỗi với đường dẫn dài trong site-packages)
        cmd /c "rd /s /q `"\\?\$venv`"" 2>$null
        if (Test-Path $venv) {
            $aside = "$venv-old-$([DateTime]::Now.Ticks)"
            Log "Không xoá hết được môi trường cũ, chuyển sang $aside" "Yellow"
            try { [IO.Directory]::Move($venv, $aside) } catch { Log "  lỗi: $_" "Yellow" }
        }
    }
    Get-ChildItem (Join-Path $AppDir "python") -Directory -Filter "cpython-*" -ErrorAction SilentlyContinue | ForEach-Object {
        if ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) { cmd /c rmdir "$($_.FullName)" 2>$null }
        else { Remove-Item -Recurse -Force $_.FullName -ErrorAction SilentlyContinue }
    }
    Progress 8 venv ""
    Step "Tạo môi trường"
    if ((Run $uv @("venv", "--clear", "--python", $basePy, $venv)) -ne 0) { Fail "Không tạo được môi trường Python" }
}

$req = Join-Path $AppDir "windows\requirements-win.txt"
$checkArgs = @("-c", "import torch, onnxruntime, cv2, mediapipe, webview, diffusers, transformers; print('torch', torch.__version__, 'CUDA:', torch.cuda.is_available()); print('onnxruntime', onnxruntime.get_available_providers())")

# Dấu môi trường: mã danh sách thư viện + loại PyTorch đã cài. Cập nhật app mà danh sách không đổi -> dùng lại, không tải gì.
$stampFile = Join-Path $venv "retouchai-env.txt"
function Get-Sha([string]$path) {
    $fs = [IO.File]::OpenRead($path)
    try { return -join ([Security.Cryptography.SHA256]::Create().ComputeHash($fs) | ForEach-Object { $_.ToString("x2") }) } finally { $fs.Dispose() }
}
$reqSha = Get-Sha $req
$prevSha = ""; $prevBackend = ""
if ($venvOk -and (Test-Path $stampFile)) {
    $kv = @{}; Get-Content $stampFile | ForEach-Object { $k, $v = $_ -split "=", 2; if ($k) { $kv[$k.Trim()] = "$v".Trim() } }
    $prevSha = $kv["req"]; $prevBackend = $kv["backend"]
}
function Save-Stamp([string]$backend) {
    [IO.File]::WriteAllText($stampFile, "req=$reqSha`r`nbackend=$backend`r`n")
}

$forced = [bool]$env:RETOUCHAI_TORCH_BACKENDS
if ($venvOk -and -not $forced -and $prevSha -eq $reqSha) {
    Step "Kiểm tra thư viện có sẵn"
    Progress 50 check ""
    if ((Run $py $checkArgs) -eq 0) {
        Log ""; Log "Thư viện không đổi so với bản trước: dùng lại, không cần tải thêm." "Green"
        Get-ChildItem $AppDir -Directory -Filter ".venv-old-*" -ErrorAction SilentlyContinue | ForEach-Object { cmd /c "rd /s /q `"\\?\$($_.FullName)`"" 2>$null }
        Progress 100 done ""
        $logw.Close()
        exit 0
    }
    Log "Thư viện có sẵn bị hỏng, cài lại phần thiếu..." "Yellow"
}

Step "Tải và cài thư viện (có thể mất 5-15 phút tùy mạng; cập nhật chỉ tải phần mới)"
# Thứ tự thử: loại đã dùng lần trước (chỉ tải phần mới) -> CUDA hợp với driver (auto) -> CUDA 12.6 (driver cũ hơn) -> CPU (luôn chạy được)
$backends = if ($nvidia) { @("auto", "cu126", "cpu") } else { @("cpu") }
if ($prevBackend) { $backends = @($prevBackend) + @($backends | Where-Object { $_ -ne $prevBackend }) }
if ($forced) { $backends = $env:RETOUCHAI_TORCH_BACKENDS -split "," }  # để kiểm thử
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
if (-not $ok) {
    # Cập nhật: tải phần mới thất bại nhưng thư viện cũ vẫn chạy -> vẫn dùng được, không báo lỗi
    if ($venvOk -and ((Run $py $checkArgs) -eq 0)) {
        Log ""; Log "Chưa tải được thư viện mới (mạng?). Vẫn dùng thư viện cũ; tính năng mới có thể chưa chạy. Khi có mạng, mở 'Sửa lỗi cài đặt V-Creative' để cài nốt." "Yellow"
        Progress 100 done "partial"
        $logw.Close()
        exit 0
    }
    Fail "Cài thư viện thất bại. Kiểm tra Internet rồi mở 'Sửa lỗi cài đặt V-Creative' trong menu Start."
}
if ($nvidia -and $used -eq "cpu") { Log "Chú ý: đã phải dùng PyTorch bản CPU. Hãy cập nhật driver NVIDIA rồi chạy 'Sửa lỗi cài đặt V-Creative' để dùng GPU." "Yellow" }

Progress 93 check ""
Step "Kiểm tra"
$code = Run $py $checkArgs
if ($code -ne 0) { Fail "Thư viện cài chưa đúng (mã $code)" }
Save-Stamp $used

# Dọn bộ nhớ đệm tải về (~2-3GB) để tiết kiệm ổ đĩa
Run $uv @("cache", "clean") | Out-Null
Log ""; Log "Xong. Mở V-Creative; mô hình AI nào còn thiếu sẽ được tải khi cần, mô hình đã có được dùng lại." "Green"
Get-ChildItem $AppDir -Directory -Filter ".venv-old-*" -ErrorAction SilentlyContinue | ForEach-Object { cmd /c "rd /s /q `"\\?\$($_.FullName)`"" 2>$null }
Progress 100 done $(if ($nvidia -and $used -eq "cpu") { "cpu-fallback" } else { "" })
$logw.Close()
exit 0
