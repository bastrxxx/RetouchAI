# Đóng gói bộ cài RetouchAI cho Windows. Chạy trên máy Windows có Inno Setup 6:
#   winget install JRSoftware.InnoSetup      (hoặc tải tại jrsoftware.org)
#   powershell -ExecutionPolicy Bypass -File windows\build.ps1
# Kết quả: dist\V-Creative-Setup-1.2.0.exe (~20MB)
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$UvVersion = "0.13.8"
$UvSha256 = "529e78a9cec6cd7e3e014f7ecd8bda0c113969d4ed0f2efeedb85c30943325b8"

# 1) uv.exe (công cụ cài Python + thư viện), kiểm tra SHA-256
$uvExe = Join-Path $here "tools\uv.exe"
if (-not (Test-Path $uvExe)) {
    New-Item -ItemType Directory -Force (Join-Path $here "tools") | Out-Null
    $zip = Join-Path $env:TEMP "uv-$UvVersion.zip"
    Invoke-WebRequest "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip
    if ((Get-FileHash $zip -Algorithm SHA256).Hash.ToLower() -ne $UvSha256) { throw "uv.zip sai SHA-256" }
    Expand-Archive $zip -DestinationPath (Join-Path $env:TEMP "uv-$UvVersion") -Force
    Copy-Item (Join-Path $env:TEMP "uv-$UvVersion\uv.exe") $uvExe
}

# 2) Gói ngôn ngữ tiếng Việt cho Inno Setup
$isl = Join-Path $here "Vietnamese.isl"
if (-not (Test-Path $isl)) {
    Invoke-WebRequest "https://raw.githubusercontent.com/jrsoftware/issrc/main/Files/Languages/Unofficial/Vietnamese.isl" -OutFile $isl
}

# 3) Biên dịch
$iscc = @("${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
          "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw "Chưa có Inno Setup 6. Cài bằng: winget install JRSoftware.InnoSetup" }
& $iscc (Join-Path $here "RetouchAI.iss")
if ($LASTEXITCODE) { throw "ISCC lỗi ($LASTEXITCODE)" }
Get-ChildItem (Join-Path $here "..\dist\*.exe") | ForEach-Object { "{0}  {1:N1} MB" -f $_.FullName, ($_.Length / 1MB) }
