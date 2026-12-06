; Bộ cài online RetouchAI cho Windows 10/11 (64-bit) — Inno Setup 6.
; Bộ cài chỉ chứa mã app + uv.exe (~15MB). Khi cài: tải Python + thư viện (setup_env.ps1).
; Khi mở app lần đầu: tải mô hình AI từ Hugging Face (kiểm tra SHA-256, tải tiếp khi mất mạng).
; Biên dịch: chạy windows\build.ps1 (tự tải uv.exe và gói tiếng Việt rồi gọi ISCC).

#define AppName "RetouchAI"
#define AppVersion "1.1.0"
#define Src ".."

[Setup]
AppId={{21AF0B56-B77E-49B5-A5CC-6DA467D0160B}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=RetouchAI
DefaultDirName={localappdata}\Programs\{#AppName}
DefaultGroupName={#AppName}
; cài cho người dùng hiện tại: không cần quyền quản trị, không hỏi UAC
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
OutputDir=..\dist
OutputBaseFilename=RetouchAI-Setup-{#AppVersion}
SetupIconFile=..\RetouchAI.ico
UninstallDisplayIcon={app}\RetouchAI.ico
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
DisableProgramGroupPage=yes
; ~3GB thư viện + ~2GB mô hình cơ bản (thêm 8GB nếu tải SeedVR2 / tách nền HR)
ExtraDiskSpaceRequired=5500000000

[Languages]
Name: "vi"; MessagesFile: "Vietnamese.isl"

[Messages]
vi.WelcomeLabel2=Bộ cài sẽ cài [name/ver].%n%nCần kết nối Internet: bộ cài tải Python và thư viện (~0,5–3GB tùy máy), lần đầu mở app sẽ tải thêm mô hình AI (~1,8GB).%n%nNên đóng các ứng dụng khác trước khi tiếp tục.

[Tasks]
Name: "desktopicon"; Description: "Tạo biểu tượng trên màn hình"; GroupDescription: "Tuỳ chọn:"

[Files]
Source: "{#Src}\desktop.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Src}\server.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Src}\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Src}\RetouchAI.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Src}\engine\*"; DestDir: "{app}\engine"; Excludes: "__pycache__\*,*.pyc"; Flags: ignoreversion recursesubdirs
Source: "{#Src}\static\*"; DestDir: "{app}\static"; Flags: ignoreversion recursesubdirs
Source: "{#Src}\third_party\*"; DestDir: "{app}\third_party"; Excludes: ".git\*,__pycache__\*,*.pyc,example_workflows\*,docs\*,build_models.py"; Flags: ignoreversion recursesubdirs
Source: "{#Src}\windows\setup_env.ps1"; DestDir: "{app}\windows"; Flags: ignoreversion
Source: "{#Src}\windows\requirements-win.txt"; DestDir: "{app}\windows"; Flags: ignoreversion
Source: "{#Src}\windows\tools\uv.exe"; DestDir: "{app}\tools"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: """{app}\desktop.py"""; WorkingDir: "{app}"; IconFilename: "{app}\RetouchAI.ico"; AppUserModelID: "RetouchAI.App"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: """{app}\desktop.py"""; WorkingDir: "{app}"; IconFilename: "{app}\RetouchAI.ico"; AppUserModelID: "RetouchAI.App"; Tasks: desktopicon
Name: "{autoprograms}\Sửa lỗi cài đặt RetouchAI"; Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\windows\setup_env.ps1"" -AppDir ""{app}"""; WorkingDir: "{app}"

[Run]
Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: """{app}\desktop.py"""; WorkingDir: "{app}"; Description: "Mở RetouchAI"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\cache"
Type: filesandordirs; Name: "{app}\engine\__pycache__"
Type: files; Name: "{app}\setup_env.log"

[Code]
procedure CurStepChanged(CurStep: TSetupStep);
var
  Code: Integer;
begin
  if CurStep = ssPostInstall then
  begin
    WizardForm.StatusLabel.Caption := 'Đang tải Python và thư viện AI (xem cửa sổ dòng lệnh, 5–15 phút)…';
    if not Exec('powershell.exe',
        '-NoProfile -ExecutionPolicy Bypass -File "' + ExpandConstant('{app}\windows\setup_env.ps1') +
        '" -AppDir "' + ExpandConstant('{app}') + '"',
        ExpandConstant('{app}'), SW_SHOWNORMAL, ewWaitUntilTerminated, Code) or (Code <> 0) then
      MsgBox('Chưa cài xong thư viện (thường do mất mạng).' + #13#10 +
             'Hãy kiểm tra Internet rồi mở "Sửa lỗi cài đặt RetouchAI" trong menu Start để chạy lại.' + #13#10 +
             'Nhật ký: ' + ExpandConstant('{app}\setup_env.log'), mbError, MB_OK);
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Models: String;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    Models := ExpandConstant('{localappdata}\RetouchAI');
    if DirExists(Models) and
       (MsgBox('Xoá luôn mô hình AI đã tải và preset (' + Models + ', có thể tới 10GB)?' + #13#10 +
               'Chọn "No" nếu định cài lại sau để khỏi phải tải lại.', mbConfirmation, MB_YESNO) = IDYES) then
      DelTree(Models, True, True, True);
  end;
end;
