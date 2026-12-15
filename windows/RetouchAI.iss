; Bộ cài online V-Creative (trước đây là RetouchAI) cho Windows 10/11 (64-bit) — Inno Setup 6.
; Bộ cài chỉ chứa mã app + uv.exe (~15MB). Khi cài: tải Python + thư viện (setup_env.ps1).
; Khi mở app lần đầu: tải mô hình AI từ Hugging Face (kiểm tra SHA-256, tải tiếp khi mất mạng).
; Biên dịch: chạy windows\build.ps1 (tự tải uv.exe và gói tiếng Việt rồi gọi ISCC).

#define AppName "V-Creative"
#define AppVersion "1.2.0"
#define Src ".."

[Setup]
AppId={{21AF0B56-B77E-49B5-A5CC-6DA467D0160B}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=V-Creative
; giữ thư mục cũ "RetouchAI" để cập nhật đè dùng lại thư viện/mô hình
DefaultDirName={localappdata}\Programs\RetouchAI
DefaultGroupName={#AppName}
; cài cho người dùng hiện tại: không cần quyền quản trị, không hỏi UAC
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
OutputDir=..\dist
OutputBaseFilename=V-Creative-Setup-{#AppVersion}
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
Source: "{#Src}\windows\selftest.py"; DestDir: "{app}\windows"; Flags: ignoreversion
Source: "{#Src}\windows\requirements-win.txt"; DestDir: "{app}\windows"; Flags: ignoreversion
Source: "{#Src}\windows\tools\uv.exe"; DestDir: "{app}\tools"; Flags: ignoreversion

[InstallDelete]
; lối tắt tên cũ (RetouchAI) của các bản trước
Type: files; Name: "{autoprograms}\RetouchAI.lnk"
Type: files; Name: "{autodesktop}\RetouchAI.lnk"
Type: files; Name: "{autoprograms}\Sửa lỗi cài đặt RetouchAI.lnk"

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: "-X utf8 ""{app}\desktop.py"""; WorkingDir: "{app}"; IconFilename: "{app}\RetouchAI.ico"; AppUserModelID: "VCreative.App"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: "-X utf8 ""{app}\desktop.py"""; WorkingDir: "{app}"; IconFilename: "{app}\RetouchAI.ico"; AppUserModelID: "VCreative.App"; Tasks: desktopicon
Name: "{autoprograms}\Sửa lỗi cài đặt V-Creative"; Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\windows\setup_env.ps1"" -AppDir ""{app}"""; WorkingDir: "{app}"

[Run]
Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: "-X utf8 ""{app}\desktop.py"""; WorkingDir: "{app}"; Description: "Mở V-Creative"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\cache"
Type: filesandordirs; Name: "{app}\engine\__pycache__"
Type: files; Name: "{app}\setup_env.log"

[Code]
var
  EnvPct: Integer;

// Đọc các dòng "##P <phần trăm> <giai đoạn> <chi tiết>" do setup_env.ps1 in ra -> cập nhật thanh tiến độ của bộ cài
procedure OnSetupLog(const S: String; const Error, FirstLine: Boolean);
var
  L, Stage, Detail, Txt: String;
  P: Integer;
begin
  L := Trim(S);
  if Copy(L, 1, 4) <> '##P ' then Exit;
  Delete(L, 1, 4);
  P := Pos(' ', L);
  if P = 0 then Exit;
  EnvPct := StrToIntDef(Copy(L, 1, P - 1), EnvPct);
  Delete(L, 1, P);
  P := Pos(' ', L);
  if P = 0 then begin Stage := L; Detail := ''; end
  else begin Stage := Copy(L, 1, P - 1); Detail := Trim(Copy(L, P + 1, Length(L))); end;
  if Stage = 'python' then Txt := 'Đang tải Python 3.12…'
  else if Stage = 'venv' then Txt := 'Đang tạo môi trường Python…'
  else if Stage = 'resolve' then Txt := 'Đang chọn bộ thư viện phù hợp với máy (' + Detail + ')…'
  else if Stage = 'deps' then Txt := 'Đang tải thư viện AI…'
  else if Stage = 'dl' then Txt := 'Đang tải ' + Detail + '…'
  else if Stage = 'install' then Txt := 'Đang cài thư viện…'
  else if Stage = 'installed' then Txt := 'Đã cài thư viện, đang dọn dẹp…'
  else if Stage = 'check' then Txt := 'Đang kiểm tra…'
  else if (Stage = 'done') and (Detail = 'partial') then Txt := 'Xong (dùng thư viện cũ; chạy "Sửa lỗi cài đặt" khi có mạng để cài nốt).'
  else if Stage = 'done' then Txt := 'Hoàn tất.'
  else Txt := '';
  if Txt <> '' then
  begin
    WizardForm.StatusLabel.Caption := 'Đang cài thư viện AI (5–15 phút, tuỳ tốc độ mạng)';
    WizardForm.FilenameLabel.Caption := Txt;
  end;
  WizardForm.ProgressGauge.Position := WizardForm.ProgressGauge.Min +
    (WizardForm.ProgressGauge.Max - WizardForm.ProgressGauge.Min) * EnvPct div 100;
end;

// Vài dòng cuối của nhật ký để hiện trong hộp báo lỗi
function LogTail(const Path: String; N: Integer): String;
var
  Lines: TArrayOfString;
  I, Start: Integer;
begin
  Result := '';
  if not LoadStringsFromFile(Path, Lines) then Exit;
  Start := GetArrayLength(Lines) - N;
  if Start < 0 then Start := 0;
  for I := Start to GetArrayLength(Lines) - 1 do
    if Trim(Lines[I]) <> '' then Result := Result + Copy(Lines[I], 1, 160) + #13#10;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Code: Integer;
begin
  if CurStep = ssPostInstall then
  begin
    EnvPct := 0;
    WizardForm.StatusLabel.Caption := 'Đang cài thư viện AI (5–15 phút, tuỳ tốc độ mạng)';
    WizardForm.FilenameLabel.Caption := 'Đang chuẩn bị…';
    WizardForm.ProgressGauge.Position := WizardForm.ProgressGauge.Min;
    // Chạy ẩn (không mở cửa sổ PowerShell); tiến độ hiện trên thanh của bộ cài
    if not ExecAndLogOutput('powershell.exe',
        '-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "' + ExpandConstant('{app}\windows\setup_env.ps1') +
        '" -AppDir "' + ExpandConstant('{app}') + '" -Quiet',
        ExpandConstant('{app}'), SW_HIDE, ewWaitUntilTerminated, Code, @OnSetupLog) or (Code <> 0) then
      SuppressibleMsgBox('Chưa cài xong thư viện.' + #13#10 +
             'Hãy kiểm tra Internet rồi mở "Sửa lỗi cài đặt V-Creative" trong menu Start để chạy lại.' + #13#10#13#10 +
             'Chi tiết (gửi phần này nếu cần hỗ trợ):' + #13#10 +
             LogTail(ExpandConstant('{app}\setup_env.log'), 12) + #13#10 +
             'Nhật ký đầy đủ: ' + ExpandConstant('{app}\setup_env.log'), mbError, MB_OK, IDOK);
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
