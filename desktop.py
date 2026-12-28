"""Khởi chạy RetouchAI: server nội bộ + cửa sổ ứng dụng riêng.

  python desktop.py            # mở cửa sổ app
  python desktop.py --serve    # chỉ chạy server (mở bằng trình duyệt, để phát triển)
"""
import os
import socket
import sys
import threading
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

if sys.platform == "win32" and not sys.flags.utf8_mode and "--no-utf8" not in sys.argv:
    # Windows: chạy lại ở chế độ UTF-8 (mặc định Python đọc/ghi tệp bằng bảng mã cp1252 -> lỗi tiếng Việt)
    import subprocess
    sys.exit(subprocess.call([sys.executable, "-X", "utf8", os.path.abspath(__file__), *sys.argv[1:], "--no-utf8"]))

if sys.stdout is None or sys.stderr is None:
    # Windows chạy bằng pythonw.exe (không có cửa sổ dòng lệnh): ghi log ra tệp, tránh lỗi khi in
    _logdir = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "RetouchAI", "logs")
    os.makedirs(_logdir, exist_ok=True)
    _log = open(os.path.join(_logdir, "RetouchAI.log"), "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = _log


def free_port(start=7860):
    for p in range(start, start + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    raise RuntimeError("Không còn cổng trống")


def run_server(port):
    import uvicorn

    from server import app
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


class NativeApi:
    """Hàm gọi từ JavaScript qua window.pywebview.api (hộp thoại chọn tệp/thư mục của hệ điều hành)."""

    def open_files(self):
        import webview
        types = ("Ảnh (*.jpg;*.jpeg;*.png;*.tif;*.tiff;*.heic;*.webp;*.cr2;*.cr3;*.nef;*.arw;*.dng;*.raf;*.orf;*.rw2)",
                 "Tất cả (*.*)")
        r = webview.windows[0].create_file_dialog(webview.OPEN_DIALOG, allow_multiple=True, file_types=types)
        return list(r or [])

    def choose_folder(self):
        import webview
        r = webview.windows[0].create_file_dialog(webview.FOLDER_DIALOG)
        return r[0] if r else ""


def _branding():
    if sys.platform == "win32":
        try:  # icon riêng trên thanh taskbar thay vì icon Python
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("VCreative.App")
        except Exception:
            pass
        return
    if sys.platform != "darwin":
        return
    try:
        from AppKit import NSApplication, NSImage
        from Foundation import NSBundle

        NSBundle.mainBundle().infoDictionary()["CFBundleName"] = "V-Creative"
        icns = os.path.abspath(os.path.join(ROOT, "..", "AppIcon.icns"))
        if os.path.exists(icns):
            NSApplication.sharedApplication().setApplicationIconImage_(NSImage.alloc().initWithContentsOfFile_(icns))
    except Exception as e:
        print("branding skipped:", e, flush=True)


# ---------------------------------------------------------------- chỉ một cửa sổ app
_LOCK = None


def _single_instance(wait=0.0) -> bool:
    """Giữ khoá độc quyền suốt lúc app chạy. Đã có app khác đang mở -> False (sau khi chờ tối đa `wait` giây)."""
    global _LOCK
    path = os.path.join(_data_dir(), "app.lock")
    end = time.time() + wait
    while True:
        try:
            fh = open(path, "a+")
            if sys.platform == "win32":
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _LOCK = fh
            return True
        except OSError:
            try:
                fh.close()
            except Exception:
                pass
            if time.time() >= end:
                return False
            time.sleep(0.3)


def _data_dir():
    if sys.platform == "win32":
        d = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "RetouchAI")
    elif sys.platform == "darwin":
        d = os.path.expanduser("~/Library/Application Support/RetouchAI")
    else:
        d = os.path.expanduser("~/.local/share/RetouchAI")
    os.makedirs(d, exist_ok=True)
    return d


def _focus_existing():
    """Đưa cửa sổ V-Creative đang mở lên trước."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        u = ctypes.windll.user32
        hwnd = u.FindWindowW(None, "V-Creative")
        if hwnd:
            u.ShowWindow(hwnd, 9)  # SW_RESTORE
            u.SetForegroundWindow(hwnd)
    except Exception:
        pass


def restart():
    """Khởi động lại app (sau khi tải xong mô hình): mở tiến trình mới rồi thoát tiến trình này.
    Tiến trình mới chờ khoá được nhả rồi mới mở cửa sổ."""
    import subprocess
    args = [sys.executable, "-X", "utf8", os.path.abspath(__file__), "--restarted"]
    kw = {}
    if sys.platform == "win32":
        kw["creationflags"] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    subprocess.Popen(args, cwd=ROOT, close_fds=True, **kw)
    time.sleep(0.3)
    os._exit(0)


def main():
    if "--serve" not in sys.argv and not _single_instance(wait=20 if "--restarted" in sys.argv else 0):
        print("V-Creative đang mở: chuyển sang cửa sổ đang chạy.", flush=True)
        _focus_existing()
        return
    port = free_port(7870 if "--serve" in sys.argv else 7860)
    threading.Thread(target=run_server, args=(port,), daemon=True).start()
    from server import start_sharing, warmup
    threading.Thread(target=warmup, daemon=True).start()
    start_sharing()
    url = f"http://127.0.0.1:{port}/"
    for _ in range(100):  # chờ server sẵn sàng
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.1)
    print("RetouchAI running at", url, flush=True)

    if "--serve" in sys.argv:
        threading.Event().wait()
        return

    import webview
    _branding()
    icon = os.path.join(ROOT, "RetouchAI.ico")
    webview.settings["ALLOW_DOWNLOADS"] = True  # tải ảnh đã xuất từ máy chủ riêng về máy này
    webview.create_window("V-Creative", url, js_api=NativeApi(), width=1440, height=900,
                          min_size=(1100, 680), background_color="#0f1013", text_select=False)
    # private_mode=False: nhớ đăng nhập máy chủ riêng giữa các lần mở app
    webview.start(icon=icon if os.path.exists(icon) else None, private_mode=False,
                  storage_path=os.path.join(_data_dir(), "webview"))
    os._exit(0)


if __name__ == "__main__":
    main()
