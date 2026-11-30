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
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("RetouchAI.App")
        except Exception:
            pass
        return
    if sys.platform != "darwin":
        return
    try:
        from AppKit import NSApplication, NSImage
        from Foundation import NSBundle

        NSBundle.mainBundle().infoDictionary()["CFBundleName"] = "RetouchAI"
        icns = os.path.abspath(os.path.join(ROOT, "..", "AppIcon.icns"))
        if os.path.exists(icns):
            NSApplication.sharedApplication().setApplicationIconImage_(NSImage.alloc().initWithContentsOfFile_(icns))
    except Exception as e:
        print("branding skipped:", e, flush=True)


def main():
    port = free_port(7870 if "--serve" in sys.argv else 7860)
    threading.Thread(target=run_server, args=(port,), daemon=True).start()
    from server import warmup
    threading.Thread(target=warmup, daemon=True).start()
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
    webview.create_window("RetouchAI", url, js_api=NativeApi(), width=1440, height=900,
                          min_size=(1100, 680), background_color="#0f1013", text_select=False)
    webview.start(icon=icon if os.path.exists(icon) else None)
    os._exit(0)


if __name__ == "__main__":
    main()
