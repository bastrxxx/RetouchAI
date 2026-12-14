"""Tự kiểm tra RetouchAI sau khi cài: chạy server thật, tải mô hình, gọi từng chức năng AI.

  .venv\\Scripts\\python.exe windows\\selftest.py ảnh.jpg [nhóm mô hình ...]

In lỗi đầy đủ (traceback) của chức năng nào hỏng; thoát mã 1 nếu có lỗi.
"""
import json
import os
import socket
import sys
import threading
import time
import traceback
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
sys.path.insert(0, ROOT)


def main():
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    img = os.path.abspath(sys.argv[1])
    groups = sys.argv[2:] or ["core", "color"]

    from engine import models_dl as DL
    for g in groups:
        if not DL.status()["groups"][g]["installed"]:
            print(f"== tải mô hình {g}", flush=True)
            DL.start([g])
            time.sleep(1)
            while DL.STATE["running"]:
                time.sleep(2)
            if DL.STATE["error"]:
                print("LỖI tải:", DL.STATE["error"]); return 1

    import uvicorn
    from server import app
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    threading.Thread(target=lambda: uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning"), daemon=True).start()
    for _ in range(200):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.1)
    base = f"http://127.0.0.1:{port}"

    def post(path, body):
        req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    st, b = post("/api/import_paths", {"paths": [img]})
    info = json.loads(b)[0]
    if "error" in info:
        print("LỖI mở ảnh:", info["error"]); return 1
    iid = info["id"]

    cases = [
        ("render cơ bản", "/api/render", {"id": iid, "settings": {}}),
        ("da mặt", "/api/render", {"id": iid, "settings": {"smooth": 0.6}}),
        ("xoá nền", "/api/render", {"id": iid, "settings": {"bg_mode": "transparent"}}),
        ("đổi nền màu", "/api/render", {"id": iid, "settings": {"bg_mode": "color", "bg_color": "#3366cc"}}),
        ("làm mờ nền", "/api/render", {"id": iid, "settings": {"bg_mode": "blur"}}),
        ("màu cơ bản", "/api/render", {"id": iid, "settings": {"exposure": 0.3, "saturation": 0.2}}),
        ("màu tự động AI", "/api/render", {"id": iid, "settings": {"auto_color": 1.0}}),
        ("nâng cấp (nhanh)", "/api/upscale_preview", {"id": iid, "settings": {"upscale": 2, "up_engine": "fast"}}),
    ]
    if "codeformer" in groups:
        cases.append(("CodeFormer", "/api/render", {"id": iid, "settings": {"cf_amount": 1.0}}))
    if "maxim" in groups:
        cases.append(("MAXIM khử nhiễu", "/api/render", {"id": iid, "settings": {"mx_tasks": ["denoise"]}}))
    if "relight" in groups:
        st, b = post("/api/relight", {"id": iid, "preset": "golden_hour", "direction": "left", "seed": 1})
        jid = json.loads(b).get("job") or json.loads(b).get("id")
        print("relight job", st, b[:200], flush=True)

    bad = 0
    for name, path, body in cases:
        t = time.time()
        st, b = post(path, body)
        ok = st == 200
        bad += not ok
        print(f"{'OK ' if ok else 'LỖI'} {name}: HTTP {st} ({time.time() - t:.1f}s)" + ("" if ok else "\n" + b.decode("utf-8", "replace")[:4000]), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc(); sys.exit(1)
