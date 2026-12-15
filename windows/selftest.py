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
    bad = 0
    if "relight" in groups:  # Ánh sáng AI: tạo bản đồ ánh sáng (job nền) rồi áp vào ảnh
        t = time.time()
        st, b = post("/api/relight", {"id": iid, "preset": "golden_hour", "direction": "left", "seed": 1})
        d = json.loads(b) if st == 200 else {}
        jid = d.get("job") or d.get("jid") or d.get("id")
        job = {}
        while jid and time.time() - t < 2400:
            with urllib.request.urlopen(f"{base}/api/job/{jid}") as r:
                job = json.loads(r.read())
            if job.get("finished"):
                break
            time.sleep(5)
        ok = st == 200 and job.get("finished") and not job.get("errors") and job.get("key")
        print(f"{'OK ' if ok else 'LỖI'} ánh sáng AI (tạo): {time.time() - t:.0f}s {b[:200] if st != 200 else job}", flush=True)
        bad += not ok
        if ok:
            cases.append(("ánh sáng AI (áp)", "/api/render", {"id": iid, "settings": {
                "relight_key": job["key"], "relight_preset": "golden_hour", "relight_amount": 1.0}}))

    for name, path, body in cases:
        t = time.time()
        st, b = post(path, body)
        ok = st == 200
        bad += not ok
        print(f"{'OK ' if ok else 'LỖI'} {name}: HTTP {st} ({time.time() - t:.1f}s)" + ("" if ok else "\n" + b.decode("utf-8", "replace")[:4000]), flush=True)
    # Kiểm tra tình trạng từng tính năng (dòng trạng thái trong mỗi tab)
    feats = {"core": ["background", "remove", "upscale"], "codeformer": ["codeformer"], "maxim": ["maxim"],
             "color": ["color"], "relight": ["relight"]}
    for g in groups:
        for f in feats.get(g, []):
            with urllib.request.urlopen(f"{base}/api/check/{f}") as r:
                c = json.loads(r.read())
            bad += not c["ok"]
            print(f"{'OK ' if c['ok'] else 'LỖI'} kiểm tra {f}: {c.get('error') or 'sẵn sàng'} ({c.get('seconds')}s)", flush=True)
    # SeedVR2: mô hình 7GB không tải trong bài thử, nhưng mã nguồn phải nạp được
    from engine import health as H
    try:
        H._seedvr2(); print("OK  mã SeedVR2 nạp được", flush=True)
    except Exception as e:
        bad += 1; print("LỖI mã SeedVR2:", e, flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc(); sys.exit(1)
