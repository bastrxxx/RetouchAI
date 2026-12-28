"""Kiểm thử máy chủ riêng (đăng nhập, tách ảnh từng người, danh sách API cho phép, hàng đợi).
Chạy: python tests/test_share.py   (dùng thư mục dữ liệu tạm, không đụng dữ liệu thật)"""
import http.client, io, json, os, socket, sys, tempfile, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import paths as P
MODELS = P.MODELS_DIR
TMP = tempfile.mkdtemp()
P.DATA_DIR = TMP  # trước khi nạp server/share
import server as SV
from engine import share as SH
import uvicorn
from PIL import Image

assert SH.CONF_FILE.startswith(TMP) and SV.PRESETS_FILE.startswith(TMP)


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]


LOCAL, PUB = port(), port()
threading.Thread(target=lambda: uvicorn.run(SV.app, host="127.0.0.1", port=LOCAL, log_level="error"), daemon=True).start()
time.sleep(1)


def call(p, method, path, body=None, cookie="", headers=None):
    c = http.client.HTTPConnection("127.0.0.1", p, timeout=300)
    h = dict(headers or {})
    if cookie: h["Cookie"] = f"{SH.COOKIE}={cookie}"
    if isinstance(body, (dict, list)): body = json.dumps(body).encode(); h["Content-Type"] = "application/json"
    c.request(method, path, body, h)
    r = c.getresponse(); d = r.read()
    return r.status, d, r


def js(x): return json.loads(x[1])


def upload(p, name, cookie="", color=(200, 80, 60), size=(320, 240)):
    b = io.BytesIO(); Image.new("RGB", size, color).save(b, "PNG")
    body = (f'--X\r\nContent-Disposition: form-data; name="files"; filename="{name}"\r\nContent-Type: image/png\r\n\r\n').encode() + b.getvalue() + b"\r\n--X--\r\n"
    return js(call(p, "POST", "/api/import", body, cookie, {"Content-Type": "multipart/form-data; boundary=X"}))[0]


def login(n, pw):
    s, d, r = call(PUB, "POST", "/api/login", {"name": n, "password": pw})
    ck = r.getheader("Set-Cookie") or ""
    return s, ck.split(";")[0].partition("=")[2], ck


n = 0
def ok(cond, what):
    global n
    n += 1
    print(("OK   " if cond else "FAIL ") + what, flush=True)
    if not cond: os._exit(1)


# --- bật chia sẻ, tạo thành viên
ok(not SH.running(), "mặc định không mở cổng")
s = js(call(LOCAL, "POST", "/api/share", {"enabled": True, "port": PUB}))
ok(s["running"] and not s["error"], "bật cổng chia sẻ")
A = js(call(LOCAL, "POST", "/api/share/users", {"name": "An"})); B = js(call(LOCAL, "POST", "/api/share/users", {"name": "Bình"}))
ok(call(LOCAL, "POST", "/api/share/users", {"name": "an"})[0] == 400, "không cho trùng tên")
raw = open(SH.CONF_FILE, encoding="utf-8").read()
ok(A["password"] not in raw and A["password"].replace("-", "") not in raw, "không lưu mật khẩu dạng đọc được")
ok(os.name == "nt" or os.stat(SH.CONF_FILE).st_mode & 0o077 == 0, "tệp cấu hình chỉ chủ máy đọc được")

# --- chưa đăng nhập
ok(call(PUB, "GET", "/")[0] == 200 and call(PUB, "GET", "/static/app.js")[0] == 200, "trang đăng nhập mở được")
for m, p in [("GET", "/api/config"), ("GET", "/api/share"), ("POST", "/api/render"), ("GET", "/docs"), ("GET", "/openapi.json"), ("POST", "/api/import_paths")]:
    ok(call(PUB, m, p, {} if m == "POST" else None)[0] == 401, f"chưa đăng nhập bị chặn: {m} {p}")
for p in ("/static/../server.py", "/static/%2e%2e/server.py", "/static/..%2f..%2fserver.json", "/static//etc/passwd"):
    ok(call(PUB, "GET", p)[0] in (401, 404), f"không đọc được tệp ngoài: {p}")

# --- đăng nhập
ok(login("An", "sai")[0] == 403, "sai mật khẩu")
st, ca, full = login("an", A["password"].upper().replace("-", " "))
ok(st == 200 and "HttpOnly" in full and "samesite=strict" in full.lower(), "đăng nhập đúng, cookie HttpOnly + SameSite=Strict")
_, cb, _ = login("Bình", B["password"])
ok(ca not in open(SH.CONF_FILE).read(), "không lưu mã phiên dạng đọc được")
cfg = js(call(PUB, "GET", "/api/config", None, ca))
ok(cfg["remote"] and cfg["user"] == "An" and not cfg["default_export"] and cfg["place"] is None, "cấu hình cho thành viên không lộ đường dẫn")

# --- API của chủ máy bị chặn từ xa
for m, p in [("GET", "/api/share"), ("POST", "/api/share"), ("POST", "/api/share/users"), ("POST", "/api/import_paths"), ("POST", "/api/reveal"),
             ("POST", "/api/restart"), ("POST", "/api/models/download"), ("POST", "/api/models/repair"), ("POST", "/api/place"),
             ("DELETE", f"/api/share/users/{B['id']}"), ("GET", "/openapi.json"), ("POST", "/api/%69mport_paths"), ("GET", "/api/share/")]:
    ok(call(PUB, m, p, {} if m == "POST" else None, ca)[0] == 403, f"thành viên bị chặn: {m} {p}")
ok(call(PUB, "POST", "/api/render", {}, ca, {"Origin": "http://xau.example"})[0] == 403, "chặn trang web khác gọi vào")
ok(call(LOCAL, "GET", "/api/share", headers={"Host": "xau.example"})[0] == 403, "cổng nội bộ chặn tên miền lạ")
ok(call(LOCAL, "POST", "/api/presets", {}, headers={"Origin": "http://xau.example"})[0] == 403, "cổng nội bộ chặn trang web lạ")
ok(call(PUB, "POST", "/api/import", None, ca, {"Content-Length": str(10**10)})[0] == 413, "chặn tệp quá lớn")
ok(not SH._lan("8.8.8.8") and not SH._lan("::ffff:8.8.8.8") and SH._lan("192.168.1.5") and SH._lan("100.100.1.1") and not SH._lan("100.128.0.1"), "chỉ nhận địa chỉ nội bộ / Tailscale")

# --- tách ảnh giữa các tài khoản và chủ máy
ia, ib, io_ = upload(PUB, "../../x/ảnh An.png", ca)["id"], upload(PUB, "b.png", cb)["id"], upload(LOCAL, "owner.png")["id"]
ok(SV.IMAGES[ia].name == "ảnh An.png", "bỏ đường dẫn trong tên tệp gửi lên")
for i, w in ((ib, "Bình"), (io_, "chủ máy")):
    for p in (f"/api/thumb/{i}", f"/api/original/{i}", f"/api/analyze/{i}", f"/api/upscale_info/{i}"):
        ok(call(PUB, "GET", p, None, ca)[0] == 404, f"An không xem được ảnh của {w}: {p.split('/')[2]}")
    ok(call(PUB, "POST", "/api/render", {"id": i, "settings": {}}, ca)[0] == 404, f"An không xử lý được ảnh của {w}")
    call(PUB, "DELETE", f"/api/images/{i}", None, ca)
    ok(i in SV.IMAGES, f"An không xoá được ảnh của {w}")
ok(call(LOCAL, "GET", f"/api/thumb/{ia}")[0] == 404, "chủ máy không xem ảnh của thành viên qua app")
ok(call(PUB, "POST", "/api/render", {"id": ia, "settings": {"exposure": 0.3}}, ca)[0] == 200, "An chỉnh được ảnh của mình")
call(PUB, "POST", "/api/presets", {"name": "p", "settings": {}}, ca)
ok(len(js(call(PUB, "GET", "/api/presets", None, ca))) == 1 and js(call(PUB, "GET", "/api/presets", None, cb)) == [] and js(call(LOCAL, "GET", "/api/presets")) == [], "preset tách riêng")
ok(SV._allowed({"cf_amount": 1})["cf_amount"] == 1, "chủ máy vẫn dùng CodeFormer")
t = SH.REMOTE.set(True); ok(SV._allowed({"cf_amount": 1})["cf_amount"] == 0, "thành viên không dùng được CodeFormer khi chưa bật"); SH.REMOTE.reset(t)


# --- xuất ảnh
def export(p, ids, c="", **kw):
    r = call(p, "POST", "/api/export", {"items": [{"id": i, "settings": {}} for i in ids], **kw}, c)
    if r[0] != 200: return r[0], None
    j = js(r)["job"]
    while True:
        d = js(call(p, "GET", f"/api/export/{j}", None, c))
        if d["finished"]: return j, d
        time.sleep(0.1)


evil = os.path.join(TMP, "evil")
ia2 = upload(PUB, "ảnh An.png", ca, (10, 200, 30))["id"]
j, d = export(PUB, [ia, ia2, ib], ca, folder=evil, suffix="/../../../evil")
ok(not os.path.exists(evil) and d["folder"] == "" and d["files"] == ["ảnh An_retouch.jpg", "ảnh An_retouch_2.jpg"] and len(d["errors"]) == 1, "xuất từ xa: không chọn được thư mục, không ghi đè, không lấy được ảnh người khác")
ok(export(PUB, [ia], ca, format="x/../../y")[0] == 422, "chặn định dạng lạ")
s, body, r = call(PUB, "GET", f"/api/export/{j}/file/0", None, ca)
ok(s == 200 and Image.open(io.BytesIO(body)).size == (320, 240) and "attachment" in r.getheader("content-disposition"), "tải ảnh về")
s, body, _ = call(PUB, "GET", f"/api/export/{j}/zip", None, ca)
import zipfile
ok(s == 200 and len(zipfile.ZipFile(io.BytesIO(body)).namelist()) == 2, "tải ZIP")
ok(call(PUB, "GET", f"/api/export/{j}/file/0", None, cb)[0] == 404 and call(PUB, "GET", f"/api/export/{j}", None, cb)[0] == 404, "Bình không tải được tệp của An")
out = os.path.join(TMP, "out")
_, d = export(LOCAL, [io_], folder=out)
ok(d["files"] == [os.path.join(out, "owner_retouch.jpg")] and os.path.exists(d["files"][0]), "chủ máy vẫn xuất vào thư mục đã chọn")

# --- hàng đợi: đúng thứ tự, một việc một lúc
q, order, active, peak = SH.Queue(), [], 0, 0
def work(k):
    global active, peak
    with q.turn(jobs[k]):
        active += 1; peak = max(peak, active); order.append(k); time.sleep(0.05); active -= 1
jobs = [{} for _ in range(6)]; th = [threading.Thread(target=work, args=(k,)) for k in range(6)]
for x in th: x.start(); time.sleep(0.005)
ok(max(x.get("ahead", 0) for x in jobs) >= 3, "báo số việc phía trước")
for x in th: x.join()
ok(order == list(range(6)) and peak == 1, "vào trước làm trước, mỗi lúc một việc")

# --- dọn dữ liệu, thu hồi quyền
jd = os.path.join(SV.EXPORT_TMP, j)
SV._sweep(time.time() + 1.5 * 3600); ok(not os.path.exists(jd) and ia in SV.IMAGES, "ảnh xuất bị xoá sau 1 giờ")
SV._sweep(time.time() + 3 * 3600); ok(ia not in SV.IMAGES and io_ in SV.IMAGES, "ảnh thành viên bị xoá sau 2 giờ không dùng, ảnh chủ máy giữ nguyên")
ib = upload(PUB, "b.png", cb)["id"]
ok(call(PUB, "POST", "/api/logout", {}, ca)[0] == 200 and call(PUB, "GET", "/api/config", None, ca)[0] == 401, "đăng xuất")
old = B["password"]; B = js(call(LOCAL, "POST", f"/api/share/users/{B['id']}/reset"))
ok(call(PUB, "GET", "/api/config", None, cb)[0] == 401 and login("Bình", old)[0] == 403, "đổi mật khẩu: phiên và mật khẩu cũ hết hiệu lực")
_, cb, _ = login("Bình", B["password"])
call(LOCAL, "DELETE", f"/api/share/users/{B['id']}")
ok(call(PUB, "GET", "/api/config", None, cb)[0] == 401 and ib not in SV.IMAGES, "xoá thành viên: thoát ngay, xoá ảnh")
codes = [login("An", "x")[0] for _ in range(8)]
ok(codes[-1] == 429 and login("An", A["password"])[0] == 429, "sai nhiều lần bị khoá tạm")

# --- chọn nơi xử lý
ok(js(call(LOCAL, "POST", "/api/place", {"url": f"127.0.0.1:{PUB}", "use": True}))["url"] == f"http://127.0.0.1:{PUB}", "nối được máy chủ")
ok(call(LOCAL, "POST", "/api/place", {"url": f"127.0.0.1:{port()}", "use": True})[0] == 400, "máy chủ tắt: báo lỗi, không chuyển")
ok(call(LOCAL, "POST", "/api/place", {"url": "file:///etc/passwd", "use": True})[0] == 400, "chỉ nhận http/https")
call(LOCAL, "POST", "/api/share", {"enabled": False})
with socket.socket() as sk: ok(sk.connect_ex(("127.0.0.1", PUB)) != 0, "tắt chia sẻ: cổng đóng")
ok(js(call(LOCAL, "POST", "/api/share", {"enabled": True}))["running"], "bật lại được")
print(f"\n{n} mục đều đạt", flush=True); os._exit(0)
