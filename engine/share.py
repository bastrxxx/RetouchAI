"""Máy chủ riêng: cho máy khác / điện thoại trong nhóm dùng V-Creative trên máy này.

- Cổng nội bộ của app (127.0.0.1) không đổi. Khi bật chia sẻ, mở thêm một cổng riêng đi qua `Gate`:
  bắt buộc đăng nhập, chỉ nhận địa chỉ mạng nội bộ / Tailscale, chỉ cho gọi các API trong ALLOW.
- Mật khẩu do app sinh ngẫu nhiên; chỉ lưu bản băm (scrypt). Phiên đăng nhập cũng chỉ lưu bản băm.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import socket
import threading
import time
from collections import deque

from . import paths

CONF_FILE = os.path.join(paths.DATA_DIR, "server.json")
DEFAULT_PORT = 8765
COOKIE = "vc_session"
SESSION_DAYS = 30
MAX_UPLOAD = 400 * 1024 * 1024  # mỗi lần gửi ảnh
MAX_JSON = 16 * 1024 * 1024

# "" = chủ máy (cửa sổ app trên máy này); còn lại là mã tài khoản đã đăng nhập từ xa
USER: contextvars.ContextVar[str] = contextvars.ContextVar("vc_user", default="")
REMOTE: contextvars.ContextVar[bool] = contextvars.ContextVar("vc_remote", default=False)

_lock = threading.RLock()


# ---------------------------------------------------------------- cấu hình
def _load() -> dict:
    d = {}
    try:
        with open(CONF_FILE, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        pass
    d.setdefault("enabled", False)
    d.setdefault("port", DEFAULT_PORT)
    d.setdefault("codeformer", False)
    d.setdefault("users", [])
    d.setdefault("sessions", {})
    d.setdefault("place", {"url": "", "use": False})
    return d


CONF = _load()


def _save():
    tmp = CONF_FILE + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(CONF, f, ensure_ascii=False, indent=1)
    os.replace(tmp, CONF_FILE)


# ---------------------------------------------------------------- tài khoản
def _hash(pw: str, salt: str) -> str:
    return hashlib.scrypt(pw.encode(), salt=bytes.fromhex(salt), n=2 ** 14, r=8, p=1).hex()


def _new_password() -> str:
    abc = "abcdefghjkmnpqrstuvwxyz23456789"  # bỏ ký tự dễ nhầm (i, l, o, 0, 1)
    return "-".join("".join(secrets.choice(abc) for _ in range(4)) for _ in range(3))


def _norm_pw(pw: str) -> str:
    return re.sub(r"[\s-]", "", pw).lower()


def users() -> list[dict]:
    with _lock:
        return [{"id": u["id"], "name": u["name"], "last": u.get("last", 0)} for u in CONF["users"]]


def user_name(uid: str) -> str:
    with _lock:
        return next((u["name"] for u in CONF["users"] if u["id"] == uid), "")


def add_user(name: str) -> dict:
    name = " ".join(name.split())[:40]
    if not name:
        raise ValueError("Hãy nhập tên thành viên")
    pw = _new_password()
    with _lock:
        if any(u["name"].casefold() == name.casefold() for u in CONF["users"]):
            raise ValueError("Tên này đã có")
        salt = secrets.token_hex(16)
        u = {"id": secrets.token_hex(6), "name": name, "salt": salt, "hash": _hash(_norm_pw(pw), salt), "last": 0}
        CONF["users"].append(u)
        _save()
    return {"id": u["id"], "name": name, "password": pw}


def _drop_sessions(uid: str):
    CONF["sessions"] = {k: s for k, s in CONF["sessions"].items() if s["uid"] != uid}


def reset_password(uid: str) -> dict:
    pw = _new_password()
    with _lock:
        u = next((u for u in CONF["users"] if u["id"] == uid), None)
        if not u:
            raise ValueError("Không có tài khoản này")
        u["salt"] = secrets.token_hex(16)
        u["hash"] = _hash(_norm_pw(pw), u["salt"])
        _drop_sessions(uid)
        _save()
        return {"id": uid, "name": u["name"], "password": pw}


def remove_user(uid: str):
    with _lock:
        CONF["users"] = [u for u in CONF["users"] if u["id"] != uid]
        _drop_sessions(uid)
        _save()


# ---------------------------------------------------------------- đăng nhập
_fails: dict[str, list[float]] = {}
FAIL_MAX, FAIL_WINDOW = 6, 300


def login(name: str, pw: str, ip: str) -> str:
    """Trả mã phiên. Sai quá nhiều lần (theo địa chỉ hoặc theo tên) -> tạm khoá."""
    name = " ".join(name.split())[:40]
    keys = ["ip:" + ip, "u:" + name.casefold()]
    now = time.time()
    with _lock:
        for k in [k for k, v in _fails.items() if now - v[-1] > FAIL_WINDOW]:
            del _fails[k]
        if any(len([t for t in _fails.get(k, []) if now - t < FAIL_WINDOW]) >= FAIL_MAX for k in keys):
            raise PermissionError("Sai quá nhiều lần. Thử lại sau 5 phút.")
        for k in keys:  # tính trước là sai: gửi dồn nhiều yêu cầu cùng lúc cũng không lách được
            _fails.setdefault(k, []).append(now)
        u = next((dict(u) for u in CONF["users"] if u["name"].casefold() == name.casefold()), None)
    h = _hash(_norm_pw(pw[:100]), u["salt"] if u else "00" * 16)
    if not u or not hmac.compare_digest(h, u["hash"]):
        raise ValueError("Sai tên hoặc mật khẩu")
    tok = secrets.token_urlsafe(32)
    with _lock:
        for k in keys:
            _fails.pop(k, None)
        real = next((x for x in CONF["users"] if x["id"] == u["id"] and x["hash"] == u["hash"]), None)
        if not real:  # vừa bị xoá / đổi mật khẩu
            raise ValueError("Sai tên hoặc mật khẩu")
        real["last"] = int(now)
        CONF["sessions"] = {k: s for k, s in CONF["sessions"].items() if s["exp"] > now}
        CONF["sessions"][_tok(tok)] = {"uid": u["id"], "exp": int(now + SESSION_DAYS * 86400)}
        _save()
    return tok


def _tok(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()


def session_user(tok: str) -> str:
    with _lock:
        s = CONF["sessions"].get(_tok(tok)) if tok else None
        return s["uid"] if s and s["exp"] > time.time() else ""


def logout(tok: str):
    with _lock:
        if CONF["sessions"].pop(_tok(tok), None):
            _save()


# ---------------------------------------------------------------- cổng vào
ID = r"[0-9a-f]{1,32}"
PUBLIC = [("GET", r"/"), ("GET", r"/static/.*"), ("GET", r"/api/hello"), ("POST", r"/api/login")]
ALLOW = [
    ("POST", r"/api/(import|bg_image|ref_image|render|relight|export|upscale_preview|presets|logout)"),
    ("GET", r"/api/(ai_info|config|models|presets)"),
    ("GET", rf"/api/(thumb|original|analyze|upscale_info|job|export)/{ID}"),
    ("GET", rf"/api/export/{ID}/(file/\d{{1,4}}|zip)"),
    ("GET", r"/api/check/[a-z0-9]+"),
    ("DELETE", rf"/api/images/{ID}"),
    ("DELETE", r"/api/presets/[^/]+"),
]
UPLOADS = ("/api/import", "/api/bg_image", "/api/ref_image")
_TAILNET = ipaddress.ip_network("100.64.0.0/10")


def _match(rules, method, path):
    return any(m == method and re.fullmatch(p, path) for m, p in rules)


def _lan(ip: str) -> bool:
    try:
        a = ipaddress.ip_address(ip.split("%")[0])
    except ValueError:
        return False
    a = getattr(a, "ipv4_mapped", None) or a
    return a.is_loopback or a.is_private or a.is_link_local or (a.version == 4 and a in _TAILNET)


def _headers(scope) -> dict:
    return {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope["headers"]}


def _same_origin(h: dict) -> bool:
    o = h.get("origin")
    return not o or o.split("://", 1)[-1].lower() == h.get("host", "").lower()


def cookie_token(cookie: str) -> str:
    for part in cookie.split(";"):
        k, _, v = part.strip().partition("=")
        if k == COOKIE:
            return v
    return ""


async def _deny(send, code: int, msg: str):
    b = msg.encode()
    await send({"type": "http.response.start", "status": code, "headers": [
        (b"content-type", b"text/plain; charset=utf-8"), (b"content-length", str(len(b)).encode()),
        (b"cache-control", b"no-store"), (b"connection", b"close")]})
    await send({"type": "http.response.body", "body": b})


class LocalGuard:
    """Cổng nội bộ: chỉ nhận trang của chính app (chặn trang web lạ gọi lén vào 127.0.0.1)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and not REMOTE.get():
            h = _headers(scope)
            host = h.get("host", "").rsplit(":", 1)[0].lower()
            if host not in ("127.0.0.1", "localhost", "[::1]") or not _same_origin(h):
                return await _deny(send, 403, "Không được phép")
        await self.app(scope, receive, send)


class Gate:
    """Cổng chia sẻ: mọi thứ không nằm trong danh sách cho phép đều bị từ chối."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return
        h, path, method = _headers(scope), scope["path"], scope["method"]
        if not _lan((scope.get("client") or ("", 0))[0]) or not _same_origin(h):
            return await _deny(send, 403, "Không được phép")
        public, uid = _match(PUBLIC, method, path), ""
        if not public:
            uid = session_user(cookie_token(h.get("cookie", "")))
            if not uid:
                return await _deny(send, 401, "Cần đăng nhập")
            if not _match(ALLOW, method, path):
                return await _deny(send, 403, "Chỉ chủ máy mới dùng được chức năng này")
        if method == "POST":
            n = h.get("content-length", "")
            if "transfer-encoding" in h or not n.isdigit():
                return await _deny(send, 411, "Thiếu độ dài dữ liệu")
            if int(n) > (MAX_UPLOAD if path in UPLOADS else 4096 if public else MAX_JSON):
                return await _deny(send, 413, "Tệp quá lớn")
        t1, t2 = USER.set(uid), REMOTE.set(True)
        try:
            await self.app(scope, receive, send)
        finally:
            USER.reset(t1)
            REMOTE.reset(t2)


# ---------------------------------------------------------------- bật / tắt cổng chia sẻ
_srv = None
ERROR = ""


def running() -> bool:
    return bool(_srv and _srv.started and not _srv.should_exit)


def start(app) -> bool:
    """Mở cổng chia sẻ. Lỗi (cổng bận…) được ghi vào ERROR."""
    global _srv, ERROR
    import uvicorn
    stop()
    ERROR = ""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if os.name == "nt":  # không cho chương trình khác chiếm cùng cổng
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", int(CONF["port"])))
    except OSError as e:
        sock.close()
        ERROR = f"Không mở được cổng {CONF['port']}: {e.strerror or e}"
        return False
    # proxy_headers=False: không tin địa chỉ do máy gọi tự khai
    srv = uvicorn.Server(uvicorn.Config(Gate(app), log_level="warning", lifespan="off", proxy_headers=False,
                                        server_header=False, timeout_graceful_shutdown=2))
    threading.Thread(target=lambda: srv.run(sockets=[sock]), daemon=True).start()
    for _ in range(50):
        if srv.started:
            break
        time.sleep(0.1)
    _srv = srv
    return srv.started


def stop():
    global _srv
    s, _srv = _srv, None
    if s:
        s.should_exit = True
        for _ in range(40):  # chờ nhả cổng
            if not s.servers or not any(x.is_serving() for x in s.servers):
                break
            time.sleep(0.1)


def configure(app, enabled=None, port=None, codeformer=None):
    with _lock:
        if port is not None:
            if not 1024 <= port <= 65535:
                raise ValueError("Cổng phải từ 1024 đến 65535")
        changed = (enabled is not None and enabled != CONF["enabled"]) or (port is not None and port != CONF["port"])
        for k, v in (("enabled", enabled), ("port", port), ("codeformer", codeformer)):
            if v is not None:
                CONF[k] = v
        _save()
    if changed or (CONF["enabled"] and not running()):
        start(app) if CONF["enabled"] else stop()


def addresses() -> list[dict]:
    """Các địa chỉ máy khác có thể gõ để vào máy này."""
    import psutil
    out, up = [], psutil.net_if_stats()
    for name, addrs in psutil.net_if_addrs().items():
        if name in up and not up[name].isup:
            continue
        if re.search(r"vEthernet|WSL|VirtualBox|VMware|docker|bridge", name, re.I):
            continue
        for a in addrs:
            if a.family != socket.AF_INET:
                continue
            ip = ipaddress.ip_address(a.address)
            if ip in _TAILNET:
                out.append({"kind": "tailscale", "url": f"http://{ip}:{CONF['port']}"})
            elif ip.is_private and not ip.is_loopback and not ip.is_link_local:
                out.append({"kind": "lan", "url": f"http://{ip}:{CONF['port']}"})
    return sorted(out, key=lambda x: x["kind"])


def status() -> dict:
    return {"enabled": CONF["enabled"], "running": running(), "error": ERROR, "port": CONF["port"],
            "codeformer": CONF["codeformer"], "users": users(), "addresses": addresses() if CONF["enabled"] else []}


# ---------------------------------------------------------------- phía máy trạm: chọn nơi xử lý
def norm_url(u: str) -> str:
    from urllib.parse import urlsplit
    u = u.strip()
    if "://" not in u:
        u = "http://" + u
    p = urlsplit(u)
    if p.scheme not in ("http", "https") or not p.hostname or p.username:
        raise ValueError("Địa chỉ máy chủ không đúng")
    host = f"[{p.hostname}]" if ":" in p.hostname else p.hostname
    port = p.port or (DEFAULT_PORT if p.scheme == "http" else None)
    return f"{p.scheme}://{host}" + (f":{port}" if port else "")


def probe(url: str) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(url + "/api/hello", timeout=5) as r:
            return json.loads(r.read(1000)).get("app") == "V-Creative"
    except Exception:
        return False


def set_place(url: str | None, use: bool):
    with _lock:
        if url is not None:
            CONF["place"]["url"] = url
        CONF["place"]["use"] = use
        _save()


# ---------------------------------------------------------------- hàng đợi (vào trước làm trước)
class Queue:
    def __init__(self):
        self.cv, self.q = threading.Condition(), deque()

    @contextlib.contextmanager
    def turn(self, job: dict | None = None):
        me = object()
        with self.cv:
            self.q.append(me)
            try:
                while self.q[0] is not me:
                    if job is not None:
                        job["ahead"] = self.q.index(me)
                    self.cv.wait()
            except BaseException:
                self.q.remove(me)
                self.cv.notify_all()
                raise
        if job is not None:
            job["ahead"] = 0
        try:
            yield
        finally:
            with self.cv:
                self.q.remove(me)
                self.cv.notify_all()


HEAVY = Queue()    # xuất ảnh, ánh sáng AI, xem thử upscale
PREVIEW = Queue()  # xem trước khi kéo thanh chỉnh
