# -*- coding: utf-8 -*-
"""A股 看板本地服务：静态页面 + 「更新数据」接口。

用法：python dashboard/serve.py   （或双击 打开看板.bat）
接口：
  GET  /api/status   更新进度（读 A股/output/update_status.json）
  POST /api/update   启动一次每日更新（后台跑 scripts/daily_update.py）
只监听 127.0.0.1。
"""
import io
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(ROOT)                       # A股/
MARK = "A股"
STATUS = os.path.join(BASE, "output", "update_status.json")
UPDATE_SCRIPT = os.path.join(BASE, "scripts", "daily_update.py")
LOGDIR = os.path.join(BASE, "logs")
PROC = {"p": None, "started": 0.0}


class Handler(SimpleHTTPRequestHandler):
    def _serve_gzip_if_possible(self):
        """大 js/csv 预压缩版优先（浏览器带 Accept-Encoding: gzip 时）。"""
        if "gzip" not in (self.headers.get("Accept-Encoding") or ""):
            return False
        rel = self.path.split("?")[0].lstrip("/")
        if not rel:
            return False
        fp = os.path.join(ROOT, rel.replace("/", os.sep))
        gz = fp + ".gz"
        if not (os.path.exists(gz) and os.path.exists(fp)):
            return False
        try:
            size = os.path.getsize(gz)
            self.send_response(200)
            ctype = "application/javascript; charset=utf-8" if fp.endswith(".js") else "text/plain; charset=utf-8"
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with open(gz, "rb") as f:
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            return True
        except Exception:  # noqa: BLE001
            return False


    def __init__(self, *a, **kw):
        super().__init__(*a, directory=ROOT, **kw)

    # ---------------- 基础 ----------------
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # ---------------- API ----------------
    def _running(self):
        p = PROC["p"]
        return p is not None and p.poll() is None

    def _status(self):
        st = {"state": "idle", "message": "", "step": 0, "total": 0,
              "step_name": "", "progress": "", "last_data_date": "", "pid_alive": self._running()}
        if os.path.exists(STATUS):
            try:
                with open(STATUS, encoding="utf-8") as f:
                    st.update(json.load(f))
            except Exception:  # noqa: BLE001
                pass
        if self._running():
            st["state"] = "running"
        elif st.get("state") == "running":
            # 进程已经结束但状态没落盘（被杀/崩溃）
            st["state"] = "fail" if st.get("state") == "running" else st.get("state")
            if not st.get("finished"):
                st["state"] = "fail"
                st["message"] = "更新进程已退出，但没有写入成功状态（可能被中断）"
        st["pid_alive"] = self._running()
        return st

    def _start_update(self):
        if self._running():
            return {"ok": False, "busy": True, "message": "已有更新在跑"}
        os.makedirs(LOGDIR, exist_ok=True)
        log = open(os.path.join(LOGDIR, "daily_update_server.log"), "a", encoding="utf-8")
        log.write(f"\n===== 按钮触发 {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        log.flush()
        creation = 0
        if os.name == "nt":
            creation = 0x08000000 | 0x00000200       # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
        p = subprocess.Popen([sys.executable, UPDATE_SCRIPT], cwd=BASE,
                             stdout=log, stderr=subprocess.STDOUT, creationflags=creation)
        PROC["p"], PROC["started"] = p, time.time()
        return {"ok": True, "pid": p.pid}

    def do_GET(self):
        if self._serve_gzip_if_possible():
            return
        path = self.path.split("?")[0]
        if path.startswith("/api/status"):
            return self._json(self._status())
        if path == "/api/ping":
            return self._json({"ok": True, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        return super().do_GET()

    def do_POST(self):
        path = self.path.split("?")[0]
        if path.startswith("/api/update"):
            return self._json(self._start_update())
        self.send_error(404, "not found")


def is_running(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/index.html", timeout=1.5) as r:
            return MARK in r.read(8192).decode("utf-8", "ignore")
    except Exception:  # noqa: BLE001
        return False


def pick_port(start=8765, tries=20):
    for p in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return start


PORT_FILE = os.path.join(ROOT, "port.txt")


def _write_port(port):
    try:
        with io.open(PORT_FILE, "w", encoding="utf-8") as f:
            f.write(str(port))
    except Exception:  # noqa: BLE001
        pass


def main():
    no_open = ("--no-open" in sys.argv) or (os.environ.get("A股_NO_OPEN") == "1")
    if is_running(8765):
        url = "http://127.0.0.1:8765/index.html"
        print(f"看板已在运行: {url}")
        if not no_open:
            webbrowser.open(url)
        return 0

    port = pick_port()
    url = f"http://127.0.0.1:{port}/index.html"
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    _write_port(port)
    print(f"看板已启动: {url}")
    print("「更新数据」按钮会后台跑 scripts/daily_update.py（约 10~15 分钟）")
    print("关掉这个窗口（或 Ctrl+C）即停止服务")
    if not no_open:
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出")
    finally:
        try:
            os.remove(PORT_FILE)
        except Exception:  # noqa: BLE001
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
