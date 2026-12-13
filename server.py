"""
Lightweight Zero-Dependency Local HTTP Server for WebGPU / WebGL2 Simulation
Serves ES Modules with strict MIME types on http://localhost:8765 (WebGPU Secure Context).
"""

import http.server
import socketserver
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class ModuleHTTPHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8",
        ".wgsl": "text/plain; charset=utf-8",
    }

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    no_open = "--no-open" in sys.argv
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), ModuleHTTPHandler) as httpd:
        url = f"http://localhost:{port}/"
        print(f"============================================================", flush=True)
        print(f"  WebGPU / WebGL2 实时机械臂流固耦合仿真服务已启动！", flush=True)
        print(f"  浏览器访问: {url}", flush=True)
        print(f"  按 Ctrl+C 停止服务", flush=True)
        print(f"============================================================", flush=True)
        if not no_open:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n服务已停止。")


if __name__ == "__main__":
    main()
