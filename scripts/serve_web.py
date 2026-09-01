#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
```
                前端静态页服务器（与 DPO API 分离，仅托管 web/）

```

================================================================================

一、 核心逻辑

* 只提供 web/ 下的 HTML/CSS/JS，不加载模型。
* 默认端口 5500，页面通过 CORS 访问 http://127.0.0.1:7860 的 SSE 接口。


# ================================================================================
二、 验收对应

* 前后端端口分离，前端可改 API 地址。


# ================================================================================
三、 输出

* http://127.0.0.1:5500/

用法：
    python scripts/serve_web.py
"""

from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def log_message(self, fmt: str, *args) -> None:
        print("[web]", fmt % args)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main() -> int:
    parser = argparse.ArgumentParser(description="前端静态页")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5500)
    args = parser.parse_args()
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"前端: http://{args.host}:{args.port}/")
    print("后端请另开: python scripts/serve_dpo_local.py")
    httpd.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
