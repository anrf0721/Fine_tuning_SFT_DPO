#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
```
                本地 DPO 客服后端：CORS API + SSE 流式输出（不含前端页面）

```

================================================================================

一、 核心逻辑与流程

1. 只提供 HTTP API，不托管聊天页。
2. 启动时加载 Qwen3-0.6B + finetuned/dpo_local_3060。
3. POST /v1/chat/stream 以 text/event-stream 逐 token 推送；遇到 <tool_call> 则 local_tools.execute() 真执行后再续写。
4. OPTIONS 预检 + Access-Control-Allow-Origin 支持跨域前端。


# ================================================================================
二、 验收对应

* 前端可放在另一端口 / 另一目录，跨域访问本服务。
* SSE 事件：token / tool / done / error。
* 工具调用真实执行，回包装 disclaimer。


# ================================================================================
三、 最终返回的输出

* GET  /health
* POST /v1/chat/stream  -> SSE

用法：
    python scripts/serve_dpo_local.py
    python scripts/serve_web.py
    浏览器打开 http://127.0.0.1:5500
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import local_tools  # noqa: E402
import tool_runtime  # noqa: E402

BASE_MODEL_PATH = "E:/尚硅谷/software/model_qwen3_06B"
ADAPTER_PATH = ROOT / "finetuned/dpo_local_3060"

MODEL = None
TOKENIZER = None
GEN_LOCK = threading.Lock()

CORS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
}


def load_model(model_path: str, adapter_path: Path) -> None:
    """加载基座 + DPO LoRA，只做一次。"""
    global MODEL, TOKENIZER
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"加载基座: {model_path}")
    TOKENIZER = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    MODEL = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter_path.is_dir() and (adapter_path / "adapter_config.json").is_file():
        print(f"挂载 DPO LoRA: {adapter_path}")
        MODEL = PeftModel.from_pretrained(MODEL, str(adapter_path), is_trainable=False)
    MODEL.eval()
    print("模型就绪")


def _visible(text: str) -> str:
    text = (text or "").replace("<|im_end|>", "").replace("<|endoftext|>", "")
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = tool_runtime.TOOL_CALL_RE.sub("", text)
    return text.strip()


def _generate_stream(messages: list[dict[str, Any]], max_new_tokens: int) -> Iterator[str]:
    """流式生成原始文本（含可能的 tool_call）。"""
    from threading import Thread
    from transformers import TextIteratorStreamer

    tools = tool_runtime.tools_payload()
    try:
        prompt = TOKENIZER.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        prompt = TOKENIZER.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=True
        )
    inputs = TOKENIZER(prompt, return_tensors="pt").to(MODEL.device)
    streamer = TextIteratorStreamer(TOKENIZER, skip_prompt=True, skip_special_tokens=False)
    kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=TOKENIZER.eos_token_id,
        streamer=streamer,
    )
    thread = Thread(target=MODEL.generate, kwargs=kwargs)
    thread.start()
    for piece in streamer:
        yield piece
    thread.join()


def chat_sse(user_text: str, history: list[dict[str, str]], max_new_tokens: int) -> Iterator[tuple[str, dict[str, Any]]]:
    """产出 SSE (event, data)；最多两轮真实工具调用。"""
    messages: list[dict[str, Any]] = [{"role": "system", "content": tool_runtime.SYS_PROMPT}]
    for turn in history[-6:]:
        role = turn.get("role")
        content = turn.get("content") or ""
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_text})

    traces: list[dict[str, Any]] = []
    reply = ""
    with GEN_LOCK:
        for _ in range(3):
            raw = ""
            shown = 0
            for piece in _generate_stream(messages, max_new_tokens):
                raw += piece
                vis = _visible(raw)
                if len(vis) > shown:
                    delta = vis[shown:]
                    shown = len(vis)
                    yield "token", {"text": delta}
            reply = raw
            calls = tool_runtime.parse_tool_calls(reply)
            if not calls:
                break
            spoken = _visible(reply)
            tool_calls = []
            observations = []
            for call in calls:
                name = call.get("name") or ""
                args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
                result = local_tools.execute(name, args)
                traces.append({"name": name, "arguments": args, "result": result})
                yield "tool", {"name": name, "arguments": args, "result": result}
                tool_calls.append({
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                })
                observations.append({
                    "role": "tool",
                    "name": name,
                    "content": json.dumps(result, ensure_ascii=False),
                })
            messages.append({"role": "assistant", "content": spoken, "tool_calls": tool_calls})
            messages.extend(observations)
        else:
            if not reply:
                reply = "鹏友您好，我是小P。工具调用未完成，请稍后再试。小P温馨提示：请通过官方 App 继续跟进。"
                yield "token", {"text": reply}

    visible = _visible(reply) or reply
    new_history = (history + [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": visible},
    ])[-12:]
    yield "done", {"reply": visible, "traces": traces, "history": new_history}


def _sse_pack(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    """纯 API：health + CORS 预检 + SSE 聊天。"""

    def log_message(self, fmt: str, *args) -> None:
        print("[api]", fmt % args)

    def _cors(self) -> None:
        for k, v in CORS.items():
            self.send_header(k, v)

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/health":
            self._send(200, b'{"ok":true,"role":"api"}', "application/json; charset=utf-8")
            return
        self._send(404, b'{"error":"api only, use frontend on :5500"}', "application/json; charset=utf-8")

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path not in ("/v1/chat/stream", "/chat/stream"):
            self._send(404, b'{"error":"not found"}', "application/json; charset=utf-8")
            return
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
            user_text = str(payload.get("message") or "").strip()
            history = payload.get("history") or []
            if not user_text:
                raise ValueError("message 为空")
        except Exception as exc:
            self._send(400, json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
            return

        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        try:
            for event, data in chat_sse(user_text, history, self.server.max_new_tokens):
                self.wfile.write(_sse_pack(event, data))
                self.wfile.flush()
        except Exception as exc:
            traceback.print_exc()
            try:
                self.wfile.write(_sse_pack("error", {"error": str(exc)}))
                self.wfile.flush()
            except Exception:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description="本地 DPO 客服 API（SSE）")
    parser.add_argument("--model", default=BASE_MODEL_PATH)
    parser.add_argument("--adapter", default=str(ADAPTER_PATH))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    args = parser.parse_args()

    load_model(args.model, Path(args.adapter))
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.max_new_tokens = args.max_new_tokens
    print(f"API: http://{args.host}:{args.port}/v1/chat/stream")
    print("前端请另开: python scripts/serve_web.py")
    httpd.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
