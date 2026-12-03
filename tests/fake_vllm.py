"""A fake vLLM OpenAI server for router tests: streams exactly max_tokens tokens, reports
usage, exposes the three engine gauges the router scrapes, and can be told to fail."""
from __future__ import annotations

import asyncio
import json

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

STATE: dict[str, dict] = {}


def host_state(host: str) -> dict:
    return STATE.setdefault(host, {"mode": "ok", "requests": 0, "bodies": [], "kv_usage": 0.1, "waiting": 0})


app = FastAPI()


@app.get("/metrics")
async def metrics(req: Request):
    st = host_state(req.headers["host"])
    if st["mode"] == "down":
        return PlainTextResponse("down", status_code=500)
    return PlainTextResponse(
        f'vllm:num_requests_running{{engine="0",model_name="qwen3"}} {st["requests"] % 3}\n'
        f'vllm:num_requests_waiting{{engine="0",model_name="qwen3"}} {st["waiting"]}\n'
        f'vllm:kv_cache_usage_perc{{engine="0",model_name="qwen3"}} {st["kv_usage"]}\n')


@app.post("/v1/chat/completions")
async def chat(req: Request):
    st = host_state(req.headers["host"])
    body = await req.json()
    st["requests"] += 1
    st["bodies"].append(body)
    if st["mode"] == "http500":
        return JSONResponse({"error": "boom"}, status_code=500)
    n = int(body.get("max_tokens", 16))

    async def gen():
        yield b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n\n'
        for i in range(n):
            if st["mode"] == "cut" and i == n // 2:
                raise RuntimeError("engine died")
            yield f'data: {{"choices":[{{"delta":{{"content":"t{i} "}}}}]}}\n\n'.encode()
            await asyncio.sleep(0)
        yield ('data: ' + json.dumps({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": n}}) + "\n\n").encode()
        yield b"data: [DONE]\n\n"
    if not body.get("stream"):
        return JSONResponse({"choices": [{"message": {"content": "x" * n}}], "usage": {"prompt_tokens": 10, "completion_tokens": n}})
    return StreamingResponse(gen(), media_type="text/event-stream")
