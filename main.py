"""
FlutterAI Backend — FastAPI Proxy Server
=========================================
API keys environment variables mein hain — client kuch nahi bheji.

Railway Environment Variables set karo:
  GROQ_API_KEY       = gsk_...
  GEMINI_API_KEY     = AIza...
  OPENROUTER_API_KEY = sk-or-v1-...
"""

import json
import os
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional

app = FastAPI(title="FlutterAI Backend", version="2.0.0")

# ─── Static Files (HTML Web UI) ───────────────────────────────────────────────
_static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.isdir(_static_dir):
    app.mount("/static", StaticFiles(directory=_static_dir), name="static")

# ─── CORS ─────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Keys from Environment ────────────────────────────────────────────────────
def _get_key(provider: str) -> str:
    key_map = {
        "groq":        os.environ.get("GROQ_API_KEY", ""),
        "gemini":      os.environ.get("GEMINI_API_KEY", ""),
        "openRouter":  os.environ.get("OPENROUTER_API_KEY", ""),
    }
    key = key_map.get(provider, "")
    if not key:
        raise HTTPException(
            status_code=500,
            detail=f"Backend mein {provider.upper()}_API_KEY set nahi hai. Railway env vars check karo."
        )
    return key

# ─── Request Models ────────────────────────────────────────────────────────────
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    provider: str
    model: str
    system_prompt: str
    messages: List[Message]

# ─── Root → Serve Web UI ──────────────────────────────────────────────────────
@app.get("/")
async def root():
    html_file = os.path.join(_static_dir, "index.html")
    if os.path.isfile(html_file):
        return FileResponse(html_file, media_type="text/html")
    # Fallback JSON if no HTML
    providers_configured = []
    if os.environ.get("GROQ_API_KEY"):        providers_configured.append("groq")
    if os.environ.get("GEMINI_API_KEY"):       providers_configured.append("gemini")
    if os.environ.get("OPENROUTER_API_KEY"):   providers_configured.append("openRouter")
    return {
        "status": "FlutterAI backend is running 🚀",
        "providers_ready": providers_configured,
    }

@app.get("/health")
async def health():
    providers_configured = []
    if os.environ.get("GROQ_API_KEY"):        providers_configured.append("groq")
    if os.environ.get("GEMINI_API_KEY"):       providers_configured.append("gemini")
    if os.environ.get("OPENROUTER_API_KEY"):   providers_configured.append("openRouter")
    return {"status": "ok", "providers_ready": providers_configured}

# ─── MAIN STREAM ENDPOINT ─────────────────────────────────────────────────────
@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    api_key = _get_key(req.provider)

    if req.provider == "groq":
        return StreamingResponse(
            _stream_openai_compat(
                url="https://api.groq.com/openai/v1/chat/completions",
                api_key=api_key,
                model=req.model,
                messages=req.messages,
                system_prompt=req.system_prompt,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    elif req.provider == "gemini":
        return StreamingResponse(
            _stream_gemini(
                api_key=api_key,
                model=req.model,
                messages=req.messages,
                system_prompt=req.system_prompt,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    elif req.provider == "openRouter":
        return StreamingResponse(
            _stream_openai_compat(
                url="https://openrouter.ai/api/v1/chat/completions",
                api_key=api_key,
                model=req.model,
                messages=req.messages,
                system_prompt=req.system_prompt,
                extra_headers={
                    "HTTP-Referer": "https://flutterai.app",
                    "X-Title": "FlutterAI",
                },
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    else:
        raise HTTPException(status_code=400, detail=f"Unknown provider: {req.provider}")

# ─── OpenAI-compatible streaming ───────────────────────────────────────────────
async def _stream_openai_compat(url, api_key, model, messages, system_prompt, extra_headers={}):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        **extra_headers,
    }
    body = {
        "model": model,
        "stream": True,
        "max_tokens": 8192,
        "messages": [
            {"role": "system", "content": system_prompt},
            *[{"role": m.role, "content": m.content} for m in messages],
        ],
    }
    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream("POST", url, headers=headers, json=body) as response:
            if response.status_code != 200:
                body_text = await response.aread()
                error_msg = _extract_error(body_text.decode())
                yield f"data: {json.dumps({'error': error_msg})}\n\n"
                return
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                j = line[6:].strip()
                if j == "[DONE]":
                    yield "data: [DONE]\n\n"
                    break
                try:
                    ev = json.loads(j)
                    text = (ev.get("choices", [{}])[0]
                               .get("delta", {})
                               .get("content", ""))
                    if text:
                        yield f"data: {json.dumps({'text': text})}\n\n"
                except Exception:
                    continue

# ─── Gemini streaming ──────────────────────────────────────────────────────────
async def _stream_gemini(api_key, model, messages, system_prompt):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse&key={api_key}"
    contents = [
        {
            "role": "model" if m.role == "assistant" else "user",
            "parts": [{"text": m.content}],
        }
        for m in messages
    ]
    body = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {"maxOutputTokens": 8192},
    }
    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream("POST", url, json=body) as response:
            if response.status_code != 200:
                body_text = await response.aread()
                yield f"data: {json.dumps({'error': _extract_error(body_text.decode())})}\n\n"
                return
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                j = line[6:].strip()
                if not j:
                    continue
                try:
                    ev = json.loads(j)
                    parts = (ev.get("candidates", [{}])[0]
                               .get("content", {})
                               .get("parts", [{}]))
                    text = parts[0].get("text", "") if parts else ""
                    if text:
                        yield f"data: {json.dumps({'text': text})}\n\n"
                except Exception:
                    continue
    yield "data: [DONE]\n\n"

# ─── Helper ────────────────────────────────────────────────────────────────────
def _extract_error(body: str) -> str:
    try:
        data = json.loads(body)
        return (data.get("error", {}).get("message")
                or data.get("error")
                or data.get("message")
                or "API Error")
    except Exception:
        return body[:400] if len(body) > 400 else body

# ─── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
