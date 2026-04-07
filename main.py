"""
FlutterAI Backend — FastAPI Proxy Server
=========================================
Solves:
  1. CORS: Browser se direct API calls block hoti hain → ye server middle mein baithta hai
  2. Security: API keys client bundle mein nahi hote (user apna key runtime pe bhejta hai)
  3. SSE Streaming: Real token-by-token streaming web pe bhi kaam karta hai

Deploy: Railway (recommended) → free $5/mo credits, always-on, no cold start
"""

import asyncio
import json
import os
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional

app = FastAPI(title="FlutterAI Backend", version="1.0.0")

# ─── CORS ─────────────────────────────────────────────────────────────────────
# Allow Flutter Web (GitHub Pages / Firebase / Netlify) to call this server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # Production mein apna domain set karo
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Request Models ────────────────────────────────────────────────────────────

class Message(BaseModel):
    role: str      # "user" | "assistant"
    content: str

class ChatRequest(BaseModel):
    provider: str           # "groq" | "gemini" | "openRouter" | "ollama"
    model: str
    api_key: str            # User ka key, runtime pe aata hai
    system_prompt: str
    messages: List[Message]
    ollama_host: Optional[str] = "http://localhost:11434"

# ─── Health Check ──────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {"status": "FlutterAI backend is running 🚀"}

@app.get("/health")
async def health():
    return {"status": "ok"}

# ─── MAIN STREAM ENDPOINT ─────────────────────────────────────────────────────

@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    """
    SSE stream endpoint. Flutter app yahan POST karta hai,
    aur hum AI provider se real streaming karke forward karte hain.
    Format: data: {"text": "..."}\n\n
    """
    try:
        if req.provider == "groq":
            return StreamingResponse(
                _stream_openai_compat(
                    url="https://api.groq.com/openai/v1/chat/completions",
                    api_key=req.api_key,
                    model=req.model,
                    messages=req.messages,
                    system_prompt=req.system_prompt,
                ),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",   # Railway/Nginx buffering disable
                },
            )
        elif req.provider == "gemini":
            return StreamingResponse(
                _stream_gemini(
                    api_key=req.api_key,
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
                    api_key=req.api_key,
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
        elif req.provider == "ollama":
            return StreamingResponse(
                _stream_ollama(
                    host=req.ollama_host or "http://localhost:11434",
                    model=req.model,
                    messages=req.messages,
                    system_prompt=req.system_prompt,
                ),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        else:
            raise HTTPException(status_code=400, detail=f"Unknown provider: {req.provider}")

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ─── OpenAI-compatible SSE streaming (Groq + OpenRouter) ──────────────────────

async def _stream_openai_compat(
    url: str,
    api_key: str,
    model: str,
    messages: List[Message],
    system_prompt: str,
    extra_headers: dict = {},
):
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

# ─── Gemini SSE streaming ──────────────────────────────────────────────────────

async def _stream_gemini(
    api_key: str,
    model: str,
    messages: List[Message],
    system_prompt: str,
):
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
                error_msg = _extract_error(body_text.decode())
                yield f"data: {json.dumps({'error': error_msg})}\n\n"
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

# ─── Ollama streaming ──────────────────────────────────────────────────────────

async def _stream_ollama(
    host: str,
    model: str,
    messages: List[Message],
    system_prompt: str,
):
    url = f"{host}/api/chat"
    body = {
        "model": model,
        "stream": True,
        "messages": [
            {"role": "system", "content": system_prompt},
            *[{"role": m.role, "content": m.content} for m in messages],
        ],
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream("POST", url, json=body) as response:
            if response.status_code != 200:
                body_text = await response.aread()
                yield f"data: {json.dumps({'error': body_text.decode()})}\n\n"
                return

            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                    text = ev.get("message", {}).get("content", "")
                    if text:
                        yield f"data: {json.dumps({'text': text})}\n\n"
                    if ev.get("done"):
                        break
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
    port = int(os.environ.get("PORT", 8000))  # ✅ Railway ka PORT use karo
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)  # ✅ reload=False production mein
