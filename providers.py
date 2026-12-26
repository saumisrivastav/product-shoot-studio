"""One small client for the three model services, over plain HTTPS.

MODEL_PROVIDER  gemini (default), openai or anthropic
TEXT_MODEL      overrides the text model for that provider
IMAGE_PROVIDER  gemini or openai, defaults to MODEL_PROVIDER when that one can draw
IMAGE_MODEL     overrides the image model

Keys come from GEMINI_API_KEY, OPENAI_API_KEY and ANTHROPIC_API_KEY.
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path

import requests

TEXT_MODELS = {
    "gemini": "gemini-3.8-flash",
    "openai": "gpt-6.2-sol",
    "anthropic": "claude-sonnet-5-6",
}
IMAGE_MODELS = {"gemini": "gemini-3.1-flash-image", "openai": "gpt-image-2.6-flare"}
KEYS = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
OPENAI_SIZES = {"1:1": "1024x1024", "4:5": "1024x1280", "3:4": "768x1024", "9:16": "864x1536", "16:9": "1536x864"}


class ProviderError(RuntimeError):
    """Raised with a message that is safe to print (never contains a key)."""


def _pick(kind: str) -> tuple[str, str]:
    text = os.environ.get("MODEL_PROVIDER", "").strip().lower() or "gemini"
    if kind == "text":
        name, model = text, os.environ.get("TEXT_MODEL", "").strip()
        defaults = TEXT_MODELS
    else:
        name = os.environ.get("IMAGE_PROVIDER", "").strip().lower() or (text if text in IMAGE_MODELS else "gemini")
        model = os.environ.get("IMAGE_MODEL", "").strip()
        defaults = IMAGE_MODELS
    if name not in defaults:
        raise ProviderError(f"Unknown {kind} provider '{name}'. Use one of: {', '.join(defaults)}.")
    return name, model or defaults[name]


def _key(name: str) -> str:
    key = os.environ.get(KEYS[name], "").strip()
    if not key:
        raise ProviderError(f"{KEYS[name]} is not set.")
    return key


def _post(url: str, headers: dict, timeout: int = 180, **kwargs) -> dict:
    """Retries only when the request was turned away (429, 503, 529), so nothing is billed twice."""
    for attempt in range(4):
        try:
            res = requests.post(url, headers=headers, timeout=timeout, **kwargs)
        except requests.RequestException as err:
            raise ProviderError(f"Could not reach the model service: {type(err).__name__}") from None
        if res.status_code in (429, 503, 529) and attempt < 3:
            wait = res.headers.get("retry-after", "")
            time.sleep(min(60, float(wait)) if wait.replace(".", "", 1).isdigit() else 2 ** (attempt + 1))
            continue
        if not res.ok:
            try:
                detail = res.json()["error"]["message"]
            except Exception:
                detail = res.text[:300]
            raise ProviderError(f"HTTP {res.status_code}: {str(detail)[:300]}")
        return res.json()
    raise ProviderError("The model service kept refusing the request.")


def _mime(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise ProviderError("Images must be JPEG, PNG or WebP.")


def _load(image) -> bytes:
    return image if isinstance(image, bytes) else Path(image).read_bytes()


def complete(system: str, user: str, images=(), want_json: bool = False, max_tokens: int = 8000) -> str:
    """One text answer. `images` takes paths or bytes."""
    name, model = _pick("text")
    key = _key(name)
    pics = [(_mime(b), base64.b64encode(b).decode()) for b in map(_load, images)]

    if name == "gemini":
        config = {"maxOutputTokens": max_tokens}
        if want_json:
            config["responseMimeType"] = "application/json"
        parts = [{"inlineData": {"mimeType": m, "data": d}} for m, d in pics] + [{"text": user}]
        body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": parts}],
                "generationConfig": config}
        out = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    {"x-goog-api-key": key}, json=body)
        cand = (out.get("candidates") or [{}])[0]
        text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought"))
        reason = cand.get("finishReason", "no candidate")
    elif name == "openai":
        content = [{"type": "input_image", "image_url": f"data:{m};base64,{d}"} for m, d in pics]
        body = {"model": model, "max_output_tokens": max_tokens, "instructions": system, "store": False,
                "input": [{"role": "user", "content": content + [{"type": "input_text", "text": user}]}]}
        if want_json:
            body["text"] = {"format": {"type": "json_object"}}
        out = _post("https://api.openai.com/v1/responses", {"Authorization": f"Bearer {key}"}, json=body)
        text = "".join(c.get("text", "") for item in out.get("output", []) if item.get("type") == "message"
                       for c in item.get("content", []) if c.get("type") == "output_text")
        reason = (out.get("incomplete_details") or {}).get("reason") or out.get("status", "no output")
    else:
        content = [{"type": "image", "source": {"type": "base64", "media_type": m, "data": d}} for m, d in pics]
        body = {"model": model, "max_tokens": max_tokens, "system": system,
                "messages": [{"role": "user", "content": content + [{"type": "text", "text": user}]}]}
        out = _post("https://api.anthropic.com/v1/messages",
                    {"x-api-key": key, "anthropic-version": "2023-06-01"}, json=body)
        text = "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")
        reason = out.get("stop_reason", "no content")

    if not text.strip():
        raise ProviderError(f"The model returned no text ({reason}).")
    return text.strip()


def complete_json(system: str, user: str, images=(), **kwargs) -> dict:
    """Like complete(), parsed. Asks once more if the answer was not valid JSON."""
    ask = user + "\n\nAnswer with one JSON object and nothing else."
    for attempt in range(2):
        text = complete(system, ask, images, want_json=True, **kwargs)
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    raise ProviderError("The model did not return valid JSON twice in a row.")


def edit_image(prompt: str, images, aspect: str = "4:5") -> bytes:
    """One picture from a prompt and reference pictures, in the order given."""
    name, model = _pick("image")
    key = _key(name)
    pics = [_load(i) for i in images]
    if name == "gemini":
        parts = [{"text": prompt}] + [{"inlineData": {"mimeType": _mime(b), "data": base64.b64encode(b).decode()}} for b in pics]
        body = {"contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"responseModalities": ["TEXT", "IMAGE"],
                                     "imageConfig": {"aspectRatio": aspect, "imageSize": os.environ.get("IMAGE_SIZE", "2K")}}}
        out = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    {"x-goog-api-key": key}, timeout=300, json=body)
        cand = (out.get("candidates") or [{}])[0]
        for part in cand.get("content", {}).get("parts", []):
            if part.get("inlineData", {}).get("data") and not part.get("thought"):
                return base64.b64decode(part["inlineData"]["data"])
        raise ProviderError(f"No picture came back ({cand.get('finishReason', 'no candidate')}).")
    if aspect not in OPENAI_SIZES:
        raise ProviderError(f"Aspect {aspect} is not set up for OpenAI. Use one of: {', '.join(OPENAI_SIZES)}.")
    form = {"model": model, "prompt": prompt, "size": os.environ.get("IMAGE_SIZE_OPENAI", OPENAI_SIZES[aspect])}
    headers = {"Authorization": f"Bearer {key}"}
    if pics:
        files = [("image[]", (f"{i}.{_mime(b).split('/')[1]}", b, _mime(b))) for i, b in enumerate(pics, 1)]
        out = _post("https://api.openai.com/v1/images/edits", headers, timeout=300, data=form, files=files)
    else:
        out = _post("https://api.openai.com/v1/images/generations", headers, timeout=300, json=form)
    return base64.b64decode(out["data"][0]["b64_json"])
