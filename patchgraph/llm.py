"""Talk to the AI models. All of them use the OpenAI web format.

The answer model is Google Gemini when GEMINI_API_KEY is set (in the environment or in the file .env).
If there is no key, it is the local model that tools/run_all.ps1 starts.
"""
import json
import os
import time
import urllib.error
import urllib.request

from . import cache

if os.path.exists(".env"):
    for line in open(".env", encoding="utf-8-sig"):
        name, _, value = line.strip().partition("=")
        if value and not name.startswith("#"):
            os.environ.setdefault(name.strip(), value.strip().strip("\"'"))

KEY = os.environ.get("GEMINI_API_KEY", "")
CHAT = os.environ.get("CHAT_URL") or ("https://generativelanguage.googleapis.com/v1beta/openai" if KEY else "http://127.0.0.1:8001/v1")
MODEL = os.environ.get("CHAT_MODEL") or ("gemini-3.5-flash-lite" if KEY else "local")
EMBED = os.environ.get("EMBED_URL", "http://127.0.0.1:8002")
RERANK = os.environ.get("RERANK_URL", "http://127.0.0.1:8003")
TEXT = {"type": "string"}


def post(url, body, headers={}, tries=6):
    """Send a request. Wait and try again when the server is busy or the free limit per minute is reached."""
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")
            if error.code not in (429, 500, 503) or attempt == tries - 1 or "PerDay" in detail:
                raise SystemExit(f"The model server refused the request (HTTP {error.code}). Finished work is saved. "
                                 f"If the daily limit is reached, run the same command again tomorrow.\n{detail[:3000]}")
        except OSError:  # the network dropped
            if attempt == tries - 1:
                raise
        time.sleep(5 * 2 ** attempt)


def chat(prompt, properties, max_tokens=4000, repeat=""):
    """Return (reply with these properties, tokens used). The server forces the format.

    The reply is {} when it was cut off. A different `repeat` text asks again instead of using the saved reply.
    """
    k = cache.key(MODEL, repeat, json.dumps(properties), prompt)
    saved = cache.get(k)
    if not saved:
        r = post(f"{CHAT}/chat/completions", {
            "model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {"name": "reply", "strict": True, "schema": {
                "type": "object", "properties": properties, "required": list(properties), "additionalProperties": False,
            }}},
        }, {"Authorization": f"Bearer {KEY}"} if KEY else {})
        saved = json.dumps([r["choices"][0]["message"].get("content") or "", r["usage"]["total_tokens"]])
        cache.put([(k, saved)])
    text, tokens = json.loads(saved)
    try:
        return json.loads(text), tokens
    except json.JSONDecodeError:
        return {}, tokens


def embed(texts):
    rows = post(f"{EMBED}/v1/embeddings", {"input": texts})["data"]
    return [r["embedding"] for r in sorted(rows, key=lambda r: r["index"])]


def rerank(query, texts):
    """Return one relevance score for each text, in the same order."""
    k = cache.key("rerank", query, *texts)
    saved = cache.get(k)
    if not saved:
        rows = post(f"{RERANK}/v1/rerank", {"query": query, "documents": texts})["results"]
        saved = json.dumps([r["relevance_score"] for r in sorted(rows, key=lambda r: r["index"])])
        cache.put([(k, saved)])
    return json.loads(saved)
