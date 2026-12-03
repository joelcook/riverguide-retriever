"""Serve a trained retriever behind Ollama's API, so riverguide's evals can use it unchanged.

    .venv/bin/python serve.py --model models/strict --port 11435
    # then, in ../riverguide:
    .venv/bin/python -m evals.search_ab --search embedding --ollama http://127.0.0.1:11435 --embed-model riverguide-retriever

POST /api/embed is answered by the model (any "model" name); every other request is passed
through to Ollama on 11434, so the answering model is still production's Qwen.
"""
from __future__ import annotations

import argparse
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler
from transport import LocalHTTPServer, local_request, read_token, authorized

import torch
from sentence_transformers import SentenceTransformer

UPSTREAM = "http://127.0.0.1:11434"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=11435)
    args = parser.parse_args()
    token = read_token("RIVERGUIDE_EVAL_PROXY_TOKEN")
    model = SentenceTransformer(args.model, device="cuda", model_kwargs={"dtype": torch.bfloat16})
    model.max_seq_length = 512
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _body(self) -> bytes:
            return self.rfile.read(int(self.headers.get("content-length") or 0))

        def _send(self, status: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("content-type", ctype)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _proxy(self, method: str) -> None:
            body = self._body() if method == "POST" else None
            request = urllib.request.Request(UPSTREAM + self.path, body, method=method,
                                             headers={"content-type": self.headers.get("content-type", "application/json")})
            try:
                with urllib.request.urlopen(request, timeout=900) as response:
                    self._send(response.status, response.read(), response.headers.get("content-type", "application/json"))
            except urllib.error.HTTPError as exc:
                self._send(exc.code, exc.read())

        def do_GET(self) -> None:  # noqa: N802
            if not local_request(self.headers) or not authorized(self.headers, token) or self.path not in {"/api/tags", "/api/version"}:
                return self._send(403, b"{}")
            self._proxy("GET")

        def do_POST(self) -> None:  # noqa: N802
            if not local_request(self.headers) or not authorized(self.headers, token) or self.path not in {"/api/embed", "/api/chat", "/api/generate", "/api/show"}:
                return self._send(403, b"{}")
            length = self.headers.get("content-length", "")
            if not length.isascii() or not length.isdecimal() or len(length) > 7 or not 0 < int(length) <= 256_000:
                return self._send(413, b"{}")
            if self.path != "/api/embed":
                return self._proxy("POST")
            try:
                request = json.loads(self._body())
                value = request.get("input") if isinstance(request, dict) else None
                texts = value if isinstance(value, list) else [value]
                if not 0 < len(texts) <= 64 or any(not isinstance(t, str) or len(t) > 8000 for t in texts):
                    raise ValueError
            except (ValueError, RecursionError):
                return self._send(400, b"{}")
            with lock:
                vectors = model.encode(texts, batch_size=16, normalize_embeddings=True).tolist()
                torch.cuda.empty_cache()  # hand spare memory back: Ollama's Qwen must fit beside this
            self._send(200, json.dumps({"model": request.get("model"), "embeddings": vectors}).encode())

        def log_message(self, *a) -> None:
            pass

    print(f"serving {args.model} on 127.0.0.1:{args.port}", flush=True)
    LocalHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
