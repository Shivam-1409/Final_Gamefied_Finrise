from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from game_loop_planner import GameLoopPlanner

ROOT = Path(__file__).resolve().parent.parent
INDEX_PATH = ROOT / "Signal_vs_Noise" / "index.html"
CONCEPTS_PATH = ROOT / "o03_concepts.json"

planner = GameLoopPlanner()


def load_concepts() -> dict:
    if not CONCEPTS_PATH.exists():
        return {"concepts": []}
    with CONCEPTS_PATH.open("r", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    concepts = [
        {"concept_id": c.get("concept_id", ""), "name": c.get("name", "")}
        for c in data.get("concepts", [])
    ]
    return {"concepts": concepts}


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.exists():
            self.send_response(404)
            self.end_headers()
            return
        content = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            return self._send_file(INDEX_PATH)
        if parsed.path == "/api/concepts":
            return self._send_json(load_concepts())
        if parsed.path == "/api/game_loop":
            params = parse_qs(parsed.query)
            concept_id = (params.get("concept_id") or [""])[0]
            force_refresh = (params.get("force_refresh") or ["0"])[0] == "1"
            if not concept_id:
                return self._send_json({"error": "concept_id is required"}, status=400)
            try:
                payload = planner.build_game_loop(concept_id, force_refresh=force_refresh)
                return self._send_json(payload)
            except Exception as exc:
                return self._send_json({"error": str(exc)}, status=500)

        self.send_response(404)
        self.end_headers()

    def log_message(self, fmt: str, *args: object) -> None:
        return


def main() -> None:
    host = "0.0.0.0"
    port = int(os.environ.get("PORT", "10000"))
    server = HTTPServer((host, port), Handler)
    print(f"Serving at http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
