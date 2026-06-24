"""Entry point — start the FastAPI app and print the LAN URL (Recomposer run.py style)."""
from __future__ import annotations

import socket

import uvicorn

from backend.main import app


def _lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


if __name__ == "__main__":
    port = 8077
    print(f"Audio-Visual Annotator -> http://{_lan_ip()}:{port}  (local: http://127.0.0.1:{port})")
    uvicorn.run(app, host="0.0.0.0", port=port)
