"""Send one request file to the server started by serve.ps1 and print the answers (standard library only).

  python examples/request.py examples/text.json
  python examples/request.py examples/screen.json --image screen=C:/path/to/screenshot.png
  python examples/request.py examples/box.json --image screen=C:/path/to/screenshot.png

--image name=path puts the file into the request's state under that name as a data URI (PNG, JPEG or WebP).
--port selects the shim's port (default 8741). Prints the HTTP status, the seconds and the response JSON.
"""
from __future__ import annotations

import argparse
import base64
import json
import pathlib
import time
import urllib.error
import urllib.request

MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("request")
    ap.add_argument("--image", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--port", type=int, default=8741)
    a = ap.parse_args()
    body = json.loads(pathlib.Path(a.request).read_text(encoding="utf-8"))
    for item in a.image:
        name, _, path = item.partition("=")
        p = pathlib.Path(path)
        mime = MIME.get(p.suffix.lower())
        if not name or mime is None:
            ap.error(f"--image {item}: expected NAME=PATH to a .png, .jpg or .webp file")
        body.setdefault("state", {})[name] = f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/systemone", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            status, out = r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        status, out = e.code, e.read().decode("utf-8", "replace")
    print(f"HTTP {status} in {time.perf_counter() - t:.1f} s")
    print(json.dumps(out, ensure_ascii=False, indent=1) if isinstance(out, dict) else out)


if __name__ == "__main__":
    main()
