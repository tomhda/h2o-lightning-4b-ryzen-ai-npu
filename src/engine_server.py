"""HTTP engine for the official shim, one request at a time under the engine lock.
The NPU engine uses Ryzen AI 1.9.0 for language prompt reads, box token reads and vision. The torch engine is the
one-way CPU BF16 reference. Both answer the vLLM routes used by the official shim and GET /health.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ["KMP_BLOCKTIME"] = "0"  # before torch: let the worker use the CPU between engine operations

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch_engine as RE  # noqa: E402


def make_handler(engine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):      # one line per request on stderr would drown the log
            pass

        def reply(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def answer(self, method, body=None):
            path = self.path.split("?", 1)[0]
            if method == "GET" and path == "/health":
                return self.reply(200, {"status": "ok"})
            with engine.lock:
                try:
                    out = engine.handle(method, path, body)
                    status = 200
                except RE.Refuse as r:
                    status, out = r.status, r.body
                except Exception as e:  # noqa: BLE001  (the shim reads a 500 as an engine failure)
                    import traceback
                    traceback.print_exc()
                    status, out = 500, {"error": {"message": f"{type(e).__name__}: {e}", "code": 500}}
            self.reply(status, out)

        def do_GET(self):
            self.answer("GET")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError as e:
                return self.reply(400, {"error": {"message": f"the body is not JSON: {e}", "code": 400}})
            self.answer("POST", body)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["npu", "torch"], default="npu")
    ap.add_argument("--model", required=True, help="the h2oai/h2o-lightning-4b folder")
    ap.add_argument("--lm-model", help="npu: the NPU language model folder (language-npu)")
    ap.add_argument("--vision-model", help="npu: the NPU vision encoder (vision-npu/replaced.onnx)")
    ap.add_argument("--ryzen-python", default=None, help="npu: the Ryzen AI 1.9.0 venv's python.exe")
    ap.add_argument("--deployment", default=None, help="npu: Ryzen AI's deployment folder (default: the worker's, "
                                                       "C:/Program Files/RyzenAI/1.9.0/deployment)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--threads", type=int, default=8, help="torch threads (embeddings, the output head)")
    ap.add_argument("--lm-threads", type=int, default=8, help="npu: the worker's onnxruntime threads")
    ap.add_argument("--no-box-prefix-cache", action="store_true",
                    help="npu: read each box generation prompt in full")
    ap.add_argument("--log", default=None, help="append every engine read to this JSONL file")
    ap.add_argument("--worker-log", default=None, help="npu: the worker's stderr goes to this file")
    a = ap.parse_args()
    t = time.perf_counter()
    if a.engine == "torch":
        engine = RE.TorchEngine(model_dir=a.model, threads=a.threads, log_path=a.log)
    else:
        import npu_engine as NE
        for k in ("lm_model", "vision_model", "ryzen_python"):
            if not getattr(a, k):
                ap.error(f"--{k.replace('_', '-')} is required with --engine npu")
        lm = NE.LMClient(a.lm_model, python=a.ryzen_python, threads=a.lm_threads, log=a.worker_log,
                         vision=a.vision_model, deployment=a.deployment)
        print(f"engine: language model worker up in {lm.start_seconds:.1f}s ({lm.info['providers']}; vision "
              f"{lm.info['vision']['providers']}; one-token reads {lm.info['providers']})", flush=True)
        engine = NE.OnnxEngine(lm, threads=a.threads, log_path=a.log, model_dir=a.model,
                               box_prefix_cache=not a.no_box_prefix_cache)
    print(f"engine: {a.engine} ready in {time.perf_counter() - t:.1f}s, one-way",
          flush=True)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(engine))
    srv.daemon_threads = True
    print(f"engine: listening on http://{a.host}:{a.port}", flush=True)
    try:
        srv.serve_forever()
    finally:
        if a.engine == "npu":
            engine.lm.close()


if __name__ == "__main__":
    main()
