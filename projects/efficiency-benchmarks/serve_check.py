"""Exercise a dedicated loopback Pumas Torch sidecar on three short CPU inputs."""
import argparse
import hashlib
import http.client
import json
import os
import platform
import secrets
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "3"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

REVISION = "7f3720049237920478267afbae144fa582a7d096"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SHA = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CASES = {"code": "P-170", "question": "Why is the caller just a silhouette during daytime meetings?",
         "unicode": "Two cafés, one receipt."}
TOLERANCE = 1e-5
HOST = "127.0.0.1"
SERVER = """
import sys, uvicorn
from serve import create_app
fd, port = map(int, sys.argv[1:])
uvicorn.run(create_app(port=port, max_models=1), fd=fd, log_level="warning")
"""


def request(port, token, path, data=None):
    conn = http.client.HTTPConnection(HOST, port, timeout=90)
    try:
        conn.request("GET" if data is None else "POST", path,
                     body=None if data is None else json.dumps(data),
                     headers={"X-Pumas-Torch-Token": token, "Content-Type": "application/json"})
        response = conn.getresponse()
        result = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(response.status, result)
        return result
    finally:
        conn.close()


@contextmanager
def sidecar(folder, model):
    token = secrets.token_urlsafe()
    env = dict(os.environ, PUMAS_TORCH_API_TOKEN=token, HF_HUB_OFFLINE="1",
               PUMAS_TORCH_MODEL_ROOTS=str(model), PUMAS_TORCH_PARENT_PID=str(os.getpid()))
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
        proc = subprocess.Popen([sys.executable, "-B", "-c", SERVER, str(sock.fileno()), str(port)],
                                cwd=folder, env=env, pass_fds=(sock.fileno(),))
        try:
            for _ in range(450):
                if proc.poll() is not None:
                    raise RuntimeError("sidecar exited during startup")
                try:
                    request(port, token, "/health")
                    break
                except ConnectionRefusedError:
                    time.sleep(.2)
            else:
                raise TimeoutError("sidecar startup")
            yield port, token
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=30)


@torch.inference_mode()
def direct(model):
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    encoder = AutoModel.from_pretrained(model, local_files_only=True, use_safetensors=True).eval()
    batch = tokenizer(list(CASES.values()), return_tensors="pt", padding=True)
    mask = batch.attention_mask[..., None]
    hidden = encoder(**batch).last_hidden_state
    return torch.nn.functional.normalize((mask * hidden).sum(1) / mask.sum(1))


def compare(expected, rows):
    if [r["index"] for r in rows] != list(range(len(CASES))):
        raise ValueError("wrong row count or order")
    actual = torch.tensor([r["embedding"] for r in rows], dtype=torch.float32)
    if actual.shape != expected.shape or actual.shape != (len(CASES), 384):
        raise ValueError("wrong shape")
    error = (expected - actual).abs().amax(dim=1)
    if not torch.isfinite(error).all() or error.max() > TOLERANCE:
        raise ValueError("embeddings differ")
    return error.tolist()


def run(args):
    tree = args.server.resolve()
    source = {}
    for relative in ("serve.py", "loaders/text_encoder_loader.py", "text_api.py", "control_api.py"):
        source[relative] = hashlib.sha256((tree / relative).read_bytes()).hexdigest()
    if source != json.loads(Path(__file__).with_name("sidecar.json").read_bytes()):
        raise ValueError("different sidecar source")
    model = Path(snapshot_download(MODEL, revision=SHA, local_files_only=args.offline,
                 allow_patterns=["*.json", "vocab.txt", "model.safetensors"]))
    expected = direct(model)
    with sidecar(tree, model) as (port, token):
        request(port, token, "/api/load", dict(model_path=str(model), model_name="mini",
                model_type="text-embedding", device="cpu"))
        rows = request(port, token, "/api/text/embeddings",
                       dict(model_id="mini", input=list(CASES.values())))["data"]
    errors = compare(expected, rows)
    result = dict(pumas=REVISION, source=source, model=MODEL, revision=SHA, tolerance=TOLERANCE,
                  python=platform.python_version(), platform=platform.machine(), device="cpu",
                  packages={p: version(p) for p in ("torch", "transformers", "uvicorn", "fastapi", "psutil")},
                  cases=[dict(id=k, text=CASES[k], direct=expected[i].tolist(), served=rows[i]["embedding"],
                              max_error=errors[i]) for i, k in enumerate(CASES)])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=1, allow_nan=False)
        stream.write("\n")
    print(errors)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("server", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--offline", action="store_true")
    run(cli.parse_args())
