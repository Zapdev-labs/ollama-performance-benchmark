#!/usr/bin/env python3
"""Start each backend sequentially and benchmark essay-generation TPS."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import signal
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
MINIFORGE_ROOT = Path("/run/media/dih/8CEDA5F938E73A48/minifroge-no-pr/miniforge")
MODEL_PATH = Path(
    "/run/media/dih/8CEDA5F938E73A48/AI/models/HauhauCS/"
    "Qwen3.5-4B-Uncensored-HauhauCS-Aggressive/"
    "Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"
)
OLLAMA_MODEL = "qwen3.5-4b-hauhaucs"
PROMPT = (
    "Write a detailed essay of about 900 words explaining how local large language model "
    "inference engines differ in architecture, startup overhead, memory use, and token "
    "generation throughput. Use clear section transitions and practical examples."
)


@dataclass(frozen=True)
class Backend:
    name: str
    command: list[str]
    url: str | None
    api: str
    model: str
    startup_timeout: float = 180


@dataclass(frozen=True)
class Result:
    backend: str
    ok: bool
    latency_s: float
    output_tokens: int
    tokens_per_second: float
    startup_s: float
    error: str = ""


def post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def get_url(url: str, timeout: float) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout):
            return True
    except (urllib.error.URLError, TimeoutError):
        return False


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text.split()) * 1.33))


def terminate(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=20)


def wait_for_server(backend: Backend, process: subprocess.Popen[str] | None) -> float:
    if backend.url is None:
        return 0
    started = time.perf_counter()
    health_url = f"{backend.url.rstrip('/')}/"
    while time.perf_counter() - started < backend.startup_timeout:
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"process exited during startup with code {process.returncode}"
            )
        if get_url(health_url, timeout=2):
            return time.perf_counter() - started
        time.sleep(1)
    raise TimeoutError(f"server did not respond at {health_url}")


def run_http_inference(
    backend: Backend, max_tokens: int, timeout: float
) -> tuple[int, float]:
    started = time.perf_counter()
    if backend.api == "ollama":
        body = post_json(
            f"{backend.url}/api/generate",
            {
                "model": backend.model,
                "prompt": PROMPT,
                "stream": False,
                "options": {"num_predict": max_tokens, "temperature": 0},
            },
            timeout,
        )
        latency = time.perf_counter() - started
        return (
            int(body.get("eval_count") or estimate_tokens(body.get("response", ""))),
            latency,
        )
    if backend.api == "llama_cpp":
        body = post_json(
            f"{backend.url}/completion",
            {
                "prompt": PROMPT,
                "n_predict": max_tokens,
                "temperature": 0,
                "stream": False,
            },
            timeout,
        )
        latency = time.perf_counter() - started
        timings = body.get("timings") or {}
        return (
            int(timings.get("predicted_n") or estimate_tokens(body.get("content", ""))),
            latency,
        )
    body = post_json(
        f"{backend.url}/v1/completions",
        {
            "model": backend.model,
            "prompt": PROMPT,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": False,
        },
        timeout,
    )
    latency = time.perf_counter() - started
    usage = body.get("usage") or {}
    text = (body.get("choices") or [{}])[0].get("text", "")
    return int(usage.get("completion_tokens") or estimate_tokens(text)), latency


def run_miniforge(max_tokens: int, timeout: float) -> tuple[int, float]:
    command = [
        "uv",
        "run",
        "--project",
        str(MINIFORGE_ROOT),
        "python",
        str(ROOT / "test_miniforge.py"),
        "--model",
        str(MODEL_PATH),
        "--max-tokens",
        str(max_tokens),
        "--prompt",
        PROMPT,
    ]
    started = time.perf_counter()
    completed = subprocess.run(
        command, cwd=ROOT, text=True, capture_output=True, timeout=timeout, check=False
    )
    latency = time.perf_counter() - started
    if completed.returncode != 0:
        raise RuntimeError((completed.stderr or completed.stdout).strip())
    body = json.loads(completed.stdout.strip().splitlines()[-1])
    return int(body["output_tokens"]), float(body.get("latency_s") or latency)


def run_backend(backend: Backend, max_tokens: int, timeout: float) -> Result:
    process: subprocess.Popen[str] | None = None
    startup_s = 0.0
    started = time.perf_counter()
    try:
        if backend.name == "miniforge":
            tokens, latency = run_miniforge(max_tokens, timeout)
            return Result(
                backend.name,
                True,
                latency,
                tokens,
                tokens / latency if latency else 0,
                0,
            )

        process = subprocess.Popen(
            backend.command,
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            start_new_session=True,
        )
        startup_s = wait_for_server(backend, process)
        tokens, latency = run_http_inference(backend, max_tokens, timeout)
        return Result(
            backend.name,
            True,
            latency,
            tokens,
            tokens / latency if latency else 0,
            startup_s,
        )
    except Exception as exc:
        return Result(
            backend.name,
            False,
            time.perf_counter() - started,
            0,
            0,
            startup_s,
            str(exc),
        )
    finally:
        if process is not None:
            terminate(process)


def require_file(path: Path) -> None:
    if not path.exists():
        raise SystemExit(f"Missing model file: {path}")


def build_backends(args: argparse.Namespace) -> list[Backend]:
    local_llama_server = (
        ROOT / "vendor" / "llama.cpp" / "build" / "bin" / "llama-server"
    )
    llama_server = (
        str(local_llama_server)
        if local_llama_server.exists()
        else shutil.which(args.llama_server_bin)
    )
    local_vllm = ROOT / ".venv-vllm-cpu" / "bin" / "vllm"
    vllm_bin = str(local_vllm) if local_vllm.exists() else "vllm"
    backends = [
        Backend(
            "ollama",
            ["ollama", "serve"],
            "http://127.0.0.1:11434",
            "ollama",
            OLLAMA_MODEL,
        ),
        Backend(
            "vllm",
            [
                vllm_bin,
                "serve",
                args.vllm_model,
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
                "--dtype",
                "bfloat16",
            ],
            "http://127.0.0.1:8000",
            "openai",
            args.vllm_model,
        ),
        Backend(
            "llama_cpp",
            [
                llama_server or args.llama_server_bin,
                "-m",
                str(MODEL_PATH),
                "--host",
                "127.0.0.1",
                "--port",
                "8082",
            ],
            "http://127.0.0.1:8082",
            "llama_cpp",
            str(MODEL_PATH),
        ),
        Backend("miniforge", [], None, "miniforge", str(MODEL_PATH)),
    ]
    selected = set(args.only or [backend.name for backend in backends])
    return [backend for backend in backends if backend.name in selected]


def ensure_ollama_model() -> None:
    completed = subprocess.run(
        ["ollama", "show", OLLAMA_MODEL],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode == 0:
        return
    subprocess.run(
        ["ollama", "create", OLLAMA_MODEL, "-f", str(ROOT / "Modelfile")],
        cwd=ROOT,
        check=True,
    )


def write_results(path: Path, results: list[Result]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(Result.__dataclass_fields__))
        writer.writeheader()
        for result in results:
            writer.writerow(result.__dict__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", nargs="+", choices=["ollama", "vllm", "llama_cpp", "miniforge"]
    )
    parser.add_argument("--vllm-model", default=str(MODEL_PATH))
    parser.add_argument("--llama-server-bin", default="llama-server")
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--csv", type=Path, default=ROOT / "results.csv")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_file(MODEL_PATH)
    results: list[Result] = []
    for backend in build_backends(args):
        if backend.name == "ollama":
            ensure_ollama_model()
        if (
            backend.name == "llama_cpp"
            and not Path(backend.command[0]).exists()
            and shutil.which(args.llama_server_bin) is None
        ):
            results.append(
                Result(
                    backend.name,
                    False,
                    0,
                    0,
                    0,
                    0,
                    f"missing executable: {args.llama_server_bin}",
                )
            )
            continue
        print(f"Running {backend.name} back-to-back benchmark...")
        result = run_backend(backend, args.max_tokens, args.timeout)
        results.append(result)
        status = "ok" if result.ok else f"failed: {result.error}"
        print(
            f"{backend.name}: {status}, TPS={result.tokens_per_second:.2f}, tokens={result.output_tokens}"
        )

    write_results(args.csv, results)
    winners = [result for result in results if result.ok]
    if winners:
        fastest = max(winners, key=lambda result: result.tokens_per_second)
        print(
            f"Fastest TPS: {fastest.backend} at {fastest.tokens_per_second:.2f} tok/s"
        )
    print(f"Wrote {args.csv}")
    return 0 if winners else 1


if __name__ == "__main__":
    raise SystemExit(main())
