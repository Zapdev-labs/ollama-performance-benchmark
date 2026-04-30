#!/usr/bin/env python3
"""Direct Miniforge TPS test used by benchmark.py."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text.split()) * 1.33))


def infer_model_params_b(model_path: str) -> float:
    matches = re.findall(
        r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)\s*[bB](?![A-Za-z])", model_path
    )
    for raw in matches:
        value = float(raw)
        if 0.1 <= value <= 2000.0:
            return value
    return 2.7


async def main_async() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-tokens", type=int, default=768)
    args = parser.parse_args()

    from miniforge.core.engine import InferenceEngine
    from miniforge.utils.config import M7Config

    config = M7Config.from_hardware(
        model_params_b=infer_model_params_b(args.model),
        is_moe=False,
    )
    config.default_temperature = 0
    engine = InferenceEngine(
        model_path=args.model,
        backend="llama_cpp",
        config=config.get_backend_config(),
    )
    await engine.initialize()
    started = time.perf_counter()
    response = await engine.generate(
        args.prompt, max_tokens=args.max_tokens, temperature=0
    )
    latency = time.perf_counter() - started
    text = str(response)
    info = await engine.get_info()
    last_generation = info.get("last_generation", {})
    tokens = int(last_generation.get("completion_tokens") or estimate_tokens(text))
    print(
        json.dumps(
            {
                "latency_s": latency,
                "output_tokens": tokens,
                "tokens_per_second": tokens / latency,
            }
        )
    )
    await engine.cleanup()
    return 0


def main() -> int:
    return asyncio.run(main_async())


if __name__ == "__main__":
    raise SystemExit(main())
