# Back-to-Back Local LLM TPS Benchmark

This benchmark starts each backend sequentially, asks the same essay prompt, records output tokens per second, stops that backend, then moves to the next backend. It does not run the engines in parallel.

Model used by default:

`/run/media/dih/8CEDA5F938E73A48/AI/models/HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf`

Backends:

- `ollama`: creates/uses the `qwen3.5-4b-hauhaucs` Ollama model from `Modelfile`, starts `ollama serve`, calls `/api/generate`.
- `vllm`: starts `vllm serve`, calls OpenAI-compatible `/v1/completions`.
- `llama_cpp`: starts `llama-server`, calls `/completion`.
- `miniforge`: runs `test_miniforge.py` with `uv run --with miniforge[llama-cpp]` and calls Miniforge directly.

## Local Builds

llama.cpp was built from source here:

`vendor/llama.cpp/build/bin/llama-server`

vLLM source was cloned here and installed into `.venv-vllm-cpu` with the documented CPU precompiled extension path:

`vendor/vllm`

This machine is an AMD Ryzen 7 PRO 6850H with AVX2 but no AVX512. vLLM's CPU docs say AMD CPU support requires Zen 4/Genoa or newer for AVX512, and the current HauhauCS Qwen3.5 GGUF fails in vLLM with `GGUF model with architecture qwen35 is not supported yet`. Use a Hugging Face-format model with vLLM if you want to benchmark vLLM on this machine.

Run all back-to-back:

```bash
uv run python benchmark.py
```

Run selected backends:

```bash
uv run python benchmark.py --only ollama miniforge
```

Use a Hugging Face-format model for vLLM if GGUF serving fails:

```bash
uv run python benchmark.py --only vllm --vllm-model /path/to/huggingface/model
```

Results are written to `results.csv`, and the fastest successful backend by TPS is printed at the end.
