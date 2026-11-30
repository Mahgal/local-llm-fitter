# local-llm-fitter

![local-llm-fitter demo](demo.png)

**Before you download 40 GB of weights, find out in 0.08 seconds whether the model will actually fit on your machine.**

`local-llm-fitter` detects your hardware (total RAM, available RAM, CPU cores, NVIDIA VRAM when present), then checks it against a built-in table of 13 mainstream open-weight models and tells you, for every quant level (Q4 / Q5 / Q8 / FP16), how much memory each model needs — ending in three plain verdicts: **recommended**, **max fit**, **not recommended**. Median runtime 0.076 s over 7 runs (measured 2026-11-30, `--ram 32 --vram 0`). No downloads, no dependencies, no telemetry. Pure Python standard library.

## Why now (2026-11-30)

Local LLMs are having another moment: `jingyaogong/minimind` ("train your own 64M LLM in 2 hours") gained +353 stars today on GitHub Trending, and tiny-model tooling keeps climbing. The most common local-LLM failure is still the dumbest one: downloading tens of gigabytes, then discovering the model does not fit. This tool answers the fit question *before* the download.

## Quick start (30 seconds)

```bash
git clone https://github.com/Mahgal/local-llm-fitter.git
cd local-llm-fitter
python3 local_llm_fitter.py                  # your machine, as detected
python3 local_llm_fitter.py --ram 32 --vram 0   # what-if: 32 GB RAM, no GPU
python3 local_llm_fitter.py --json           # machine-readable
python3 tests/run_tests.py                   # 9 tests, stdlib only
```

## Example output (real run, `--ram 32 --vram 0`)

```text
local-llm-fitter
============================================================
Hardware
------------------------------------------------------------
RAM total: 32.0 GB | RAM available: 32.0 GB | CPU cores: 4 | GPU: unknown / none detected

✅ RECOMMENDED — fits comfortably (even at Q8)
------------------------------------------------------------
  Mistral 7B v0.3 [7.25B dense]
      Q4 5.0 GB · Q5 6.0 GB · Q8 9.0 GB · FP16 16.9 GB
  Qwen2.5 7B [7.62B dense]
      Q4 5.2 GB · Q5 6.2 GB · Q8 9.4 GB · FP16 17.8 GB
  Meta Llama 3.1 8B [8.03B dense]
      Q4 5.4 GB · Q5 6.5 GB · Q8 9.8 GB · FP16 18.7 GB
  Google Gemma 2 9B [9.24B dense]
      Q4 6.1 GB · Q5 7.3 GB · Q8 11.2 GB · FP16 21.3 GB
  Microsoft Phi-4 14B [14.7B dense]
      Q4 9.1 GB · Q5 11.1 GB · Q8 17.2 GB · FP16 33.3 GB

⚠️  MAX FIT — fits at Q4, no headroom for higher quants
------------------------------------------------------------
  Google Gemma 2 27B [27.2B dense]
      Q4 16.0 GB · Q5 19.7 GB · Q8 30.9 GB · FP16 60.8 GB
  Qwen2.5 32B [32.5B dense]
      Q4 18.9 GB · Q5 23.3 GB · Q8 36.8 GB · FP16 72.5 GB
  Mixtral 8x7B [MoE: 46.7B total / 12.9B active per token]
      Q4 26.7 GB · Q5 33.1 GB · Q8 52.4 GB · FP16 103.7 GB

❌ NOT RECOMMENDED — Q4 alone exceeds 85% of RAM
------------------------------------------------------------
  Meta Llama 3.1 70B [70.6B dense]
      Q4 39.8 GB · Q5 49.5 GB · Q8 78.7 GB · FP16 156.3 GB
  Qwen2.5 72B [72.7B dense]
      Q4 41.0 GB · Q5 51.0 GB · Q8 81.0 GB · FP16 160.9 GB
  Qwen3 235B-A22B [MoE: 235B total / 22B active per token]
      Q4 130.2 GB · Q5 162.6 GB · Q8 259.5 GB · FP16 518.0 GB
  Meta Llama 3.1 405B [405.9B dense]
      Q4 224.2 GB · Q5 280.1 GB · Q8 447.5 GB · FP16 894.0 GB
  DeepSeek V3 671B [MoE: 671B total / 37B active per token]
      Q4 370.1 GB · Q5 462.3 GB · Q8 739.1 GB · FP16 1477.2 GB

Estimates only (params × bytes/param × 1.10 + 1.0 GB KV/runtime). Check the download page for real file sizes.
```

## How it decides

| Verdict | Meaning |
|---|---|
| Recommended | Fits comfortably, even at Q8 |
| Max fit | Fits at Q4, no headroom for higher quants |
| Not recommended | Q4 alone exceeds 85% of RAM |

- **MoE done right** — memory is sized on *total* parameters (all experts must be resident), not active-per-token params.
- **Size formula** — `params × bytes-per-param × 1.10 + 1.0 GB` (10% GGUF overhead + runtime/KV allowance for ~4k context). Estimates, not guarantees: always check the actual file size.
- **Graceful degradation** — unreadable hardware reads as `unknown`, never a crash.

## License

MIT. See [LICENSE](LICENSE).
