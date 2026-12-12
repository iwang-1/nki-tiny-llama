# nki-tiny-llama

[![CI](https://github.com/iwang-1/nki-tiny-llama/actions/workflows/ci.yml/badge.svg)](https://github.com/iwang-1/nki-tiny-llama/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A Llama-style decoder (embedding, RMSNorm, rotary embedding, causal grouped-query attention, SiLU
gated MLP, residual adds, softmax, greedy argmax, KV cache) written as
[NKI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html) kernels for AWS
Trainium, and checked against a NumPy reference in NKI's CPU simulator (`nki.simulate`).
It is a correctness and work-counting project. It has no Trainium hardware timing, and it uses random weights.

## Beyond one attention tile

The decoder streams causal attention across 128-row tiles. During prefill it skips whole
tiles to the right of the causal diagonal. Each query row keeps its running maximum,
normalization sum and weighted value sum. When a larger maximum arrives, both sums
are rescaled before the new tile contributes. This avoids materializing a full score
matrix or a dense causal mask in the NKI path.

| Check | Observed result in the CPU simulator |
|---|---|
| 1,025 tokens in six irregular chunks vs one dense decoder pass | **1,025 / 1,025** top-1 positions matched |
| 2,048-token attention, four query heads | **8,912,896** of 16,777,216 score products evaluated, **46.9% skipped** |
| One query after 4,096 cached tokens | Maximum absolute attention error **1.90e-08** |
| Two decoder configurations, six prompt lengths, cached and uncached | **384 / 384** greedy tokens matched |
| 17 kernel tests and 8 decoder tests | **34 / 34** planted bugs detected |

[Context study](evidence/context.md) · [Numerical errors](evidence/errors.md) · [Mutation results](evidence/mutants.md) · [Work counts](evidence/work.md)

The 2,048-token experiment measures attention in isolation. The largest matmul output
contained 16,384 elements. The simulator counts operations and transfers, so these
results describe algorithmic work without predicting device speed or peak memory.

## Reusing a prefix

The fixed-capacity `KVCache` receives each layer's rotated keys and projected values
directly in its unused rows. The visible length advances only after the decoder finishes.
If a step fails, the next call overwrites the uncommitted tail. Call
`cache.truncate(prefix_length)` to try a different continuation with the same model
and weights. [Tests](test_port.py) compare each branch with a fresh forward pass.

## Architecture

| Op | Kernel in `kernels.py` | Notes |
|---|---|---|
| Token embedding | `embed` | one DMA per row, index read from an int32 tile (`nl.ds`) |
| Linear layers, LM head | `matmul` | tiled 128 x 512 x 128, any size |
| RMSNorm | `rmsnorm` | rows tiled by 128 |
| Rotary embedding | `rope` | all heads of q or k in one call |
| Attention | `causal_attention` | online softmax, grouped query heads, tile-local mask |
| SiLU gate | `silu_gate` | `silu(gate) * up` |
| Residual | `add` | |
| Final probabilities | `softmax` | row max subtracted |
| Greedy choice | `argmax` | first maximum wins, like `np.argmax` |
| KV cache growth | `rope`, `matmul` | direct writes in fixed mode, `append_rows` for the copy baseline |

`model.py` writes the decoder once (`forward`) and runs it on two backends: `NumPy` (the reference,
no tiling, written from the equations) or `NKI` (each op runs as a kernel in the simulator).
Weight names and layouts follow Hugging Face `LlamaForCausalLM`.

**Still on the host (NumPy), not in NKI:** the cos/sin tables,
weight transposes (views), the token list, and the constant index row that `argmax` takes as an input.
Each kernel call also converts its inputs to float32 arrays on the host, as the simulator needs.

## Quickstart

Needs Docker (NKI ships for Linux x86_64 only; on Apple silicon the image runs under emulation).

```sh
./run.sh          # validation table, a few seconds
./run.sh test     # 25 tests
./run.sh context  # evidence/context.{json,md}
./run.sh errors   # evidence/errors.{json,md}   (several minutes)
./run.sh work     # evidence/work.{json,md}
./run.sh mutate   # evidence/mutants.{json,md}
```

The container has no network. The evidence modes write into `evidence/`.

## Correctness evidence

- **Reference:** `NumPy` in `model.py`. Matmuls are float64; the other ops are float32 on float32
  inputs (so `add`, `rope` and `embed` agree with the kernels exactly). It never uses a cache, so a
  cache bug cannot appear on both sides.
- **Per op:** [errors.md](evidence/errors.md) lists max abs and max relative error for every kernel over
  several shapes, including 1, 127 and 129 rows.
  "Relative" means largest error divided by the largest magnitude in the reference, so near-zero elements
  do not blow it up.
- **End to end:** the same file has, for each config and prompt length, greedy tokens matched, top-1
  rows matched, and logit and probability errors. The generation follows the reference's token, so one
  miss is counted once. Probabilities come from the NKI softmax kernel.
- **Edge cases tested:** ties in argmax, softmax on logits near 1000 and attention scores in the
  hundreds (overflow without the max subtraction), a causal-mask test that changes future keys,
  first/last/repeated embedding rows, row tiles that straddle 128.
- **Mutation check:** [mutants.md](evidence/mutants.md) lists each planted bug and the tests that failed.

## Work counts (not a benchmark)

[work.md](evidence/work.md) counts what the kernels do, by wrapping `nl.load`, `nl.store`, `nl.matmul` and
`nl.transpose` while the kernels run in the simulator: matmul tiles, matmul FLOPs, transpose tiles,
and bytes moved HBM to SBUF and back, per op, 12-token prompt then 32 tokens, with and without the cache.

| Width | Cache | Matmul GFLOPs | HBM to SBUF MB | SBUF to HBM MB |
|---:|---|---:|---:|---:|
| 192 | Off | 2.023 | 184.72 | 32.03 |
| 192 | Copy prefix | 0.098 | 148.33 | 2.58 |
| 192 | Fixed capacity | 0.098 | 147.44 | 1.69 |
| 576 | Off | 13.595 | 1117.87 | 80.69 |
| 576 | Copy prefix | 0.663 | 992.40 | 6.73 |
| 576 | Fixed capacity | 0.663 | 989.74 | 4.06 |

All three modes generated identical tokens. At width 576, direct cache writes
reduced counted SBUF-to-HBM bytes by about 40% versus copying the prefix.
Weight reads still dominate traffic. The counters exclude host allocations,
reserved cache capacity and vector-engine work.

## Design boundaries

- **Simulator only.** Nothing ran on Trainium hardware, so there is no latency, throughput, memory
  limit or compiler (NEFF) result here. Passing in `nki.simulate` does not prove a kernel compiles or
  fits on a device.
- **Random weights.** No trained model and no downloaded weights. The weight names follow Hugging Face
  so real weights could be added; that is untested.
- **The reference is my own NumPy.** A misreading of the Llama equations would appear on both sides.
  It was not compared with Hugging Face's implementation.
- The fixed cache handles a single sequence up to the caller's reserved capacity.
  The largest full decoder comparison here uses 1,025 positions.
- **`embed` is one DMA per row**, and `argmax` returns indices as float32, so vocabularies above
  16.7 million are out of range.
- **float32 only.** No bf16 or quantisation.
- Work counts cover tensor-engine matmuls, transposes and DMA bytes only, not vector-engine work.

## Things NKI made me handle

- At most 128 rows per tile, and a slice may not run past the end of a tensor.
- A matmul's left operand is passed as `[K, M]` and must be in SBUF; a transpose needs SBUF input too,
  so matmul results are copied out of PSUM first.
- No divide by a tensor: multiply by `nl.reciprocal`.
- A gather needs a dynamic slice (`nl.ds`) on a loaded index; indexing a table by a tile fails.

## Repository map

| Path | |
|---|---|
| `kernels.py` | the NKI kernels |
| `model.py` | decoder, NumPy and NKI backends, `greedy` |
| `validate.py` | end-to-end comparison; `./run.sh` prints its table |
| `test_kernels.py`, `test_port.py` | per-kernel and end-to-end tests |
| `errors.py`, `work.py`, `mutate.py`, `context.py` | scripts that generate the evidence |
| `evidence/` | `errors`, `work`, `mutants`, `context`, each as `.json` and `.md` |
| `run.sh`, `Dockerfile` | everything runs in Docker with no network |
