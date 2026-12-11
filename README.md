# nki-tiny-llama

[![CI](https://github.com/iwang-1/nki-tiny-llama/actions/workflows/ci.yml/badge.svg)](https://github.com/iwang-1/nki-tiny-llama/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A Llama-style decoder (embedding, RMSNorm, rotary embedding, causal grouped-query attention, SiLU
gated MLP, residual adds, softmax, greedy argmax, KV cache) written as
[NKI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html) kernels for AWS
Trainium, and checked against a NumPy reference in NKI's CPU simulator (`nki.simulate`).
It is a correctness and work-counting project. It has no Trainium hardware timing, and it uses random weights.

## Results at a glance

All numbers below come from scripts in this repo; the raw output is in [`evidence/`](evidence).

- **Correctness:** across 2 configs, 4 prompt lengths (1, 12, 64, 100 tokens), with and without the
  KV cache, 16 greedy tokens each (16 generation runs per config pair, 256 tokens in all), every greedy token matches the
  reference and every position's top-1 logit matches. Worst logit error is 2.7e-06 absolute
  (6.4e-07 relative to the largest logit). See [errors.md](evidence/errors.md).
- **Per-kernel tests:** 12 kernels-level tests over 1, 2, 127, 128, 129 and 300 rows (plus larger matmul shapes),
  and 4 end-to-end tests. 16 tests in all (`./run.sh test`, also run by CI).
- **Mutation check:** 25 planted bugs in 10 kernels, **25 caught** by the tests. The first run caught 24; the survivor
  (attention without the row-max subtraction) exposed a test gap, which `test_attention_large_scores`
  now covers. See [mutants.md](evidence/mutants.md).
- **KV cache, counted not timed:** generating 32 tokens after a 12-token prompt, the cache cuts matmul
  FLOPs 20.6x (192 wide) and 20.5x (576 wide), and bytes written SBUF to HBM about 12x. It cuts bytes
  read HBM to SBUF only 1.2x and 1.1x, because every decode step still reads all the weights. See
  [work.md](evidence/work.md).

## Architecture

| Op | Kernel in `kernels.py` | Notes |
|---|---|---|
| Token embedding | `embed` | one DMA per row, index read from an int32 tile (`nl.ds`) |
| Linear layers, LM head | `matmul` | tiled 128 x 512 x 128, any size |
| RMSNorm | `rmsnorm` | rows tiled by 128 |
| Rotary embedding | `rope` | all heads of q or k in one call |
| Attention | `attention` | all heads, causal mask input, grouped-query: each key/value head loaded once per group |
| SiLU gate | `silu_gate` | `silu(gate) * up` |
| Residual | `add` | |
| Final probabilities | `softmax` | row max subtracted |
| Greedy choice | `argmax` | first maximum wins, like `np.argmax` |
| KV cache growth | `append_rows` | |

`model.py` writes the decoder once (`forward`) and runs it on two backends: `NumPy` (the reference,
no tiling, written from the equations) or `NKI` (each op runs as a kernel in the simulator).
Weight names and layouts follow Hugging Face `LlamaForCausalLM`.

**Still on the host (NumPy), not in NKI:** the cos/sin tables and the causal mask (built once per call),
weight transposes (views), the token list, and the constant index row that `argmax` takes as an input.
Each kernel call also converts its inputs to float32 arrays on the host, as the simulator needs.

## Quickstart

Needs Docker (NKI ships for Linux x86_64 only; on Apple silicon the image runs under emulation).

```sh
./run.sh          # validation table, a few seconds
./run.sh test     # 16 tests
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
  several shapes, including 1, 127 and 129 rows. Largest per-op relative error is 4.5e-07 (matmul).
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

| Config | FLOPs, no cache | FLOPs, cache | HBM to SBUF MB, no cache | HBM to SBUF MB, cache | SBUF to HBM MB, no cache | SBUF to HBM MB, cache |
|---|---|---|---|---|---|---|
| 192 wide, 3/1 heads | 2.023 G | 0.098 G | 184.9 | 148.3 | 32.0 | 2.6 |
| 576 wide, 9/3 heads | 13.595 G | 0.663 G | 1118.1 | 992.4 | 80.7 | 6.7 |

What the counts show, and what they do not:

- The cache removes recomputation (about 20x fewer FLOPs) but not weight traffic: one new token
  still streams every weight matrix, so HBM reads barely fall. Decode is bound by that traffic, not by FLOPs.
- Matmul tile counts are identical with and without the cache, because a 1-row tile and a 128-row tile
  are one tile each. Tiles are not a cost measure here.
- `append_rows` copies the whole cache every step. A real implementation would write new rows in
  place; that is not done here.
- These are counts, not Trainium time. The engines overlap on hardware, the kernels are untuned, and
  nothing here was run on a Trainium device.

## Design boundaries

- **Simulator only.** Nothing ran on Trainium hardware, so there is no latency, throughput, memory
  limit or compiler (NEFF) result here. Passing in `nki.simulate` does not prove a kernel compiles or
  fits on a device.
- **Random weights.** No trained model and no downloaded weights. The weight names follow Hugging Face
  so real weights could be added; that is untested.
- **The reference is my own NumPy.** A misreading of the Llama equations would appear on both sides.
  It was not compared with Hugging Face's implementation.
- **At most 128 tokens** of context: attention keeps all keys in one tile. Longer needs key tiling
  with an online softmax.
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
| `errors.py`, `work.py`, `mutate.py` | scripts that generate the evidence |
| `evidence/` | `errors`, `work`, `mutants`, each as `.json` and `.md` |
| `run.sh`, `Dockerfile` | everything runs in Docker with no network |
