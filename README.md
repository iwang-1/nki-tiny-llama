# nki-tiny-llama

[![CI](https://github.com/iwang-1/nki-tiny-llama/actions/workflows/ci.yml/badge.svg)](https://github.com/iwang-1/nki-tiny-llama/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

This is a small language model, the Llama design, with its math written in
[NKI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html), the kernel language
for AWS Trainium chips. Every kernel is checked against a plain NumPy version of the same model, in
NKI's CPU simulator. The weights are random and nothing has run on Trainium hardware, so this repo
is about getting the computation right and counting the work it does, not about speed.

<img src="docs/attention.svg" width="100%" alt="Attention probabilities from the NumPy reference, from the NKI kernel, and their absolute difference. The two look the same; the difference is at float32 rounding level.">

One real head of the decoder, computed twice. `./run.sh plots` redraws it.

## Results at a glance

| Question | Measured in the simulator | Raw output |
|---|---|---|
| Does the port compute the same model? | 384 of 384 greedy tokens and 21,108 of 21,108 positions (top-1) match the reference. Worst logit error 2.6e-06. | [errors.md](evidence/errors.md) |
| Is the NumPy reference itself right? | Hugging Face `LlamaForCausalLM` loaded with the same random weights: 9 of 9 config and prompt cases agree, worst logit error 3.3e-06, and 54 of 54 greedy tokens match HF `generate` using this repo's fixed KV cache. A wrong rotary layout is off by more than 1 on the same check. | [hf.md](evidence/hf.md) |
| How much does bfloat16 cost? | Rounding matmul operands to bfloat16 (float32 accumulate), with and without attention operands: worst logit error 2.5e-02 absolute (6.2e-03 relative), 127 of 128 greedy tokens and 7,574 of 7,616 top-1 positions still match. Values rounded only, not a bfloat16 kernel. | [precision.md](evidence/precision.md) |
| Does it hold past one 128-row tile? | 1,025 of 1,025 positions match in a six-chunk cached pass. At 2,048 tokens attention skips 46.9% of score products. One query after 4,096 cached tokens is within 1.9e-08. | [context.md](evidence/context.md) |
| What does the KV cache save? | For 32 new tokens at widths 192 and 576: matmul arithmetic down 20.6x and 20.5x, writes back to HBM down 19.0x and 19.9x, reads from HBM down only 1.3x and 1.1x. | [work.md](evidence/work.md) |
| Would the tests notice a broken kernel? | 36 of 36 planted bugs make at least one of the 27 model tests fail. | [mutants.md](evidence/mutants.md) |

## Where the work goes

<img src="docs/work.svg" width="100%" alt="Bar charts of matmul GFLOPs, HBM to SBUF bytes and SBUF to HBM bytes, with no cache, a copying cache and a fixed-capacity cache, at widths 192 and 576. The cache removes most arithmetic and writes but little read traffic.">

| Width | Cache | Matmul GFLOPs | HBM to SBUF MB | SBUF to HBM MB |
|---:|---|---:|---:|---:|
| 192 | Off | 2.023 | 184.72 | 32.03 |
| 192 | Copy prefix | 0.098 | 148.33 | 2.58 |
| 192 | Fixed capacity | 0.098 | 147.44 | 1.69 |
| 576 | Off | 13.595 | 1117.87 | 80.69 |
| 576 | Copy prefix | 0.663 | 992.40 | 6.73 |
| 576 | Fixed capacity | 0.663 | 989.74 | 4.06 |

- The cache removes recomputation but hardly any reading: each new token still streams every weight
  matrix from HBM. On hardware that traffic would probably matter more than the arithmetic, but I
  have not measured it.
- Writing new keys and values straight into reserved cache rows, instead of copying the prefix, cuts
  writes to HBM by another 35% and 40%.

These are counts, taken by wrapping `nl.load`, `nl.store`, `nl.matmul` and `nl.transpose` while the
kernels run. They leave out vector-engine work, host allocations and reserved cache capacity, and
they are not Trainium time.

## Architecture

```mermaid
flowchart TB
    ids[token ids] --> embed
    tables["cos and sin tables (host)"] -.-> rope
    subgraph layer["one decoder layer, repeated"]
        direction TB
        n1[rmsnorm] --> qkv["matmul: q, k, v"]
        qkv -- q, k --> rope[rope]
        rope -- k --> cache[("KV cache<br/>fixed rows")]
        qkv -- v --> cache
        rope -- q --> attn[causal_attention]
        cache -- k, v --> attn
        attn --> o["matmul: o_proj"]
        o --> a1[add residual]
        a1 --> n2[rmsnorm]
        n2 --> gu["matmul: gate, up"]
        gu --> silu[silu_gate]
        silu --> down["matmul: down"]
        down --> a2[add residual]
    end
    embed --> n1
    a2 --> fn["rmsnorm, matmul: lm_head"]
    fn --> pick["softmax, argmax"]
```

`model.py` writes the decoder once (`forward`) and runs it on two backends: `NumPy`, written straight
from the equations with no tiling, or `NKI`, where each op is a kernel in `kernels.py`. Weight names
and layouts follow Hugging Face `LlamaForCausalLM`.

| Kernel | What it does in NKI terms |
|---|---|
| `matmul` | tiled 128 x 512 x 128, any size |
| `causal_attention` | streams key tiles with an online softmax, so no full score matrix or mask is built |
| `rmsnorm`, `silu_gate`, `add`, `softmax`, `argmax` | rows tiled by 128 |
| `rope` | all heads of q or k in one call |
| `embed` | one DMA per row, index read from an int32 tile |
| `attention`, `append_rows` | single-tile and copying baselines, not used by the fixed-cache decoder |

**Still on the host:** the cos and sin tables, weight transposes (views), the token list, the constant
index row that `argmax` takes as input, and converting inputs to float32 arrays for the simulator.

### Streaming attention and the cache

Attention walks the keys 128 at a time. Each query row keeps a running maximum, a sum of exponentials
and a weighted sum of values, and rescales both sums when a later tile raises the maximum. Tiles
wholly in the future are skipped. `KVCache` has fixed capacity: each layer writes its new keys and
values into unused rows, and the visible length advances only after the whole forward pass succeeds.
`cache.truncate(n)` returns to a shared prefix to try another continuation.

## Quickstart

Needs Docker. NKI ships for Linux x86_64 only, so Apple silicon runs the image under emulation.

```sh
./run.sh          # validation table, a few seconds
./run.sh test     # 27 model tests, plus checks that this README matches evidence/
./run.sh plots    # docs/*.svg
./run.sh context  # evidence/context.{json,md}
./run.sh work     # evidence/work.{json,md}
./run.sh mutate   # evidence/mutants.{json,md}
./run.sh errors   # evidence/errors.{json,md}, several minutes
./run.sh precision # evidence/precision.{json,md}
./run.sh hf       # evidence/hf.{json,md}; builds a second image with torch and transformers
```

The container has no network.

## Correctness evidence

- **Independent path:** the NumPy backend does dense attention with an explicit mask and never
  caches, so a tiling or cache bug cannot appear on both sides. Its matmuls are float64; the other
  ops run in float32 on float32 inputs.
- **Per kernel:** tests cover 1, 127, 128, 129 and more rows, ties in `argmax`, scores large enough
  to overflow without subtracting the maximum, future keys that must not change earlier rows, and
  cache branching and rollback. [errors.md](evidence/errors.md) lists max absolute and relative error
  per op, where relative means divided by the largest magnitude in the reference.
- **End to end:** 2 configs, 6 prompt lengths from 1 to 257, cached and uncached. Generation follows
  the reference's token, so one miss is counted once.
- **Mutation check:** [mutants.md](evidence/mutants.md) lists each planted bug and the tests that
  failed.
- **CI:** runs the tests, then regenerates the work counts and the mutation results and fails if
  either differs from the committed files. A second job runs `./run.sh hf`, which fails if the port or
  the NumPy reference drifts from Hugging Face.

## Design boundaries

- **Simulator only.** No latency, throughput, memory limit or compiler (NEFF) result. Passing in
  `nki.simulate` does not show that a kernel compiles or fits on a device.
- **No pretrained weights.** The Hugging Face check loads random weights into HF's own model, so
  the Llama equations are checked but real activation statistics (outlier channels, trained attention
  patterns) are not. A real small model was not tried.
- **One sequence**, up to the cache capacity the caller reserves. The longest full-decoder comparison
  uses 1,025 positions; the 2,048 and 4,096 cases exercise attention alone.
- **float32 kernels.** bfloat16 is only emulated by rounding operands; there is no bfloat16 kernel, storage or quantisation. `argmax` returns indices as float32, so vocabularies
  above 16.7 million are out of range.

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
| `model.py` | decoder, both backends, `KVCache`, `greedy` |
| `test_kernels.py`, `test_port.py` | per-kernel and end-to-end tests |
| `test_readme.py` | README numbers, chart and links against `evidence/` |
| `validate.py` | end-to-end comparison; `./run.sh` prints its table |
| `hf_check.py`, `Dockerfile.hf` | the Hugging Face cross-check and its image |
| `precision.py` | the bfloat16 rounding study |
| `errors.py`, `work.py`, `mutate.py`, `context.py`, `plots.py` | scripts that generate evidence and figures |
| `evidence/`, `docs/` | their committed output |
| `run.sh`, `Dockerfile` | everything runs in Docker with no network |
