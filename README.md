# nki-tiny-llama

[![CI](https://github.com/iwang-1/nki-tiny-llama/actions/workflows/ci.yml/badge.svg)](https://github.com/iwang-1/nki-tiny-llama/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A Llama-style decoder with its math written as [NKI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html)
kernels (AWS Trainium's kernel language), and a check that the port computes the same model as a
plain NumPy reference. I built it to learn how a model is moved onto an accelerator.

## Results

Random weights, three 12-token prompts per config, 8 greedy tokens each, run in NKI's CPU simulator.

| Config | KV cache | Greedy tokens matched | Worst logit difference |
|---|---|---|---|
| 192 wide, 2 layers | no | 24/24 | 2.06e-06 |
| 192 wide, 2 layers | yes | 24/24 | 2.05e-06 |
| 576 wide, 9/3 heads, 2 layers | no | 24/24 | 2.27e-06 |
| 576 wide, 9/3 heads, 2 layers | yes | 24/24 | 1.85e-06 |

## KV cache

Without a cache, every new token recomputes all earlier positions. The cache keeps each layer's keys
(already rotated) and values, so only the new token goes through the model. The cached port is
checked against a reference that never caches.

Multiply-adds in matmuls and attention to generate 32 tokens after a 12-token prompt:

| Config | Without cache | With cache | Ratio |
|---|---|---|---|
| 192 wide, 2 layers | 1,011,462,144 | 49,190,400 | 20.6x |
| 576 wide, 9/3 heads, 2 layers | 6,797,463,552 | 331,448,832 | 20.5x |

This counts arithmetic, not time. It is not a measured speedup on Trainium.

## What is in it

| File | |
|---|---|
| `kernels.py` | tiled matmul, RMSNorm, rotary embedding, causal attention, SiLU gate |
| `model.py` | the decoder, written once and run on either NumPy or the kernels |
| `validate.py` | compares logits and greedy tokens |
| `test_port.py` | the port matches, and a deliberately broken kernel is caught |

Embedding lookup, residual additions and head slicing stay in NumPy.

## Run

Needs Docker (NKI ships for Linux x86_64 only).

```sh
./run.sh test
./run.sh
```

## Things NKI made me handle

- At most 128 rows per tile, and a slice may not run past the end of a tensor.
- A matmul's left operand is passed as `[K, M]` and must be in SBUF; a transpose needs SBUF input
  too, so matmul results are copied out of PSUM first.
- No divide by a tensor: multiply by `nl.reciprocal`.

## Limits

- Random weights, not a trained model. The weight names follow Hugging Face so real ones can be added.
- The reference is my own NumPy, so a misreading of the Llama equations would appear on both sides.
- Simulator only: nothing here says anything about speed on Trainium.
- At most 128 tokens.
