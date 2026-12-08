# nki-tiny-llama

A Llama-style decoder with its math written as [NKI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html)
kernels (AWS Trainium's kernel language), and a check that the port computes the same model as a
plain NumPy reference. I built it to learn how a model is moved onto an accelerator.

## Results

Random weights, three 12-token prompts per config, 8 greedy tokens each, run in NKI's CPU simulator.

| Config | Greedy tokens matched | Worst logit difference |
|---|---|---|
| 192 wide, 2 layers | 24/24 | 2.06e-06 |
| 576 wide, 9/3 heads, 2 layers | 24/24 | 2.27e-06 |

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
- At most 128 tokens, no KV cache.
