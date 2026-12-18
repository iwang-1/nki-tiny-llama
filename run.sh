#!/bin/sh
# ./run.sh          validation table
# ./run.sh test     tests
# ./run.sh errors   error tables         -> evidence/errors.{json,md}
# ./run.sh work     work counts           -> evidence/work.{json,md}
# ./run.sh mutate   planted-bug check     -> evidence/mutants.{json,md}
# ./run.sh context  attention tile study  -> evidence/context.{json,md}
# ./run.sh hf      Hugging Face check    -> evidence/hf.{json,md} (own image: torch, transformers)
# ./run.sh precision bfloat16 operand study -> evidence/precision.{json,md}
# ./run.sh plots    README figures        -> docs/{attention,work}.svg
cd "$(dirname "$0")" || exit 1
mode=ro
image=nki-tiny-llama
case "$1" in
  test) cmd="python -m unittest -v test_kernels test_port test_readme" ;;
  errors|work|mutate|context|plots|precision) cmd="python $1.py"; mode=rw ;;
  hf) cmd="python hf_check.py"; mode=rw; image=nki-tiny-llama-hf ;;
  ""|validate) cmd="python validate.py" ;;
  *) echo "usage: ./run.sh [validate|test|errors|work|mutate|context|plots|precision|hf]" >&2; exit 2 ;;
esac
dockerfile=Dockerfile; [ "$image" = nki-tiny-llama-hf ] && dockerfile=Dockerfile.hf
docker image inspect "$image" >/dev/null 2>&1 || docker build --load --platform linux/amd64 -f "$dockerfile" -t "$image" . || exit 1
exec docker run --rm --platform linux/amd64 --network none --tmpfs /tmp -e PYTHONWARNINGS=ignore -e PYTHONDONTWRITEBYTECODE=1 \
  -e OPENBLAS_NUM_THREADS=1 \
  -v "$PWD:/port:$mode" -w /port "$image" $cmd
