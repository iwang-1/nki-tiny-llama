#!/bin/sh
# ./run.sh          validation table
# ./run.sh test     tests
# ./run.sh errors   error tables         -> evidence/errors.{json,md}
# ./run.sh work     work counts           -> evidence/work.{json,md}
# ./run.sh mutate   planted-bug check     -> evidence/mutants.{json,md}
# ./run.sh context  attention tile study  -> evidence/context.{json,md}
# ./run.sh plots    README figures        -> docs/{attention,work}.svg
cd "$(dirname "$0")" || exit 1
mode=ro
case "$1" in
  test) cmd="python -m unittest -v test_kernels test_port test_readme" ;;
  errors|work|mutate|context|plots) cmd="python $1.py"; mode=rw ;;
  ""|validate) cmd="python validate.py" ;;
  *) echo "usage: ./run.sh [validate|test|errors|work|mutate|context|plots]" >&2; exit 2 ;;
esac
docker image inspect nki-tiny-llama >/dev/null 2>&1 || docker build --load --platform linux/amd64 -t nki-tiny-llama . || exit 1
exec docker run --rm --platform linux/amd64 --network none --tmpfs /tmp -e PYTHONWARNINGS=ignore -e PYTHONDONTWRITEBYTECODE=1 \
  -e OPENBLAS_NUM_THREADS=1 \
  -v "$PWD:/port:$mode" -w /port nki-tiny-llama $cmd
