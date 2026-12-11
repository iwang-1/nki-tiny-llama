#!/bin/sh
# ./run.sh          validation table
# ./run.sh test     tests
# ./run.sh errors   error tables         -> evidence/errors.{json,md}
# ./run.sh work     work counts           -> evidence/work.{json,md}
# ./run.sh mutate   planted-bug check     -> evidence/mutants.{json,md}
cd "$(dirname "$0")" || exit 1
docker image inspect nki-tiny-llama >/dev/null 2>&1 || docker build --load --platform linux/amd64 -t nki-tiny-llama . || exit 1
mode=ro
case "$1" in
  test) cmd="python -m unittest -v test_kernels test_port" ;;
  errors|work|mutate) cmd="python $1.py"; mode=rw ;;
  *) cmd="python validate.py" ;;
esac
exec docker run --rm --platform linux/amd64 --network none --tmpfs /tmp -e PYTHONWARNINGS=ignore -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD:/port:$mode" -w /port nki-tiny-llama $cmd
