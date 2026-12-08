#!/bin/sh
# ./run.sh        validation table
# ./run.sh test   tests
cd "$(dirname "$0")" || exit 1
docker image inspect nki-tiny-llama >/dev/null 2>&1 || docker build --load --platform linux/amd64 -t nki-tiny-llama . || exit 1
script=validate.py
[ "$1" = test ] && script=test_port.py
exec docker run --rm --platform linux/amd64 --network none -e PYTHONWARNINGS=ignore -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD:/port:ro" -w /port nki-tiny-llama python "$script"
