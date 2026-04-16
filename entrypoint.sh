#!/bin/bash
set -e

case "$1" in
  train)
    # ${@:2} skips the command word ("train") so only Hydra overrides are forwarded
    exec python scripts/train.py "${@:2}"
    ;;
  serve)
    exec uvicorn scripts.serve:app --host 0.0.0.0 --port 8000
    ;;
  *)
    exec python scripts/train.py training.epochs=1 common.device=cpu
    ;;
esac
