#!/bin/bash
set -e

case "$1" in
  train)
    exec python scripts/train.py "${@:1}"
    ;;
  serve)
    exec uvicorn scripts.serve:app --host 0.0.0.0 --port 8000
    ;;
  *)
    exec python scripts/train.py training.epochs=1
    ;;
esac
