"""Ponto de entrada: ``python main.py --help`` (equivalente a ``python -m human_tracker``)."""

from __future__ import annotations

import os

# Silencia os registos internos do MediaPipe/TensorFlow/OpenCV antes de serem importados.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import sys  # noqa: E402

from human_tracker.aplicacao import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
