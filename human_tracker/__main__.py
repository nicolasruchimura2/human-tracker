"""``python -m human_tracker`` — o mesmo que ``python main.py``."""

import os
import sys

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

from .aplicacao import main  # noqa: E402

sys.exit(main())
