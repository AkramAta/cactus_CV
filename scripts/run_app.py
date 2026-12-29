"""Launch the Cactus CV desktop exercise selector & live assessment interface.

Usage:
    .venv\\Scripts\\python.exe scripts/run_app.py
    .venv\\Scripts\\python.exe scripts/run_app.py --camera 0
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cactus_cv.gui import launch_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Cactus CV Exercise Assessment GUI.")
    parser.add_argument("--camera", type=int, default=0, help="Default webcam index (default: 0)")
    args = parser.parse_args()
    launch_app(default_camera=args.camera)


if __name__ == "__main__":
    main()
