"""Install DreamerV3 training dependencies into the project virtualenv."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess


UPSTREAM_URL = "https://github.com/danijar/dreamerv3.git"
UPSTREAM_REVISION = "e3f02248693a79dc8b0ebd62c93683888ddaccfe"
PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=REPO_ROOT / ".venv" / "bin" / "python")
    parser.add_argument("--dreamer-root", type=Path, default=REPO_ROOT / ".vendor" / "dreamerv3")
    args = parser.parse_args()

    if not args.python.exists():
        raise RuntimeError(f"Project virtualenv Python not found: {args.python}")
    version = subprocess.check_output(
        [str(args.python), "-c", "import sys; print('.'.join(map(str, sys.version_info[:2])))"],
        text=True,
    ).strip()
    if version != "3.14":
        raise RuntimeError(f"Bootstrap requires Python 3.14, got {version}")
    _checkout(args.dreamer_root)
    subprocess.check_call(
        [str(args.python), "-m", "pip", "install", "-r", str(PACKAGE_DIR / "requirements.txt")]
    )
    subprocess.check_call([str(args.python), "-m", "pip", "install", "-e", str(REPO_ROOT)])
    print(f"Ready: {args.python}")


def _checkout(path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["git", "clone", UPSTREAM_URL, str(path)])
    subprocess.check_call(["git", "-C", str(path), "fetch", "origin", UPSTREAM_REVISION])
    subprocess.check_call(["git", "-C", str(path), "checkout", "--detach", UPSTREAM_REVISION])


if __name__ == "__main__":
    main()
