"""Build the pinned ScryNeuro bridge against the existing project virtualenv.

This bootstrap deliberately does not create or activate another environment.
It binds PyO3 to ``.venv/bin/python``, builds the ignored upstream checkout,
copies the resulting shared library into that checkout, and runs the local
Scryer compatibility probe.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
from typing import Any, Mapping


PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
MANIFEST_PATH = PACKAGE_DIR / "dependencies.toml"
DEFAULT_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
DEFAULT_SCRYNEURO_ROOT = REPO_ROOT / ".vendor" / "scryneuro"
DEFAULT_PROBE = PACKAGE_DIR / "prolog" / "scryneuro_probe.pl"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--scryneuro-root", type=Path, default=DEFAULT_SCRYNEURO_ROOT)
    parser.add_argument("--scryer-prolog", default="scryer-prolog")
    parser.add_argument("--skip-checkout", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--skip-probe", action="store_true")
    args = parser.parse_args(argv)

    manifest = load_manifest()
    python_info = inspect_python(args.python)
    check_scryer(args.scryer_prolog, manifest["scryer_prolog"])

    dependency = manifest["scryneuro"]
    if not args.skip_checkout:
        checkout_dependency(
            args.scryneuro_root,
            url=str(dependency["url"]),
            revision=str(dependency["revision"]),
        )
    verify_revision(args.scryneuro_root, str(dependency["revision"]))

    if not args.skip_build:
        build_scryneuro(args.scryneuro_root, args.python, python_info)
    library = built_library(args.scryneuro_root)
    if not library.exists():
        raise RuntimeError(f"ScryNeuro shared library not found: {library}")

    if not args.skip_probe:
        run_probe(
            scryer=args.scryer_prolog,
            python=args.python,
            scryneuro_root=args.scryneuro_root,
            python_info=python_info,
        )

    print(
        json.dumps(
            {
                "python": str(_absolute_path(args.python)),
                "python_version": python_info["version"],
                "libpython": python_info["library"],
                "scryer_prolog": args.scryer_prolog,
                "scryneuro_root": str(args.scryneuro_root.resolve()),
                "scryneuro_revision": dependency["revision"],
                "library": str(library.resolve()),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, dict[str, Any]]:
    """Load the tracked native dependency manifest."""

    with path.open("rb") as stream:
        manifest = tomllib.load(stream)
    for section in ("scryneuro", "scryer_prolog"):
        if section not in manifest or not isinstance(manifest[section], dict):
            raise RuntimeError(f"Missing dependency manifest section: {section}")
    return manifest


def inspect_python(python: Path) -> dict[str, Any]:
    """Return and validate shared-library information for the project Python."""

    # Do not call resolve(): venv interpreters are commonly symlinks to the
    # base Python, and following that link discards pyvenv.cfg discovery.
    python = _absolute_path(python)
    if not python.exists():
        raise RuntimeError(f"Project virtualenv Python not found: {python}")
    script = """
import json
import os
import sys
import sysconfig
library = os.path.join(
    str(sysconfig.get_config_var("LIBDIR")),
    str(sysconfig.get_config_var("LDLIBRARY")),
)
print(json.dumps({
    "executable": sys.executable,
    "version": ".".join(map(str, sys.version_info[:3])),
    "major_minor": ".".join(map(str, sys.version_info[:2])),
    "shared": bool(sysconfig.get_config_var("Py_ENABLE_SHARED")),
    "library": library,
    "purelib": sysconfig.get_path("purelib"),
}))
"""
    info = json.loads(subprocess.check_output([str(python), "-c", script], text=True))
    if info["major_minor"] != "3.14":
        raise RuntimeError(
            f"Neuro-symbolic bootstrap requires Python 3.14, got {info['version']}"
        )
    if not info["shared"] or not Path(info["library"]).exists():
        raise RuntimeError(
            "ScryNeuro requires a shared libpython; expected "
            f"{info['library']}"
        )
    return info


def check_scryer(executable: str, config: Mapping[str, Any]) -> str:
    """Verify that Scryer Prolog exists and can load its FFI library."""

    if shutil.which(executable) is None:
        raise RuntimeError(f"Scryer Prolog executable not found: {executable}")
    version = subprocess.check_output([executable, "--version"], text=True).strip()
    subprocess.check_call(
        [
            executable,
            "-g",
            f"use_module(library({config['required_library']})),halt",
        ]
    )
    print(
        f"Scryer Prolog: {version} "
        f"(tested baseline {config['tested_version']})"
    )
    return version


def checkout_dependency(path: Path, *, url: str, revision: str) -> None:
    """Clone or update the ignored dependency without overwriting local edits."""

    path = path.resolve()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["git", "clone", url, str(path)])
    if not (path / ".git").is_dir():
        raise RuntimeError(f"ScryNeuro checkout is not a Git repository: {path}")
    dirty = subprocess.check_output(
        ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    ).strip()
    if dirty:
        raise RuntimeError(
            "Refusing to change a ScryNeuro checkout with tracked local edits:\n"
            + dirty
        )
    subprocess.check_call(["git", "-C", str(path), "fetch", "origin", revision])
    subprocess.check_call(["git", "-C", str(path), "checkout", "--detach", revision])


def verify_revision(path: Path, expected: str) -> None:
    """Require the exact tracked ScryNeuro source revision."""

    actual = subprocess.check_output(
        ["git", "-C", str(path.resolve()), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if actual != expected:
        raise RuntimeError(f"Expected ScryNeuro {expected}, found {actual}")


def build_scryneuro(
    path: Path,
    python: Path,
    python_info: Mapping[str, Any],
) -> Path:
    """Compile ScryNeuro against the selected virtualenv interpreter."""

    environment = os.environ.copy()
    environment["PYO3_PYTHON"] = str(_absolute_path(python))
    environment["PYO3_USE_ABI3_FORWARD_COMPATIBILITY"] = "1"
    environment["VIRTUAL_ENV"] = str(_absolute_path(python).parents[1])
    environment["PATH"] = _prepend(
        environment.get("PATH"),
        str(_absolute_path(python).parent),
    )
    subprocess.check_call(
        ["cargo", "build", "--release"],
        cwd=path,
        env=environment,
    )
    source = path / "target" / "release" / _library_name()
    destination = path / _library_name()
    if not source.exists():
        raise RuntimeError(f"Cargo did not produce {source}")
    shutil.copy2(source, destination)
    if not Path(str(python_info["library"])).exists():
        raise RuntimeError(f"libpython disappeared during build: {python_info['library']}")
    return destination


def built_library(path: Path) -> Path:
    return path.resolve() / _library_name()


def runtime_environment(
    *,
    python: Path,
    scryneuro_root: Path,
    python_info: Mapping[str, Any],
) -> dict[str, str]:
    """Return an environment that embeds this repository's virtualenv."""

    environment = os.environ.copy()
    venv = _absolute_path(python).parents[1]
    environment["VIRTUAL_ENV"] = str(venv)
    environment["PATH"] = _prepend(environment.get("PATH"), str(venv / "bin"))
    environment["SCRYNEURO_HOME"] = str(scryneuro_root.resolve())
    environment["LD_LIBRARY_PATH"] = _join_paths(
        str(scryneuro_root.resolve()),
        str(Path(str(python_info["library"])).parent),
        environment.get("LD_LIBRARY_PATH"),
    )
    return environment


def run_probe(
    *,
    scryer: str,
    python: Path,
    scryneuro_root: Path,
    python_info: Mapping[str, Any],
) -> None:
    """Run the checked-in Prolog/Python compatibility probe."""

    if not DEFAULT_PROBE.exists():
        raise RuntimeError(f"ScryNeuro compatibility probe not found: {DEFAULT_PROBE}")
    subprocess.check_call(
        [scryer, str(DEFAULT_PROBE)],
        cwd=REPO_ROOT,
        env=runtime_environment(
            python=python,
            scryneuro_root=scryneuro_root,
            python_info=python_info,
        ),
    )


def _library_name() -> str:
    if sys.platform == "darwin":
        return "libscryneuro.dylib"
    if sys.platform.startswith("linux"):
        return "libscryneuro.so"
    raise RuntimeError(f"Unsupported ScryNeuro platform: {sys.platform}")


def _prepend(existing: str | None, value: str) -> str:
    return os.pathsep.join(part for part in (value, existing) if part)


def _join_paths(*values: str | None) -> str:
    return os.pathsep.join(value for value in values if value)


def _absolute_path(path: Path) -> Path:
    """Make a path absolute without dereferencing virtualenv symlinks."""

    return path.expanduser().absolute()


if __name__ == "__main__":
    raise SystemExit(main())
