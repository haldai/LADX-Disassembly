"""Process-isolated desktop viewer for neuro-symbolic Zelda sessions."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
from PIL import Image


class ViewerProcess:
    """Manage a nonblocking viewer subprocess without sharing GUI state."""

    def __init__(self, *, title: str = "Zelda neuro-symbolic environment") -> None:
        self.title = title
        self._directory: tempfile.TemporaryDirectory[str] | None = None
        self._image_path: Path | None = None
        self._process: subprocess.Popen[bytes] | None = None

    def show(self, image: np.ndarray) -> dict[str, Any]:
        """Start or update the viewer and return its current status."""

        if self._process is not None and self._process.poll() is not None:
            self._discard_finished()
        if self._process is None:
            self._directory = tempfile.TemporaryDirectory(prefix="zelda-logic-viewer-")
            self._image_path = Path(self._directory.name) / "frame.png"
            write_png_atomic(image, self._image_path)
            self._process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "neurosymbolic.viewer",
                    "--image",
                    str(self._image_path),
                    "--title",
                    self.title,
                ],
                cwd=Path(__file__).resolve().parents[1],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        else:
            assert self._image_path is not None
            write_png_atomic(image, self._image_path)
        return self.status()

    def status(self) -> dict[str, Any]:
        process = self._process
        running = process is not None and process.poll() is None
        return {
            "running": running,
            "pid": process.pid if running else None,
            "returncode": None if process is None or running else process.returncode,
            "image_path": str(self._image_path) if self._image_path else None,
        }

    def close(self, timeout: float = 3.0) -> dict[str, Any]:
        """Terminate only the viewer and release its temporary image."""

        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=timeout)
        status = self.status()
        self._discard_finished()
        return status

    def _discard_finished(self) -> None:
        self._process = None
        self._image_path = None
        if self._directory is not None:
            self._directory.cleanup()
            self._directory = None


def write_png_atomic(image: np.ndarray, path: Path) -> Path:
    """Write one RGB frame without exposing a partially written file."""

    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError(f"Expected RGB/RGBA image, got shape {array.shape}")
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    Image.fromarray(array[:, :, :3], "RGB").save(temporary, format="PNG")
    os.replace(temporary, path)
    return path


class _TkFrameViewer:
    def __init__(self, image_path: Path, title: str, poll_ms: int) -> None:
        import tkinter as tk
        from PIL import ImageTk

        self._tk = tk
        self._image_tk = ImageTk
        self.image_path = image_path
        self.poll_ms = poll_ms
        self.last_mtime_ns = -1
        self.photo = None
        self.root = tk.Tk()
        self.root.title(title)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.label = tk.Label(self.root, bg="black")
        self.label.pack(fill="both", expand=True)

    def run(self) -> None:
        self.root.after(0, self._poll)
        self.root.mainloop()

    def close(self) -> None:
        try:
            self.root.destroy()
        except self._tk.TclError:
            pass

    def _poll(self) -> None:
        try:
            stat = self.image_path.stat()
            if stat.st_mtime_ns != self.last_mtime_ns:
                with Image.open(self.image_path) as source:
                    image = source.convert("RGB")
                    self.photo = self._image_tk.PhotoImage(image)
                self.label.configure(image=self.photo)
                self.last_mtime_ns = stat.st_mtime_ns
        except (FileNotFoundError, OSError):
            pass
        try:
            self.root.after(self.poll_ms, self._poll)
        except self._tk.TclError:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--title", default="Zelda neuro-symbolic environment")
    parser.add_argument("--poll-ms", type=int, default=100)
    args = parser.parse_args(argv)
    if args.poll_ms <= 0:
        parser.error("--poll-ms must be positive")
    _TkFrameViewer(args.image.resolve(), args.title, args.poll_ms).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
