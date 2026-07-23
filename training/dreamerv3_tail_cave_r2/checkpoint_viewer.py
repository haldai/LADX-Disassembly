"""Visualize a DreamerV3 checkpoint playing the Tail Cave room 2 task.

The Tk viewer runs in a spawned process while checkpoint inference and emulator
stepping stay in the main process. This avoids blocking policy execution on UI
rendering and avoids forking a process after JAX has initialized an accelerator.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from dataclasses import field
import json
import multiprocessing
from pathlib import Path
import queue
import sys
import time
import traceback
from typing import Any, Mapping

import numpy as np

from training.dreamerv3_tail_cave_r2.accelerator import (
    add_accelerator_arguments,
    configure_accelerator,
    validate_accelerator,
)
from training.dreamerv3_tail_cave_r2.adapter import ZeldaEmbodiedEnv
from training.dreamerv3_tail_cave_r2.compat import apply as apply_compatibility
from training.dreamerv3_tail_cave_r2.evaluate import (
    _input_mode_from_metadata,
    _latest_checkpoint,
)
from training.dreamerv3_tail_cave_r2.launcher import (
    REPO_ROOT,
    UPSTREAM_REVISION,
    _verify_upstream,
)
from training.dreamerv3_tail_cave_r2.prefill import RandomPrefillAgent
from zelda_env.observations import observation_config_for_mode
from zelda_env.paths import (
    DEFAULT_ROM_PATH,
    DEFAULT_SYMBOL_PATH,
    DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH,
)
from zelda_env.tasks import TAIL_CAVE_ROOM2_ACTIONS


ROOM_COLUMNS = 16
ROOM_ROWS = 8
ROOM_CELL_SIZE = 30
QUEUE_POLL_MS = 16
DEFAULT_STEP_DELAY_MS = 67


@dataclass
class PlaybackStats:
    """Cumulative and current-episode metrics shown by the viewer."""

    episodes_started: int = 0
    episodes_completed: int = 0
    successes: int = 0
    episode_steps: int = 0
    episode_return: float = 0.0
    total_steps: int = 0
    reward_history: deque[float] = field(
        default_factory=lambda: deque(maxlen=5000), repr=False
    )

    def observe(self, transition: Mapping[str, Any]) -> None:
        if bool(transition.get("is_first", False)):
            self.episodes_started += 1
            self.episode_steps = 0
            self.episode_return = 0.0
            return
        self.episode_steps += 1
        self.total_steps += 1
        reward = float(transition.get("reward", 0.0))
        self.episode_return += reward
        self.reward_history.append(reward)
        if bool(transition.get("is_last", False)):
            self.episodes_completed += 1
            self.successes += int(bool(transition.get("log/success", False)))

    @property
    def success_rate(self) -> float:
        return self.successes / self.episodes_completed if self.episodes_completed else 0.0

    def as_dict(self) -> dict[str, int | float]:
        return {
            "episodes_started": self.episodes_started,
            "episodes_completed": self.episodes_completed,
            "successes": self.successes,
            "success_rate": self.success_rate,
            "episode_steps": self.episode_steps,
            "episode_return": self.episode_return,
            "total_steps": self.total_steps,
        }

    def reward_distribution(self, bins: int = 20) -> dict[str, Any]:
        """Return bounded-history reward statistics and histogram bins."""

        values = np.asarray(self.reward_history, dtype=np.float64)
        if not values.size:
            return {
                "window_size": self.reward_history.maxlen,
                "count": 0,
                "mean": 0.0,
                "std": 0.0,
                "minimum": 0.0,
                "maximum": 0.0,
                "negative_count": 0,
                "zero_count": 0,
                "positive_count": 0,
                "bin_edges": [],
                "bin_counts": [],
            }
        minimum, maximum = float(values.min()), float(values.max())
        if minimum == maximum:
            margin = max(0.001, abs(minimum) * 0.05)
            histogram_range = (minimum - margin, maximum + margin)
        else:
            histogram_range = (minimum, maximum)
        counts, edges = np.histogram(values, bins=bins, range=histogram_range)
        return {
            "window_size": self.reward_history.maxlen,
            "count": int(values.size),
            "mean": float(values.mean()),
            "std": float(values.std()),
            "minimum": minimum,
            "maximum": maximum,
            "negative_count": int(np.count_nonzero(values < 0)),
            "zero_count": int(np.count_nonzero(values == 0)),
            "positive_count": int(np.count_nonzero(values > 0)),
            "bin_edges": edges.tolist(),
            "bin_counts": counts.tolist(),
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Dreamer run containing config.yaml")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint directory; defaults to ckpt/latest")
    parser.add_argument("--episodes", type=int, default=0, help="Stop after N episodes; 0 plays continuously")
    add_accelerator_arguments(parser)
    parser.add_argument("--input-mode", choices=("pixels", "semantic", "hybrid"))
    parser.add_argument("--dreamer-root", type=Path, default=REPO_ROOT / ".vendor" / "dreamerv3")
    parser.add_argument("--rom-path", type=Path, default=DEFAULT_ROM_PATH)
    parser.add_argument("--sym-path", type=Path, default=DEFAULT_SYMBOL_PATH)
    parser.add_argument(
        "--state-path",
        type=Path,
        default=DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH,
    )
    parser.add_argument(
        "--step-delay-ms",
        type=int,
        default=DEFAULT_STEP_DELAY_MS,
        help="Minimum wall-clock delay between agent steps",
    )
    parser.add_argument("--start-paused", action="store_true")
    parser.add_argument(
        "--close-on-finish",
        action="store_true",
        help="Close automatically after --episodes is reached (useful for smoke tests)",
    )
    parser.add_argument("--image-scale", type=int, default=4)
    args = parser.parse_args(argv)
    if args.episodes < 0:
        parser.error("--episodes must be non-negative")
    if args.step_delay_ms < 0:
        parser.error("--step-delay-ms must be non-negative")
    if args.image_scale <= 0:
        parser.error("--image-scale must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    context = multiprocessing.get_context("spawn")
    updates = context.Queue(maxsize=2)
    controls = context.Queue()
    stop_event = context.Event()
    viewer = context.Process(
        target=_run_viewer,
        args=(
            updates,
            controls,
            stop_event,
            args.image_scale,
            args.step_delay_ms,
            args.start_paused,
        ),
        daemon=True,
    )
    viewer.start()
    _send_latest(updates, {
        "kind": "loading",
        "message": "Loading Dreamer configuration and checkpoint…",
        "run_dir": str(args.run_dir),
    })
    try:
        _run_checkpoint(args, updates, controls, stop_event, viewer)
    except KeyboardInterrupt:
        pass
    except Exception:
        error = traceback.format_exc()
        _send_latest(updates, {"kind": "error", "error": error})
        print(error, file=sys.stderr)
        while viewer.is_alive() and not stop_event.wait(0.1):
            pass
        return 1
    finally:
        stop_event.set()
        viewer.join(timeout=2.0)
        if viewer.is_alive():
            viewer.terminate()
            viewer.join(timeout=1.0)
    return 0


def _run_checkpoint(args, updates, controls, stop_event, viewer) -> None:
    configure_accelerator(args.accelerator, args.device)
    dreamer_root = args.dreamer_root.resolve()
    _verify_upstream(dreamer_root)
    sys.path.insert(0, str(dreamer_root))
    apply_compatibility()
    accelerator_runtime = validate_accelerator(args.accelerator, args.device)

    import elements
    import embodied
    from dreamerv3 import main as dreamer_main

    config = elements.Config.load(args.run_dir / "config.yaml")
    config = elements.Config({
        **config.flat,
        "jax.platform": accelerator_runtime.resolved,
        "jax.profiler": False,
    })
    input_mode = args.input_mode or _input_mode_from_metadata(args.run_dir)
    observation_config = observation_config_for_mode(input_mode)

    def make_env(dreamer_config, index, **overrides):
        del overrides
        adapter = ZeldaEmbodiedEnv(
            rom_path=args.rom_path,
            sym_path=args.sym_path,
            initial_state_path=args.state_path,
            seed=int(dreamer_config.seed) + index * 100_000,
            observation_config=observation_config,
        )
        return dreamer_main.wrap_env(adapter, dreamer_config)

    dreamer_main.make_env = make_env
    _send_latest(updates, {
        "kind": "loading",
        "message": "Building the Dreamer agent…",
        "run_dir": str(args.run_dir),
    })
    agent = RandomPrefillAgent(
        dreamer_main.make_agent(config),
        steps=5000,
        action_count=len(TAIL_CAVE_ROOM2_ACTIONS),
        seed=int(config.seed),
    )
    checkpoint = args.checkpoint or _latest_checkpoint(args.run_dir)
    _send_latest(updates, {
        "kind": "loading",
        "message": f"Restoring checkpoint {checkpoint}…",
        "run_dir": str(args.run_dir),
    })
    checkpointer = elements.Checkpoint()
    checkpointer.agent = agent
    checkpointer.load(checkpoint, keys=["agent"])

    env = make_env(config, 0)
    driver = embodied.Driver([lambda: env], parallel=False)
    stats = PlaybackStats()
    runtime = {
        "run_dir": str(args.run_dir.resolve()),
        "checkpoint": str(Path(checkpoint).resolve()),
        "dreamerv3_revision": UPSTREAM_REVISION,
        "input_mode": input_mode,
        "accelerator": accelerator_runtime.as_dict(),
        "seed": int(config.seed),
        "action_count": len(TAIL_CAVE_ROOM2_ACTIONS),
    }

    def record(transition, worker):
        del worker
        stats.observe(transition)
        info = env.info or {}
        image = np.asarray(env.render(), dtype=np.uint8)
        frame = _build_frame(transition, info, image, stats, runtime)
        _send_latest(updates, frame)

    driver.on_step(record)
    driver.reset(agent.init_policy)
    policy = lambda *policy_args: agent.policy(*policy_args, mode="eval")
    paused = bool(args.start_paused)
    step_once = False
    delay_ms = int(args.step_delay_ms)

    try:
        while viewer.is_alive() and not stop_event.is_set():
            for command in _drain_queue(controls):
                name = command.get("command")
                if name == "pause":
                    paused = bool(command.get("value"))
                elif name == "step":
                    step_once = True
                elif name == "reset":
                    driver.acts["reset"] = np.ones(driver.length, bool)
                    step_once = True
                elif name == "delay_ms":
                    delay_ms = max(0, int(command.get("value", delay_ms)))
                elif name == "quit":
                    stop_event.set()

            if args.episodes and stats.episodes_completed >= args.episodes:
                _send_latest(updates, {
                    "kind": "complete",
                    "message": f"Completed {stats.episodes_completed} episodes.",
                    "stats": stats.as_dict(),
                })
                if args.close_on_finish:
                    stop_event.set()
                    break
                while viewer.is_alive() and not stop_event.wait(0.05):
                    for command in _drain_queue(controls):
                        if command.get("command") == "quit":
                            stop_event.set()
                break
            if paused and not step_once:
                time.sleep(0.02)
                continue

            started = time.monotonic()
            driver(policy, steps=1)
            step_once = False
            remaining = delay_ms / 1000.0 - (time.monotonic() - started)
            if remaining > 0:
                stop_event.wait(remaining)
    finally:
        driver.close()


def _build_frame(
    transition: Mapping[str, Any],
    info: Mapping[str, Any],
    image: np.ndarray,
    stats: PlaybackStats,
    runtime: Mapping[str, Any],
) -> dict[str, Any]:
    applied = info.get("events", {}).get("action")
    selected = _scalar(transition.get("action"))
    return {
        "kind": "frame",
        "image": image,
        "runtime": dict(runtime),
        "stats": stats.as_dict(),
        "action": {
            "applied_index": applied,
            "applied_name": _action_name(applied),
            "selected_index": selected,
            "selected_name": _action_name(selected),
        },
        "reward": float(transition.get("reward", 0.0)),
        "outcome_tag": _outcome_tag(transition, info),
        "reward_distribution": stats.reward_distribution(),
        "reward_terms": dict(info.get("reward_terms", {})),
        "task": dict(info.get("task", {})),
        "state": info.get("state", {}),
        "info": dict(info),
        "transition": _summarize_value(transition),
    }


def _action_name(value: Any) -> str:
    index = _scalar(value)
    if isinstance(index, int) and 0 <= index < len(TAIL_CAVE_ROOM2_ACTIONS):
        return TAIL_CAVE_ROOM2_ACTIONS[index].name
    return "RESET" if index is None else "UNKNOWN"


def _outcome_tag(
    transition: Mapping[str, Any], info: Mapping[str, Any]
) -> dict[str, str]:
    task = info.get("task", {})
    if bool(task.get("success", False)):
        return {"label": "SUCCESS", "kind": "success"}
    if bool(transition.get("is_last", False)):
        outcome = str(task.get("outcome") or "terminal failure").replace("_", " ")
        return {"label": f"FAIL · {outcome.upper()}", "kind": "fail"}
    return {"label": "RUNNING", "kind": "running"}


def _scalar(value: Any) -> Any:
    if value is None:
        return None
    array = np.asarray(value)
    return array.item() if array.size == 1 else value


def _summarize_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _summarize_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_summarize_value(item) for item in value]
    try:
        array = np.asarray(value)
    except Exception:
        return repr(value)
    if array.shape == ():
        return _json_scalar(array.item())
    summary: dict[str, Any] = {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
    }
    if array.size:
        if np.issubdtype(array.dtype, np.number):
            summary.update(
                minimum=_json_scalar(array.min().item()),
                maximum=_json_scalar(array.max().item()),
            )
        if array.size <= 256 and array.ndim <= 2:
            summary["values"] = array.tolist()
    return summary


def _json_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return repr(value)
    return value


def _send_latest(target_queue, value: Any) -> None:
    try:
        target_queue.put_nowait(value)
        return
    except queue.Full:
        pass
    try:
        target_queue.get_nowait()
    except queue.Empty:
        pass
    try:
        target_queue.put_nowait(value)
    except queue.Full:
        pass


def _drain_queue(source_queue) -> list[Any]:
    values = []
    while True:
        try:
            values.append(source_queue.get_nowait())
        except queue.Empty:
            return values


def _run_viewer(
    updates,
    controls,
    stop_event,
    image_scale: int,
    step_delay_ms: int,
    start_paused: bool,
) -> None:
    app = CheckpointViewerApp(
        updates, controls, stop_event, image_scale, step_delay_ms, start_paused
    )
    app.run()


class CheckpointViewerApp:
    """Tk dashboard for live checkpoint playback."""

    def __init__(
        self,
        updates,
        controls,
        stop_event,
        image_scale: int,
        step_delay_ms: int,
        start_paused: bool,
    ) -> None:
        import tkinter as tk
        from tkinter import scrolledtext, ttk

        self.tk = tk
        self.ttk = ttk
        self.updates = updates
        self.controls = controls
        self.stop_event = stop_event
        self.image_scale = image_scale
        self.paused = start_paused
        self.closed = False
        self.photo = None

        self.root = tk.Tk()
        self.root.title("DreamerV3 Zelda checkpoint viewer")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        header = ttk.Frame(self.root, padding=6)
        header.pack(fill="x")
        self.status_var = tk.StringVar(value="Starting viewer…")
        ttk.Label(header, textvariable=self.status_var, font=("TkDefaultFont", 11, "bold")).pack(side="left")
        self.reward_var = tk.StringVar(value="reward  +0.0000")
        self.reward_label = tk.Label(
            header,
            textvariable=self.reward_var,
            bg="#455a64",
            fg="white",
            padx=10,
            pady=4,
            font=("TkDefaultFont", 11, "bold"),
        )
        self.reward_label.pack(side="left", padx=(12, 4))
        self.outcome_var = tk.StringVar(value="LOADING")
        self.outcome_label = tk.Label(
            header,
            textvariable=self.outcome_var,
            bg="#6d4c41",
            fg="white",
            padx=10,
            pady=4,
            font=("TkDefaultFont", 11, "bold"),
        )
        self.outcome_label.pack(side="left", padx=4)
        self.last_outcome_var = tk.StringVar(value="LAST: —")
        self.last_outcome_label = tk.Label(
            header,
            textvariable=self.last_outcome_var,
            bg="#616161",
            fg="white",
            padx=10,
            pady=4,
            font=("TkDefaultFont", 10, "bold"),
        )
        self.last_outcome_label.pack(side="left", padx=4)
        self.pause_button = ttk.Button(header, text=self._pause_text(), command=self._toggle_pause)
        self.pause_button.pack(side="right", padx=3)
        ttk.Button(header, text="Step", command=self._step).pack(side="right", padx=3)
        ttk.Button(header, text="Reset episode", command=self._reset).pack(side="right", padx=3)

        delay_frame = ttk.Frame(self.root, padding=(6, 0, 6, 4))
        delay_frame.pack(fill="x")
        ttk.Label(delay_frame, text="Step delay (ms)").pack(side="left")
        self.delay = tk.IntVar(value=step_delay_ms)
        scale = ttk.Scale(delay_frame, from_=0, to=1000, variable=self.delay, command=self._delay_changed)
        scale.pack(side="left", fill="x", expand=True, padx=6)
        self.delay_label = ttk.Label(delay_frame, text=str(self.delay.get()), width=5)
        self.delay_label.pack(side="left")

        body = ttk.Panedwindow(self.root, orient="horizontal")
        body.pack(fill="both", expand=True)
        image_frame = ttk.LabelFrame(body, text="Live emulator image", padding=6)
        self.image_label = ttk.Label(image_frame, text="Waiting for first frame…", anchor="center")
        self.image_label.pack(fill="both", expand=True)
        body.add(image_frame, weight=2)

        notebook = ttk.Notebook(body)
        body.add(notebook, weight=3)
        self.overview = scrolledtext.ScrolledText(notebook, width=72, height=38, font=("TkFixedFont", 10))
        self.room_panel = RoomMapPanel(notebook, tk, ttk, scrolledtext)
        self.sprite_panel = SpriteMapPanel(notebook, tk, ttk, scrolledtext)
        self.reward_panel = RewardHistogramPanel(notebook, tk, ttk)
        self.info_text = scrolledtext.ScrolledText(notebook, width=80, height=38, font=("TkFixedFont", 9))
        self.transition_text = scrolledtext.ScrolledText(notebook, width=80, height=38, font=("TkFixedFont", 9))
        notebook.add(self.overview, text="Overview")
        notebook.add(self.room_panel.frame, text="Room objects")
        notebook.add(self.sprite_panel.frame, text="Sprites")
        notebook.add(self.reward_panel.frame, text="Reward histogram")
        notebook.add(self.info_text, text="Full info JSON")
        notebook.add(self.transition_text, text="Policy transition")

    def run(self) -> None:
        self.root.after(0, self._poll)
        self.root.mainloop()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self.controls.put_nowait({"command": "quit"})
        except queue.Full:
            pass
        self.stop_event.set()
        try:
            self.root.destroy()
        except self.tk.TclError:
            pass

    def _toggle_pause(self) -> None:
        self.paused = not self.paused
        self.pause_button.configure(text=self._pause_text())
        self.controls.put_nowait({"command": "pause", "value": self.paused})

    def _pause_text(self) -> str:
        return "Resume" if self.paused else "Pause"

    def _step(self) -> None:
        if not self.paused:
            self.paused = True
            self.pause_button.configure(text=self._pause_text())
            self.controls.put_nowait({"command": "pause", "value": True})
        self.controls.put_nowait({"command": "step"})

    def _reset(self) -> None:
        self.controls.put_nowait({"command": "reset"})

    def _delay_changed(self, _value: str) -> None:
        value = int(self.delay.get())
        self.delay_label.configure(text=str(value))
        self.controls.put_nowait({"command": "delay_ms", "value": value})

    def _poll(self) -> None:
        if self.closed:
            return
        latest = None
        for latest in _drain_queue(self.updates):
            pass
        if latest is not None:
            self._update(latest)
        if self.stop_event.is_set():
            self.close()
            return
        self.root.after(QUEUE_POLL_MS, self._poll)

    def _update(self, payload: Mapping[str, Any]) -> None:
        kind = payload.get("kind")
        if kind == "loading":
            self.status_var.set(str(payload.get("message", "Loading…")))
            return
        if kind == "error":
            self.status_var.set("Checkpoint playback failed")
            _replace_text(self.info_text, str(payload.get("error", "Unknown error")))
            return
        if kind == "complete":
            self.status_var.set(str(payload.get("message", "Playback complete")))
            return
        if kind != "frame":
            return

        self._update_image(np.asarray(payload["image"], dtype=np.uint8))
        stats = payload.get("stats", {})
        task = payload.get("task", {})
        action = payload.get("action", {})
        outcome = task.get("outcome", "running")
        reward = float(payload.get("reward", 0.0))
        tag = payload.get("outcome_tag", {"label": "RUNNING", "kind": "running"})
        self.reward_var.set(f"reward {reward:+.4f}")
        self.reward_label.configure(bg=_reward_color(reward))
        self.outcome_var.set(str(tag.get("label", "RUNNING")))
        tag_kind = str(tag.get("kind", "running"))
        self.outcome_label.configure(bg=_outcome_color(tag_kind))
        if tag_kind in ("success", "fail"):
            self.last_outcome_var.set(f"LAST: {tag.get('label', 'UNKNOWN')}")
            self.last_outcome_label.configure(bg=_outcome_color(tag_kind))
        self.status_var.set(
            f"Episode {stats.get('episodes_started', 0)} · step {stats.get('episode_steps', 0)} "
            f"· {outcome} · success {stats.get('success_rate', 0.0):.1%}"
        )
        _replace_text(self.overview, _overview_text(payload))
        state = payload.get("state", {})
        map_state = state.get("map", {}) if isinstance(state, Mapping) else {}
        room = map_state.get("room", {}) if isinstance(map_state, Mapping) else {}
        sprites = state.get("sprites", {}) if isinstance(state, Mapping) else {}
        self.room_panel.update(room.get("objects_runtime", []), map_state.get("object_summary", []))
        self.sprite_panel.update(sprites.get("active", []), sprites.get("player", {}))
        self.reward_panel.update(payload.get("reward_distribution", {}), reward)
        _replace_text(self.info_text, json.dumps(_jsonable(payload.get("info", {})), indent=2, ensure_ascii=False))
        policy = {
            "action": action,
            "transition": payload.get("transition", {}),
            "input_mode": payload.get("runtime", {}).get("input_mode"),
        }
        _replace_text(self.transition_text, json.dumps(_jsonable(policy), indent=2, ensure_ascii=False))

    def _update_image(self, array: np.ndarray) -> None:
        from PIL import Image, ImageTk

        image = Image.fromarray(array, mode="RGB")
        size = (image.width * self.image_scale, image.height * self.image_scale)
        image = image.resize(size, Image.Resampling.NEAREST)
        self.photo = ImageTk.PhotoImage(image)
        self.image_label.configure(image=self.photo, text="")


class RoomMapPanel:
    def __init__(self, parent, tk, ttk, scrolledtext) -> None:
        self.frame = ttk.Frame(parent)
        width, height = ROOM_COLUMNS * ROOM_CELL_SIZE, ROOM_ROWS * ROOM_CELL_SIZE
        self.canvas = tk.Canvas(self.frame, width=width, height=height, bg="white", highlightthickness=0)
        self.canvas.pack(fill="x")
        self.summary = scrolledtext.ScrolledText(self.frame, width=70, height=12, font=("TkFixedFont", 9))
        self.summary.pack(fill="both", expand=True)
        self.rectangles = []
        self.labels = []
        for row in range(ROOM_ROWS):
            for column in range(ROOM_COLUMNS):
                x0, y0 = column * ROOM_CELL_SIZE, row * ROOM_CELL_SIZE
                self.rectangles.append(self.canvas.create_rectangle(
                    x0, y0, x0 + ROOM_CELL_SIZE, y0 + ROOM_CELL_SIZE,
                    fill="white", outline="#555555",
                ))
                self.labels.append(self.canvas.create_text(
                    x0 + ROOM_CELL_SIZE // 2, y0 + ROOM_CELL_SIZE // 2,
                    text="", font=("TkFixedFont", 8),
                ))

    def update(self, tiles: Any, summary: Any) -> None:
        tiles = tiles if isinstance(tiles, (list, tuple)) else []
        for offset in range(ROOM_COLUMNS * ROOM_ROWS):
            tile = int(tiles[offset]) if offset < len(tiles) else 0xFF
            color = _tile_color(tile)
            self.canvas.itemconfigure(self.rectangles[offset], fill=color)
            self.canvas.itemconfigure(
                self.labels[offset], text=f"{tile:02X}", fill=_contrast_color(color)
            )
        lines = [
            f"{entry.get('hex', '??')}  {entry.get('name', 'UNKNOWN')}  count={entry.get('count', 0)}"
            for entry in summary if isinstance(entry, Mapping)
        ]
        _replace_text(self.summary, "\n".join(lines) or "No object summary")


class SpriteMapPanel:
    def __init__(self, parent, tk, ttk, scrolledtext) -> None:
        self.frame = ttk.Frame(parent)
        width, height = ROOM_COLUMNS * ROOM_CELL_SIZE, ROOM_ROWS * ROOM_CELL_SIZE
        self.canvas = tk.Canvas(self.frame, width=width, height=height, bg="#f8f8f8", highlightthickness=0)
        self.canvas.pack(fill="x")
        for row in range(ROOM_ROWS):
            for column in range(ROOM_COLUMNS):
                x0, y0 = column * ROOM_CELL_SIZE, row * ROOM_CELL_SIZE
                self.canvas.create_rectangle(
                    x0, y0, x0 + ROOM_CELL_SIZE, y0 + ROOM_CELL_SIZE,
                    fill="#f8f8f8", outline="#777777",
                )
        self.summary = scrolledtext.ScrolledText(self.frame, width=70, height=12, font=("TkFixedFont", 9))
        self.summary.pack(fill="both", expand=True)

    def update(self, entities: Any, player: Any) -> None:
        self.canvas.delete("entity")
        entities = entities if isinstance(entities, (list, tuple)) else []
        player = player if isinstance(player, Mapping) else {}
        self._draw_marker(player.get("x"), player.get("y"), "LINK", "#238b23")
        lines = []
        for entity in entities:
            if not isinstance(entity, Mapping) or not entity.get("enabled", False):
                continue
            slot = int(entity.get("slot", 0))
            entity_type = int(entity.get("type", 0))
            self._draw_marker(
                entity.get("x"), entity.get("y"), f"{slot:X}:{entity_type:02X}",
                _sprite_color(entity_type),
            )
            lines.append(
                f"{slot:02X}  {entity_type:02X} {entity.get('type_name') or 'UNKNOWN'} "
                f"category={entity.get('category')} status={entity.get('status_name') or entity.get('status')} "
                f"pos=({entity.get('x')},{entity.get('y')},{entity.get('z')}) health={entity.get('health')}"
            )
        _replace_text(self.summary, "\n".join(lines) or "No active entities")

    def _draw_marker(self, x: Any, y: Any, label: str, color: str) -> None:
        column = max(0, min(ROOM_COLUMNS - 1, int(x or 0) // 16))
        row = max(0, min(ROOM_ROWS - 1, int(y or 0) // 16))
        x0, y0 = column * ROOM_CELL_SIZE, row * ROOM_CELL_SIZE
        self.canvas.create_oval(
            x0 + 3, y0 + 3, x0 + ROOM_CELL_SIZE - 3, y0 + ROOM_CELL_SIZE - 3,
            fill=color, outline="white", tags=("entity",),
        )
        self.canvas.create_text(
            x0 + ROOM_CELL_SIZE // 2, y0 + ROOM_CELL_SIZE // 2,
            text=label, fill=_contrast_color(color), font=("TkFixedFont", 7), tags=("entity",),
        )


class RewardHistogramPanel:
    """Dependency-free Tk histogram for recent transition rewards."""

    def __init__(self, parent, tk, ttk) -> None:
        self.tk = tk
        self.frame = ttk.Frame(parent, padding=8)
        self.current_var = tk.StringVar(value="Current reward: +0.0000")
        ttk.Label(
            self.frame,
            textvariable=self.current_var,
            font=("TkDefaultFont", 12, "bold"),
        ).pack(anchor="w", pady=(0, 4))
        self.stats_var = tk.StringVar(value="No reward samples yet")
        ttk.Label(
            self.frame,
            textvariable=self.stats_var,
            font=("TkFixedFont", 10),
            justify="left",
        ).pack(anchor="w", pady=(0, 8))
        self.canvas = tk.Canvas(
            self.frame,
            width=720,
            height=380,
            bg="#fafafa",
            highlightthickness=1,
            highlightbackground="#cccccc",
        )
        self.canvas.pack(fill="both", expand=True)

    def update(self, distribution: Any, current_reward: float) -> None:
        distribution = distribution if isinstance(distribution, Mapping) else {}
        count = int(distribution.get("count", 0))
        negative = int(distribution.get("negative_count", 0))
        zero = int(distribution.get("zero_count", 0))
        positive = int(distribution.get("positive_count", 0))
        self.current_var.set(f"Current reward: {current_reward:+.6f}")
        if count:
            self.stats_var.set(
                f"samples={count}/{distribution.get('window_size', count)}  "
                f"mean={distribution.get('mean', 0.0):+.6f}  "
                f"std={distribution.get('std', 0.0):.6f}  "
                f"range=[{distribution.get('minimum', 0.0):+.6f}, "
                f"{distribution.get('maximum', 0.0):+.6f}]\n"
                f"negative={negative} ({negative / count:.1%})  "
                f"zero={zero} ({zero / count:.1%})  "
                f"positive={positive} ({positive / count:.1%})"
            )
        else:
            self.stats_var.set("No reward samples yet")
        self._draw(distribution)

    def _draw(self, distribution: Mapping[str, Any]) -> None:
        self.canvas.delete("all")
        edges = distribution.get("bin_edges", [])
        counts = distribution.get("bin_counts", [])
        if not edges or not counts:
            self.canvas.create_text(
                360, 190, text="Histogram appears after the first environment step", fill="#777777"
            )
            return

        self.canvas.update_idletasks()
        width = max(320, self.canvas.winfo_width())
        height = max(240, self.canvas.winfo_height())
        left, right, top, bottom = 70, 20, 25, 55
        plot_width = width - left - right
        plot_height = height - top - bottom
        maximum_count = max(1, max(int(value) for value in counts))
        bar_width = plot_width / len(counts)

        self.canvas.create_line(left, top, left, top + plot_height, fill="#444444")
        self.canvas.create_line(
            left, top + plot_height, left + plot_width, top + plot_height, fill="#444444"
        )
        for index, count in enumerate(counts):
            midpoint = (float(edges[index]) + float(edges[index + 1])) / 2
            x0 = left + index * bar_width + 1
            x1 = left + (index + 1) * bar_width - 1
            bar_height = plot_height * int(count) / maximum_count
            y0 = top + plot_height - bar_height
            color = "#d9534f" if midpoint < 0 else "#4caf50" if midpoint > 0 else "#9e9e9e"
            self.canvas.create_rectangle(x0, y0, x1, top + plot_height, fill=color, outline="")
            if count:
                self.canvas.create_text(
                    (x0 + x1) / 2,
                    max(top + 8, y0 - 8),
                    text=str(count),
                    fill="#333333",
                    font=("TkFixedFont", 8),
                )

        minimum, maximum = float(edges[0]), float(edges[-1])
        self.canvas.create_text(left, top + plot_height + 18, text=f"{minimum:+.4f}", anchor="w")
        self.canvas.create_text(
            left + plot_width, top + plot_height + 18, text=f"{maximum:+.4f}", anchor="e"
        )
        if minimum <= 0 <= maximum and maximum > minimum:
            zero_x = left + (-minimum / (maximum - minimum)) * plot_width
            self.canvas.create_line(
                zero_x, top, zero_x, top + plot_height, fill="#222222", dash=(4, 3)
            )
            self.canvas.create_text(zero_x, top + plot_height + 35, text="0", anchor="center")
        self.canvas.create_text(18, top, text=str(maximum_count), anchor="w")
        self.canvas.create_text(18, top + plot_height, text="0", anchor="w")
        self.canvas.create_text(
            left + plot_width / 2,
            height - 10,
            text="transition reward (last 5,000 steps)",
        )


def _overview_text(payload: Mapping[str, Any]) -> str:
    state = payload.get("state", {})
    sprites = state.get("sprites", {}) if isinstance(state, Mapping) else {}
    player = sprites.get("player", {}) if isinstance(sprites, Mapping) else {}
    inventory = player.get("inventory", {}) if isinstance(player, Mapping) else {}
    map_state = state.get("map", {}) if isinstance(state, Mapping) else {}
    overview = {
        "runtime": payload.get("runtime", {}),
        "statistics": payload.get("stats", {}),
        "action": payload.get("action", {}),
        "transition_reward": payload.get("reward", 0.0),
        "outcome_tag": payload.get("outcome_tag", {}),
        "reward_terms": payload.get("reward_terms", {}),
        "reward_distribution": payload.get("reward_distribution", {}),
        "task": payload.get("task", {}),
        "map_location": map_state.get("location", {}) if isinstance(map_state, Mapping) else {},
        "player": {
            key: player.get(key) for key in (
                "x", "y", "z", "speed_x", "speed_y", "velocity_z", "direction",
                "motion_state", "animation_state", "ground_status", "health", "resources",
            )
        } if isinstance(player, Mapping) else {},
        "inventory": inventory,
        "active_sprite_count": len(sprites.get("active", ())) if isinstance(sprites, Mapping) else 0,
    }
    return json.dumps(_jsonable(overview), indent=2, ensure_ascii=False)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _replace_text(widget, text: str) -> None:
    widget.configure(state="normal")
    widget.delete("1.0", "end")
    widget.insert("1.0", text)
    widget.configure(state="disabled")


def _tile_color(tile: int) -> str:
    if tile == 0xFF:
        return "#eeeeee"
    return f"#{50 + tile * 53 % 170:02x}{50 + tile * 97 % 170:02x}{50 + tile * 193 % 170:02x}"


def _sprite_color(entity_type: int) -> str:
    return (
        f"#{45 + entity_type * 71 % 170:02x}"
        f"{45 + entity_type * 131 % 170:02x}"
        f"{45 + entity_type * 197 % 170:02x}"
    )


def _contrast_color(color: str) -> str:
    red, green, blue = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
    return "#000000" if luminance > 150 else "#ffffff"


def _reward_color(reward: float) -> str:
    if reward > 0:
        return "#2e7d32"
    if reward < 0:
        return "#c62828"
    return "#455a64"


def _outcome_color(kind: str) -> str:
    return {
        "success": "#2e7d32",
        "fail": "#c62828",
        "running": "#1565c0",
    }.get(kind, "#616161")


if __name__ == "__main__":
    raise SystemExit(main())
