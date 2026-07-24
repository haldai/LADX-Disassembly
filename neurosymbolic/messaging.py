"""Reliable local messaging for the multi-process Prolog control plane.

The environment transport is a serialized request/reply stream to a detached
Python worker that owns PyBoy and optional JAX state. The supervisor transport
uses versioned JSON envelopes in two directional filesystem queues with atomic
rename. Receivers claim messages into a private processing directory and
acknowledge them explicitly; a restarted role recovers abandoned claims.

Exactly one live consumer is supported for each role in a channel. Delivery is
at least once, so higher layers deduplicate by ``message_id`` and make policy
interventions idempotent.
"""

from __future__ import annotations

from contextlib import suppress
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
import uuid

from zelda_env.actions import ButtonSet, normalize_control_buttons


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNTIME_ROOT = PROJECT_ROOT / ".runtime" / "neurosymbolic"
SUPERVISOR_SCRIPT = PROJECT_ROOT / "neurosymbolic" / "prolog" / "zelda_supervisor_main.pl"
PROTOCOL = "zelda.logic.control.v1"
ROLES = frozenset({"controller", "supervisor"})
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
MAX_CONTROL_DURATION_MS = 10_000
ENVIRONMENT_WORKER_MODULE = "neurosymbolic.environment_worker"
ENVIRONMENT_REQUEST_FD = "ZELDA_ENVIRONMENT_REQUEST_FD"
ENVIRONMENT_RESPONSE_FD = "ZELDA_ENVIRONMENT_RESPONSE_FD"


class ControlSequence:
    """Validated JSON-safe simultaneous-button command for a live session."""

    def __init__(
        self,
        buttons: ButtonSet | set[str] | tuple[str, ...] | list[str],
        duration_ms: int,
    ) -> None:
        self.buttons = normalize_control_buttons(buttons)
        self.duration_ms = int(duration_ms)
        if not 0 < self.duration_ms <= MAX_CONTROL_DURATION_MS:
            raise ValueError(
                f"duration_ms must be between 1 and {MAX_CONTROL_DURATION_MS}"
            )

    @classmethod
    def from_json(cls, buttons_json: str, duration_ms: int) -> "ControlSequence":
        buttons = json.loads(buttons_json)
        if not isinstance(buttons, list) or not all(
            isinstance(button, str) for button in buttons
        ):
            raise ValueError("buttons JSON must be an array of button-name strings")
        return cls(buttons, duration_ms)

    def payload(self) -> dict[str, Any]:
        return {"buttons": sorted(self.buttons), "duration_ms": self.duration_ms}


class EnvironmentProcess:
    """Request/reply client for a detached Python-owned Zelda environment.

    ScryNeuro embeds only this small transport object. PyBoy, logical
    grounding, the image viewer manager, and optional Dreamer weights live in
    the child process and communicate over newline-delimited JSON pipes.
    """

    def __init__(self, config_json: str = "{}") -> None:
        runtime_dir = DEFAULT_RUNTIME_ROOT / "environment-workers"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        self._log_path = runtime_dir / f"worker-{os.getpid()}-{uuid.uuid4().hex}.log"
        self._log_stream = self._log_path.open("ab", buffering=0)
        environment = os.environ.copy()
        environment["PYTHONUNBUFFERED"] = "1"
        worker_request_fd, client_request_fd = os.pipe()
        client_response_fd, worker_response_fd = os.pipe()
        environment[ENVIRONMENT_REQUEST_FD] = str(worker_request_fd)
        environment[ENVIRONMENT_RESPONSE_FD] = str(worker_response_fd)
        try:
            self._process = subprocess.Popen(
                [sys.executable, "-m", ENVIRONMENT_WORKER_MODULE],
                cwd=PROJECT_ROOT,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=self._log_stream,
                stderr=subprocess.STDOUT,
                pass_fds=(worker_request_fd, worker_response_fd),
                start_new_session=True,
            )
        except Exception:
            for descriptor in (
                client_request_fd,
                client_response_fd,
            ):
                os.close(descriptor)
            self._log_stream.close()
            raise
        finally:
            os.close(worker_request_fd)
            os.close(worker_response_fd)
        self._responses = os.fdopen(
            client_response_fd,
            "r",
            encoding="utf-8",
            newline="\n",
        )
        self._requests = os.fdopen(
            client_request_fd,
            "w",
            encoding="utf-8",
            newline="\n",
            buffering=1,
        )
        self._lock = threading.Lock()
        self._closed = False
        try:
            self._request("open", config_json)
        except Exception:
            self._terminate()
            raise

    def reset_json(self, seed: int = -1) -> str:
        return self._request("reset_json", int(seed))

    def step_json(self, action: int) -> str:
        return self._request("step_json", int(action))

    def press_buttons_json(self, buttons_json: str, duration_ms: int) -> str:
        return self._request("press_buttons_json", buttons_json, int(duration_ms))

    def set_framerate_json(self, frames_per_second: float) -> str:
        return self._request("set_framerate_json", float(frames_per_second))

    def framerate_json(self) -> str:
        return self._request("framerate_json")

    def load_policy_json(self, policy_config_json: str) -> str:
        return self._request("load_policy_json", policy_config_json)

    def policy_status_json(self) -> str:
        return self._request("policy_status_json")

    def policy_step_json(self) -> str:
        return self._request("policy_step_json")

    def state_json(self, situation: str = "") -> str:
        return self._request("state_json", situation)

    def interpretation_json(self, situation: str = "") -> str:
        return self._request("interpretation_json", situation)

    def control_interpretation_json(self, situation: str = "") -> str:
        return self._request("control_interpretation_json", situation)

    def schema_value_json(self, path: str, situation: str = "") -> str:
        return self._request("schema_value_json", path, situation)

    def actions_json(self) -> str:
        return self._request("actions_json")

    def save_frame(self, path: str) -> str:
        return self._request("save_frame", path)

    def show_frame_json(self) -> str:
        return self._request("show_frame_json")

    def viewer_status_json(self) -> str:
        return self._request("viewer_status_json")

    def close_viewer_json(self) -> str:
        return self._request("close_viewer_json")

    def worker_status_json(self) -> str:
        process = self._process
        return _compact_json(
            {
                "running": not self._closed and process.poll() is None,
                "pid": process.pid,
                "session_id": (
                    os.getsid(process.pid)
                    if process.poll() is None
                    else None
                ),
                "log_path": str(self._log_path),
            }
        )

    def close(self) -> bool:
        if self._closed:
            return True
        try:
            self._request("close")
        finally:
            self._terminate()
        return True

    def _request(self, method: str, *args: Any) -> Any:
        with self._lock:
            if self._closed:
                raise RuntimeError("Zelda environment worker is closed")
            process = self._process
            if process.poll() is not None:
                raise RuntimeError(
                    f"Zelda environment worker exited with {process.returncode}; "
                    f"see {self._log_path}"
                )
            request = {"method": method, "args": list(args)}
            self._requests.write(_compact_json(request) + "\n")
            self._requests.flush()
            line = self._responses.readline()
            if not line:
                raise RuntimeError(
                    "Zelda environment worker closed its response pipe; "
                    f"see {self._log_path}"
                )
            response = json.loads(line)
            if not response.get("ok", False):
                raise RuntimeError(
                    f"Zelda environment worker {method} failed: "
                    f"{response.get('error', 'unknown error')}"
                )
            return response.get("result")

    def _terminate(self) -> None:
        process = self._process
        self._closed = True
        for stream in (self._requests, self._responses):
            with suppress(OSError):
                stream.close()
        if process.poll() is None:
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2.0)
        self._log_stream.close()


class AtomicJsonMailbox:
    """One role's acknowledged endpoint in a bidirectional local channel."""

    def __init__(
        self,
        root: str | Path,
        channel: str,
        role: str,
    ) -> None:
        if role not in ROLES:
            raise ValueError(f"role must be one of {sorted(ROLES)}, got {role!r}")
        if not _SAFE_NAME.fullmatch(channel):
            raise ValueError("channel must contain only letters, digits, dot, dash, underscore")
        self.root = Path(root).expanduser().absolute()
        self.channel = channel
        self.role = role
        self.channel_dir = self.root / channel
        controller_to_supervisor = self.channel_dir / "controller_to_supervisor"
        supervisor_to_controller = self.channel_dir / "supervisor_to_controller"
        if role == "controller":
            self.outbox = controller_to_supervisor
            self.inbox = supervisor_to_controller
        else:
            self.outbox = supervisor_to_controller
            self.inbox = controller_to_supervisor
        self.processing = self.inbox / ".processing" / role
        self.quarantine = self.channel_dir / "quarantine"
        for directory in (
            self.outbox,
            self.inbox,
            self.processing,
            self.quarantine,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        self._last_sequence = 0
        self._recover_claims()

    def send_json(
        self,
        kind: str,
        payload_json: str = "{}",
        correlation_id: str = "",
    ) -> str:
        """Atomically enqueue one envelope and return it as compact JSON."""

        if not _SAFE_NAME.fullmatch(kind):
            raise ValueError("message kind is not a safe protocol identifier")
        payload = json.loads(payload_json)
        message_id = uuid.uuid4().hex
        envelope = {
            "protocol": PROTOCOL,
            "message_id": message_id,
            "channel": self.channel,
            "kind": kind,
            "sender": self.role,
            "sent_at_ns": time.time_ns(),
            "correlation_id": correlation_id or None,
            "payload": payload,
        }
        self._last_sequence = max(time.time_ns(), self._last_sequence + 1)
        filename = f"{self._last_sequence:020d}-{message_id}.json"
        temporary = self.outbox / f".tmp-{os.getpid()}-{message_id}"
        destination = self.outbox / filename
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(envelope, stream, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        return _compact_json(envelope)

    def claim_json(self, limit: int = 32) -> str:
        """Claim up to ``limit`` ordered messages without acknowledging them."""

        if limit <= 0:
            raise ValueError("limit must be positive")
        claimed: list[dict[str, Any]] = []
        for source in sorted(self.inbox.glob("*.json")):
            if len(claimed) >= limit:
                break
            receipt = source.name
            destination = self.processing / receipt
            try:
                os.replace(source, destination)
            except FileNotFoundError:
                continue
            try:
                envelope = json.loads(destination.read_text(encoding="utf-8"))
                self._validate_envelope(envelope)
            except Exception:
                os.replace(destination, self.quarantine / receipt)
                raise
            envelope["receipt"] = receipt
            claimed.append(envelope)
        return _compact_json(claimed)

    def wait_json(
        self,
        timeout_ms: int = 250,
        limit: int = 32,
        poll_ms: int = 20,
    ) -> str:
        """Wait bounded time for messages, then return a claimed JSON list."""

        if timeout_ms < 0:
            raise ValueError("timeout_ms must be nonnegative")
        if poll_ms <= 0:
            raise ValueError("poll_ms must be positive")
        deadline = time.monotonic() + timeout_ms / 1000.0
        while True:
            claimed = self.claim_json(limit)
            if claimed != "[]":
                return claimed
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "[]"
            time.sleep(min(poll_ms / 1000.0, remaining))

    def ack_json(self, receipts_json: str) -> int:
        """Acknowledge claimed receipt names and return the removed count."""

        receipts = _receipt_list(receipts_json)
        removed = 0
        for receipt in receipts:
            path = self.processing / receipt
            try:
                path.unlink()
            except FileNotFoundError:
                continue
            removed += 1
        return removed

    def release_json(self, receipts_json: str) -> int:
        """Return claimed messages to the inbox for redelivery."""

        receipts = _receipt_list(receipts_json)
        released = 0
        for receipt in receipts:
            source = self.processing / receipt
            destination = self.inbox / receipt
            try:
                os.replace(source, destination)
            except FileNotFoundError:
                continue
            released += 1
        return released

    def pending_json(self) -> str:
        """Return queue diagnostics without changing delivery state."""

        return _compact_json(
            {
                "channel": self.channel,
                "role": self.role,
                "inbox": len(tuple(self.inbox.glob("*.json"))),
                "claimed": len(tuple(self.processing.glob("*.json"))),
                "outbox": len(tuple(self.outbox.glob("*.json"))),
            }
        )

    def close(self) -> bool:
        return True

    def _recover_claims(self) -> None:
        for source in sorted(self.processing.glob("*.json")):
            destination = self.inbox / source.name
            if destination.exists():
                source.unlink()
            else:
                os.replace(source, destination)

    def _validate_envelope(self, envelope: Any) -> None:
        if not isinstance(envelope, dict):
            raise ValueError("mailbox message must be a JSON object")
        expected = {
            "protocol": PROTOCOL,
            "channel": self.channel,
            "sender": "supervisor" if self.role == "controller" else "controller",
        }
        for field, value in expected.items():
            if envelope.get(field) != value:
                raise ValueError(
                    f"invalid message {field}: expected {value!r}, "
                    f"got {envelope.get(field)!r}"
                )
        if not isinstance(envelope.get("message_id"), str):
            raise ValueError("message_id must be a string")
        if not isinstance(envelope.get("kind"), str):
            raise ValueError("kind must be a string")


class SupervisorEndpoint:
    """Mailbox endpoint owned by the independent supervisory Scryer process."""

    def __init__(self, root: str, channel: str, controller_pid: int) -> None:
        self.mailbox = AtomicJsonMailbox(root, channel, "supervisor")
        self.controller_pid = int(controller_pid)

    def wait_json(self, timeout_ms: int = 250) -> str:
        return self.mailbox.wait_json(timeout_ms)

    def send_json(
        self,
        kind: str,
        payload_json: str,
        correlation_id: str = "",
    ) -> str:
        return self.mailbox.send_json(kind, payload_json, correlation_id)

    def ack_json(self, receipts_json: str) -> int:
        return self.mailbox.ack_json(receipts_json)

    def release_json(self, receipts_json: str) -> int:
        return self.mailbox.release_json(receipts_json)

    def controller_alive(self) -> bool:
        if self.controller_pid <= 0:
            return True
        try:
            os.kill(self.controller_pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def close(self) -> bool:
        return self.mailbox.close()


class ControllerChannel:
    """Controller mailbox plus the independently running supervisor process."""

    def __init__(
        self,
        root: str,
        channel: str,
        scryer_prolog: str = "scryer-prolog",
    ) -> None:
        self.mailbox = AtomicJsonMailbox(root, channel, "controller")
        self.scryer_prolog = scryer_prolog
        self._process: subprocess.Popen[bytes] | None = None
        self._log_stream = None
        self.start()

    def start(self) -> bool:
        if self._process is not None and self._process.poll() is None:
            return True
        executable = shutil.which(self.scryer_prolog)
        if executable is None:
            raise RuntimeError(f"Scryer Prolog executable not found: {self.scryer_prolog}")
        if not SUPERVISOR_SCRIPT.exists():
            raise RuntimeError(f"Supervisor entrypoint not found: {SUPERVISOR_SCRIPT}")
        environment = _supervisor_environment(
            root=self.mailbox.root,
            channel=self.mailbox.channel,
        )
        log_path = self.mailbox.channel_dir / "supervisor.log"
        if self._log_stream is not None:
            self._log_stream.close()
        self._log_stream = log_path.open("ab", buffering=0)
        try:
            self._process = subprocess.Popen(
                [executable, str(SUPERVISOR_SCRIPT)],
                cwd=PROJECT_ROOT,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=self._log_stream,
                stderr=subprocess.STDOUT,
            )
        except Exception:
            self._log_stream.close()
            self._log_stream = None
            raise
        return True

    def send_json(
        self,
        kind: str,
        payload_json: str,
        correlation_id: str = "",
    ) -> str:
        return self.mailbox.send_json(kind, payload_json, correlation_id)

    def claim_json(self, limit: int = 32) -> str:
        return self.mailbox.claim_json(limit)

    def wait_json(self, timeout_ms: int = 250) -> str:
        return self.mailbox.wait_json(timeout_ms)

    def ack_json(self, receipts_json: str) -> int:
        return self.mailbox.ack_json(receipts_json)

    def release_json(self, receipts_json: str) -> int:
        return self.mailbox.release_json(receipts_json)

    def status_json(self) -> str:
        process = self._process
        running = process is not None and process.poll() is None
        return _compact_json(
            {
                "channel": self.mailbox.channel,
                "running": running,
                "pid": process.pid if running else None,
                "returncode": None if process is None or running else process.returncode,
            }
        )

    def close(self, timeout_seconds: float = 5.0) -> bool:
        process = self._process
        if process is not None and process.poll() is None:
            self.mailbox.send_json("shutdown", "{}")
            try:
                process.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2.0)
        self._process = None
        if self._log_stream is not None:
            self._log_stream.close()
            self._log_stream = None
        return self.mailbox.close()


def _supervisor_environment(*, root: Path, channel: str) -> dict[str, str]:
    environment = os.environ.copy()
    venv = PROJECT_ROOT / ".venv"
    vendor = PROJECT_ROOT / ".vendor" / "scryneuro"
    environment["ZELDA_MAILBOX_ROOT"] = str(root)
    environment["ZELDA_MAILBOX_CHANNEL"] = channel
    environment["ZELDA_CONTROLLER_PID"] = str(os.getpid())
    environment["VIRTUAL_ENV"] = str(venv)
    environment["PATH"] = os.pathsep.join(
        part for part in (str(venv / "bin"), environment.get("PATH")) if part
    )
    environment.setdefault("SCRYNEURO_HOME", str(vendor))
    environment["LD_LIBRARY_PATH"] = os.pathsep.join(
        part
        for part in (
            str(vendor),
            "/usr/lib",
            environment.get("LD_LIBRARY_PATH"),
        )
        if part
    )
    return environment


def _receipt_list(value: str) -> list[str]:
    receipts = json.loads(value)
    if not isinstance(receipts, list):
        raise TypeError("receipts JSON must be an array")
    result: list[str] = []
    for receipt in receipts:
        if (
            not isinstance(receipt, str)
            or Path(receipt).name != receipt
            or not receipt.endswith(".json")
        ):
            raise ValueError(f"invalid receipt: {receipt!r}")
        result.append(receipt)
    return result


def _compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
