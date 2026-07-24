from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

from neurosymbolic.messaging import EnvironmentProcess


def test_environment_process_owns_pyboy_in_a_detached_session():
    client = EnvironmentProcess("{}")
    status = json.loads(client.worker_status_json())
    worker_pid = status["pid"]
    try:
        assert status["running"]
        assert worker_pid != os.getpid()
        assert status["session_id"] == worker_pid

        first = json.loads(client.reset_json())
        assert json.loads(client.framerate_json()) == {
            "framerate": 0.0,
            "unlimited": True,
        }
        assert json.loads(client.set_framerate_json(120)) == {
            "framerate": 120.0,
            "unlimited": False,
        }
        nooped = json.loads(client.press_buttons_json('["noop"]', 50))
        second = json.loads(client.press_buttons_json('["up","a"]', 100))
        control = json.loads(
            client.control_interpretation_json(second["situation"])
        )

        assert nooped["situation"] != first["situation"]
        assert nooped["reward"] == 0.0
        assert second["situation"] != nooped["situation"]
        assert second["reward"] == 0.0
        assert json.loads(client.framerate_json())["framerate"] == 120.0
        assert control["domain"] == []
        assert any(
            atom["predicate"] == "player_position"
            for atom in control["atoms"]
        )
    finally:
        client.close()

    try:
        os.kill(worker_pid, 0)
    except ProcessLookupError:
        pass
    else:
        raise AssertionError(f"environment worker {worker_pid} was not reaped")


def test_environment_worker_closes_after_client_process_exits_without_close():
    project_root = Path(__file__).resolve().parents[1]
    program = (
        "import json, os\n"
        "from neurosymbolic.messaging import EnvironmentProcess\n"
        "client = EnvironmentProcess('{}')\n"
        "print(json.loads(client.worker_status_json())['pid'], flush=True)\n"
        "os._exit(0)\n"
    )
    client = subprocess.run(
        [sys.executable, "-c", program],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    worker_pid = int(client.stdout.strip())

    deadline = time.monotonic() + 5.0
    while _process_exists(worker_pid) and time.monotonic() < deadline:
        time.sleep(0.05)

    assert not _process_exists(worker_pid), (
        f"environment worker {worker_pid} survived client process exit"
    )


def _process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True
