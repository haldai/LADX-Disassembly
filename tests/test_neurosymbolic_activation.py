from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import subprocess

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ACTIVATE = PROJECT_ROOT / "scripts" / "activate_neurosymbolic.sh"
VENV_ROOT = PROJECT_ROOT / ".venv"
SCRYNEURO_ROOT = PROJECT_ROOT / ".vendor" / "scryneuro"


@pytest.mark.parametrize("shell", ("bash", "zsh"))
@pytest.mark.parametrize("original_state", ("unset", "empty", "value"))
def test_activation_and_deactivation_restore_exact_environment(
    shell: str,
    original_state: str,
):
    executable = shutil.which(shell)
    if executable is None:
        pytest.skip(f"{shell} is not installed")
    environment = os.environ.copy()
    environment.pop("VIRTUAL_ENV", None)
    environment.pop("VIRTUAL_ENV_PROMPT", None)
    environment.pop("_ZELDA_NEUROSYMBOLIC_ACTIVE", None)
    if original_state == "value":
        environment["SCRYNEURO_HOME"] = "/tmp/original-scryneuro"
        environment["LD_LIBRARY_PATH"] = "/tmp/original-libraries"
    elif original_state == "empty":
        environment["SCRYNEURO_HOME"] = ""
        environment["LD_LIBRARY_PATH"] = ""
    else:
        environment.pop("SCRYNEURO_HOME", None)
        environment.pop("LD_LIBRARY_PATH", None)

    expected_library_path = f"{SCRYNEURO_ROOT}:/usr/lib"
    if original_state == "value":
        expected_library_path += ":/tmp/original-libraries"
    noisy_directory_hook = (
        "chpwd() { print /tmp/noisy-chpwd-hook; }"
        if shell == "zsh"
        else ":"
    )
    command = f"""
set -eu
original_path="$PATH"
{noisy_directory_hook}
. {shlex.quote(str(ACTIVATE))}
[ "$VIRTUAL_ENV" = {shlex.quote(str(VENV_ROOT))} ]
[ "$SCRYNEURO_HOME" = {shlex.quote(str(SCRYNEURO_ROOT))} ]
[ "$LD_LIBRARY_PATH" = {shlex.quote(expected_library_path)} ]
[ "$_ZELDA_NEUROSYMBOLIC_ACTIVE" = 1 ]
deactivate
[ "$PATH" = "$original_path" ]
[ "${{VIRTUAL_ENV+x}}" != x ]
[ "${{_ZELDA_NEUROSYMBOLIC_ACTIVE+x}}" != x ]
! typeset -f deactivate >/dev/null
[ "${{_ZELDA_BASE_DEACTIVATE_DEFINITION+x}}" != x ]
[ "${{_ZELDA_PROJECT_ROOT+x}}" != x ]
"""
    if original_state == "value":
        command += """
[ "$SCRYNEURO_HOME" = /tmp/original-scryneuro ]
[ "$LD_LIBRARY_PATH" = /tmp/original-libraries ]
"""
    elif original_state == "empty":
        command += """
[ "${SCRYNEURO_HOME+x}" = x ]
[ -z "$SCRYNEURO_HOME" ]
[ "${LD_LIBRARY_PATH+x}" = x ]
[ -z "$LD_LIBRARY_PATH" ]
"""
    else:
        command += """
[ "${SCRYNEURO_HOME+x}" != x ]
[ "${LD_LIBRARY_PATH+x}" != x ]
"""

    subprocess.run(
        [executable, "-f", "-c", command],
        cwd="/tmp",
        env=environment,
        check=True,
        text=True,
        capture_output=True,
    )


@pytest.mark.parametrize("shell", ("bash", "zsh"))
def test_activation_script_rejects_execution(shell: str):
    executable = shutil.which(shell)
    if executable is None:
        pytest.skip(f"{shell} is not installed")

    result = subprocess.run(
        [executable, str(ACTIVATE)],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
    )

    assert result.returncode != 0
    assert "Source this script" in result.stderr
