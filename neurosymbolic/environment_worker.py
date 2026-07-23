"""Detached JSON request/reply worker that owns one Zelda Python runtime."""

from __future__ import annotations

import json
import os
import traceback
from typing import Any, TextIO

from neurosymbolic.bridge import ZeldaLogicInterface
from neurosymbolic.messaging import (
    ENVIRONMENT_REQUEST_FD,
    ENVIRONMENT_RESPONSE_FD,
)


def main() -> int:
    request_fd = int(os.environ.pop(ENVIRONMENT_REQUEST_FD))
    response_fd = int(os.environ.pop(ENVIRONMENT_RESPONSE_FD))
    with (
        os.fdopen(
            request_fd,
            "r",
            encoding="utf-8",
            newline="\n",
        ) as requests,
        os.fdopen(
            response_fd,
            "w",
            encoding="utf-8",
            newline="\n",
            buffering=1,
        ) as responses,
    ):
        return _serve(requests, responses)


def _serve(requests: TextIO, responses: TextIO) -> int:
    interface: ZeldaLogicInterface | None = None
    try:
        for line in requests:
            try:
                request = json.loads(line)
                method = str(request["method"])
                args = request.get("args", [])
                if method == "open":
                    if interface is not None:
                        raise RuntimeError("Environment worker is already open")
                    interface = ZeldaLogicInterface(args[0])
                    result: Any = True
                else:
                    if interface is None:
                        raise RuntimeError("Environment worker is not open")
                    target = getattr(interface, method)
                    result = target(*args)
                _reply(responses, {"ok": True, "result": result})
                if method == "close":
                    return 0
            except Exception as exc:
                traceback.print_exc()
                _reply(
                    responses,
                    {
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    },
                )
    finally:
        if interface is not None:
            interface.close()
    return 0


def _reply(responses: TextIO, value: dict[str, Any]) -> None:
    responses.write(
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    )
    responses.flush()


if __name__ == "__main__":
    raise SystemExit(main())
