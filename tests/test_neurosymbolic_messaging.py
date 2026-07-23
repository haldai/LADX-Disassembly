from __future__ import annotations

import json
import time

import pytest

from neurosymbolic.messaging import (
    AtomicJsonMailbox,
    ControlSequence,
    ControllerChannel,
    PROTOCOL,
)


def test_atomic_bidirectional_mailbox_order_ack_and_correlation(tmp_path):
    controller = AtomicJsonMailbox(tmp_path, "test-channel", "controller")
    supervisor = AtomicJsonMailbox(tmp_path, "test-channel", "supervisor")

    first = json.loads(controller.send_json("situation", '{"frame":1}'))
    second = json.loads(controller.send_json("situation", '{"frame":2}'))
    claimed = json.loads(supervisor.claim_json())

    assert [message["payload"]["frame"] for message in claimed] == [1, 2]
    assert all(message["protocol"] == PROTOCOL for message in claimed)
    assert supervisor.ack_json(
        json.dumps([message["receipt"] for message in claimed])
    ) == 2

    intervention = json.loads(
        supervisor.send_json(
            "intervention",
            '{"requested_policy":"open_chest"}',
            correlation_id=second["message_id"],
        )
    )
    received = json.loads(controller.claim_json())
    assert received[0]["correlation_id"] == second["message_id"]
    assert received[0]["message_id"] == intervention["message_id"]
    assert received[0]["payload"]["requested_policy"] == "open_chest"
    assert controller.ack_json(json.dumps([received[0]["receipt"]])) == 1
    assert first["message_id"] != second["message_id"]


def test_unacknowledged_claim_is_recovered_on_role_restart(tmp_path):
    controller = AtomicJsonMailbox(tmp_path, "recovery", "controller")
    supervisor = AtomicJsonMailbox(tmp_path, "recovery", "supervisor")
    sent = json.loads(controller.send_json("situation", '{"frame":7}'))
    first_claim = json.loads(supervisor.claim_json())
    assert first_claim[0]["message_id"] == sent["message_id"]

    restarted = AtomicJsonMailbox(tmp_path, "recovery", "supervisor")
    redelivered = json.loads(restarted.claim_json())
    assert redelivered[0]["message_id"] == sent["message_id"]
    assert restarted.ack_json(json.dumps([redelivered[0]["receipt"]])) == 1


def test_release_redelivers_and_invalid_names_are_rejected(tmp_path):
    controller = AtomicJsonMailbox(tmp_path, "release", "controller")
    supervisor = AtomicJsonMailbox(tmp_path, "release", "supervisor")
    controller.send_json("situation", "{}")
    claimed = json.loads(supervisor.claim_json())
    receipt = claimed[0]["receipt"]

    assert supervisor.release_json(json.dumps([receipt])) == 1
    assert json.loads(supervisor.claim_json())[0]["message_id"] == claimed[0]["message_id"]

    with pytest.raises(ValueError, match="channel"):
        AtomicJsonMailbox(tmp_path, "../escape", "controller")
    with pytest.raises(ValueError, match="kind"):
        controller.send_json("bad/kind", "{}")
    with pytest.raises(ValueError, match="receipt"):
        supervisor.ack_json('["../escape.json"]')


def test_control_sequence_validates_timed_simultaneous_buttons():
    control = ControlSequence.from_json('["up","A"]', 100)
    noop = ControlSequence.from_json('["noop"]', 50)

    assert control.buttons == frozenset({"UP", "A"})
    assert control.payload() == {"buttons": ["A", "UP"], "duration_ms": 100}
    assert noop.buttons == frozenset()
    assert noop.payload() == {"buttons": [], "duration_ms": 50}

    with pytest.raises(ValueError, match="button-name strings"):
        ControlSequence.from_json('["up",7]', 50)
    with pytest.raises(ValueError, match="UP and DOWN"):
        ControlSequence(["up", "down"], 50)
    with pytest.raises(ValueError, match="NOOP cannot be combined"):
        ControlSequence(["noop", "a"], 50)
    with pytest.raises(ValueError, match="between 1 and 10000"):
        ControlSequence(["up"], 0)


def test_independent_scryer_supervisor_proves_and_sends_policy_intervention(tmp_path):
    controller = ControllerChannel(str(tmp_path), "two-process")
    try:
        controller.send_json(
            "situation",
            json.dumps(
                _situation_payload(
                    "previous",
                    "",
                    enabled=True,
                    category="enemy",
                )
            ),
        )
        controller.send_json(
            "situation",
            json.dumps(
                _situation_payload(
                    "current",
                    "previous",
                    enabled=False,
                    category="disabled",
                )
            ),
        )

        deadline = time.monotonic() + 5.0
        received = []
        while time.monotonic() < deadline and not received:
            received = json.loads(controller.claim_json())
            if not received:
                time.sleep(0.02)

        assert received
        intervention = received[0]
        assert intervention["kind"] == "intervention"
        assert intervention["payload"]["requested_policy"] == "open_chest"
        assert intervention["payload"]["rule"] == "enemies_cleared"
        assert intervention["payload"]["proof"] == {
            "after": 0,
            "before": 1,
            "event": "became_zero",
            "feature": "enemy_count",
        }
        controller.ack_json(json.dumps([intervention["receipt"]]))
    finally:
        controller.close()

    assert not json.loads(controller.status_json())["running"]


def _situation_payload(
    situation: str,
    previous: str,
    *,
    enabled: bool,
    category: str,
) -> dict:
    def atom(predicate: str, arguments: list) -> dict:
        return {
            "predicate": predicate,
            "arguments": arguments,
            "truth": "true",
            "confidence": 1.0,
            "source_path": "test",
            "evidence": "semantic",
        }

    return {
        "situation": situation,
        "previous_situation": previous,
        "transition": "step" if previous else "reset",
        "active_policy": "kill_enemies",
        "interpretation": {
            "situation": situation,
            "schema_name": "zelda.semantic_state",
            "schema_version": 3,
            "domain": [],
            "atoms": [
                atom("sprite", ["sprite_0", 0, 42, enabled]),
                atom("sprite_category", ["sprite_0", category]),
            ],
        },
    }
