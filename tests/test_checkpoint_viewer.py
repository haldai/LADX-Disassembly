from __future__ import annotations

import numpy as np

from training.dreamerv3_tail_cave_r2.checkpoint_viewer import (
    PlaybackStats,
    _action_name,
    _build_frame,
    _outcome_tag,
)


def test_playback_stats_track_episode_return_and_success():
    stats = PlaybackStats()
    stats.observe({"is_first": True})
    stats.observe({"reward": np.float32(1.25), "is_last": False})
    stats.observe({
        "reward": np.float32(3.75),
        "is_last": True,
        "log/success": np.float32(1),
    })

    assert stats.episodes_started == 1
    assert stats.episodes_completed == 1
    assert stats.episode_steps == 2
    assert stats.episode_return == 5.0
    assert stats.success_rate == 1.0
    distribution = stats.reward_distribution(bins=4)
    assert distribution["count"] == 2
    assert distribution["mean"] == 2.5
    assert distribution["negative_count"] == 0
    assert distribution["positive_count"] == 2
    assert sum(distribution["bin_counts"]) == 2


def test_frame_contains_native_image_full_info_and_action_names():
    stats = PlaybackStats(episodes_started=1, episode_steps=4)
    transition = {
        "image": np.zeros((64, 64, 3), np.uint8),
        "action": np.int32(6),
        "reward": np.float32(0.5),
        "is_first": False,
        "is_last": False,
    }
    info = {
        "events": {"action": 3, "elapsed_steps": 4},
        "reward_terms": {"step": -0.001, "pit_potential": 0.501},
        "task": {"outcome": "running", "success": False},
        "state": {"map": {"location": {"room": 0x16}}, "raw": {"test": [1, 2]}},
    }

    frame = _build_frame(
        transition,
        info,
        np.zeros((144, 160, 3), np.uint8),
        stats,
        {"checkpoint": "test"},
    )

    assert frame["image"].shape == (144, 160, 3)
    assert frame["info"] == info
    assert frame["action"] == {
        "applied_index": 3,
        "applied_name": "LEFT",
        "selected_index": 6,
        "selected_name": "UP_B",
    }
    assert frame["transition"]["image"] == {
        "shape": [64, 64, 3],
        "dtype": "uint8",
        "minimum": 0,
        "maximum": 0,
    }
    assert _action_name(99) == "UNKNOWN"
    assert frame["outcome_tag"] == {"label": "RUNNING", "kind": "running"}
    assert frame["reward_distribution"]["count"] == 0


def test_outcome_tag_distinguishes_success_and_terminal_failure():
    assert _outcome_tag(
        {"is_last": True}, {"task": {"success": True, "outcome": "success"}}
    ) == {"label": "SUCCESS", "kind": "success"}
    assert _outcome_tag(
        {"is_last": True}, {"task": {"success": False, "outcome": "room_departure"}}
    ) == {"label": "FAIL · ROOM DEPARTURE", "kind": "fail"}
