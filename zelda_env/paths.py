"""Canonical paths for the self-contained RL runtime repository."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GAME_ROOT = PROJECT_ROOT / "game"
DEFAULT_ROM_PATH = GAME_ROOT / "rom" / "ladx.gbc"
DEFAULT_SYMBOL_PATH = GAME_ROOT / "symbols" / "ladx.sym"
DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH = GAME_ROOT / "states" / "tail_cave_room2.state"
