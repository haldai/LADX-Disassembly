"""2D Zelda reinforcement-learning environment package."""

from zelda_env.actions import (
    ActionSpec,
    combination_action_table,
    define_action_space,
    normalize_buttons,
)
from zelda_env.env import ZeldaEnv
from zelda_env.observations import ObservationConfig, define_input_space, encode_input
from zelda_env.rewards import SchemaRewardConfig, define_reward_function
from zelda_env.schema import SCHEMA_NAME, SCHEMA_VERSION, validate_state_schema

__all__ = [
    "ActionSpec",
    "ObservationConfig",
    "SchemaRewardConfig",
    "SCHEMA_NAME",
    "SCHEMA_VERSION",
    "ZeldaEnv",
    "combination_action_table",
    "define_action_space",
    "define_input_space",
    "define_reward_function",
    "encode_input",
    "normalize_buttons",
    "validate_state_schema",
]
