"""Compatibility entrypoint kept outside the pinned DreamerV3 checkout."""

from __future__ import annotations

import functools
import inspect


def apply() -> None:
    """Apply narrowly scoped runtime compatibility fixes before Dreamer imports.

    The initial Python 3.14/JAX 0.7.1 gate needs no semantic monkey patches.
    Keeping the hook explicit makes any future compatibility change testable and
    prevents edits to the pinned upstream checkout.
    """

    import jax

    if getattr(jax.jit, "_zelda_accepts_legacy_positionals", False):
        return
    parameters = tuple(inspect.signature(jax.jit).parameters.values())
    if len(parameters) < 2 or parameters[1].kind is not inspect.Parameter.KEYWORD_ONLY:
        return

    current_jit = jax.jit
    positional_names = (
        "in_shardings",
        "out_shardings",
        "static_argnums",
        "static_argnames",
        "donate_argnums",
        "donate_argnames",
        "keep_unused",
        "device",
        "backend",
        "inline",
        "abstracted_axes",
    )

    @functools.wraps(current_jit)
    def legacy_compatible_jit(function, *args, **kwargs):
        if len(args) > len(positional_names):
            raise TypeError(f"Too many positional arguments for jax.jit: {len(args) + 1}")
        for name, value in zip(positional_names, args, strict=False):
            if name in kwargs:
                raise TypeError(f"jax.jit received {name!r} by position and keyword")
            kwargs[name] = value
        return current_jit(function, **kwargs)

    legacy_compatible_jit._zelda_accepts_legacy_positionals = True
    jax.jit = legacy_compatible_jit
