"""Run a small compiled JAX/gradient smoke test on a selected accelerator."""

from __future__ import annotations

import argparse
import json

from training.dreamerv3_tail_cave_r2.accelerator import (
    add_accelerator_arguments,
    configure_accelerator,
    diagnostic_metadata,
    validate_accelerator,
)
from training.dreamerv3_tail_cave_r2.compat import apply as apply_compatibility


def main(argv: list[str] | None = None) -> int:
    """Validate device discovery, JIT execution, gradients, and synchronization."""

    parser = argparse.ArgumentParser(description=__doc__)
    add_accelerator_arguments(parser)
    args = parser.parse_args(argv)
    configure_accelerator(args.accelerator, args.device)
    apply_compatibility()

    import jax
    import jax.numpy as jnp
    import numpy as np

    runtime = validate_accelerator(args.accelerator, args.device, jax_module=jax)

    @jax.jit
    def loss_and_gradient(matrix):
        loss = jnp.square(matrix @ matrix.T).mean()
        gradient = jax.grad(lambda value: jnp.square(value @ value.T).mean())(matrix)
        return loss, gradient

    matrix = jnp.arange(4096, dtype=jnp.float32).reshape((64, 64)) / 4096.0
    loss, gradient = jax.block_until_ready(loss_and_gradient(matrix))
    gradient_array = np.asarray(gradient)
    if not np.isfinite(float(loss)) or not np.isfinite(gradient_array).all():
        raise RuntimeError("JAX smoke produced non-finite values")
    result = diagnostic_metadata(runtime)
    result["smoke"] = {
        "matrix_shape": list(matrix.shape),
        "loss": float(loss),
        "gradient_norm": float(np.linalg.norm(gradient_array)),
        "finite": True,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
