#!/usr/bin/env python3
"""Run a minimal mock inference path without loading a checkpoint.

This validates the local openpi environment by exercising imports, config lookup,
observation construction, policy transforms, tokenization, and output transforms.
The model call itself is mocked with deterministic zero actions.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from openpi import transforms
from openpi.models import model as _model
from openpi.policies import aloha_policy
from openpi.policies import droid_policy
from openpi.policies import libero_policy
from openpi.training import config as _config


_EXAMPLES: dict[str, tuple[str, Callable[[], dict[str, Any]]]] = {
    "aloha": ("pi0_aloha", aloha_policy.make_aloha_example),
    "droid": ("pi05_droid", droid_policy.make_droid_example),
    "libero": ("pi05_libero", libero_policy.make_libero_example),
}


def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env",
        choices=sorted(_EXAMPLES),
        default="droid",
        help="Observation example to generate.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Training config to validate. Defaults to a matching config for --env.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Numpy/JAX seed for deterministic mock output.")
    return parser


def _tree_summary(tree: Any) -> Any:
    def summarize(x: Any) -> str:
        if hasattr(x, "shape") and hasattr(x, "dtype"):
            return f"{type(x).__name__}{tuple(x.shape)} {x.dtype}"
        return type(x).__name__

    return jax.tree.map(summarize, tree)


def main() -> None:
    args = _make_parser().parse_args()
    np.random.seed(args.seed)

    default_config, example_fn = _EXAMPLES[args.env]
    config_name = args.config or default_config
    train_config = _config.get_config(config_name)
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)

    input_transform = transforms.compose(
        [
            *data_config.data_transforms.inputs,
            transforms.Normalize(data_config.norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ]
    )
    output_transform = transforms.compose(
        [
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(data_config.norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
        ]
    )

    started = time.monotonic()
    raw_obs = example_fn()
    model_inputs = input_transform(raw_obs)
    batched_inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], model_inputs)
    observation = _model.Observation.from_dict(batched_inputs)

    mock_actions = np.zeros(
        (train_config.model.action_horizon, train_config.model.action_dim),
        dtype=np.float32,
    )
    outputs = output_transform(
        {
            "state": np.asarray(model_inputs["state"]),
            "actions": mock_actions,
        }
    )
    elapsed_ms = (time.monotonic() - started) * 1000

    print("mock inference ok")
    print(f"env: {args.env}")
    print(f"config: {config_name}")
    print(f"model_type: {train_config.model.model_type.value}")
    print(f"jax_devices: {[str(device) for device in jax.devices()]}")
    print(f"observation_state: shape={tuple(observation.state.shape)} dtype={observation.state.dtype}")
    print(f"observation_images: {_tree_summary(observation.images)}")
    print(f"actions: shape={tuple(outputs['actions'].shape)} dtype={outputs['actions'].dtype}")
    print(f"elapsed_ms: {elapsed_ms:.1f}")


if __name__ == "__main__":
    main()
