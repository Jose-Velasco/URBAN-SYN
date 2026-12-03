"""Compose named Hydra presets for local and Slurm experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

# HPC scripts and tests load this file directly rather than importing an hpc package.
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from config_validation import (
    GNNArchitecture, ConnectivityObjective, GNNStrategy,
    PresetTags, RoadEncoderChoice, LossChoice, SmokeBudget,
    validate_composed_experiment, validate_preset_groups, validate_preset_name, validate_graph_variant,
    validate_scorer_variant
)


def _composition_overrides(preset: str, graph_variant: str | None) -> list[str]:
    """Select the graph variant and the matching Node2Vec training profile."""
    overrides = [f"preset={preset}"]
    if graph_variant is None:
        return overrides
    if graph_variant != "reduced_utgraph":
        raise ValueError(f"Unsupported graph variant: {graph_variant!r}")

    overrides.append(f"graph_variant={graph_variant}")
    if preset.endswith("_smoke"):
        # Explicit value overrides are applied after Hydra composes its groups.
        # Keep one shared graph variant rather than nesting variants of the same group.
        overrides.append(
            'paths.graph_config="configs/experiments/graph/'
            'nyc_reduced_utgraph_${tracking.tags.gnn_architecture}_smoke.yaml"'
        )
    return overrides


def compose_experiment(
    config_dir: Path, preset: str, graph_variant: str | None = None,
    scorer_variant: str | None = None
) -> dict[str, Any]:
    """Compose a named preset using Hydra and validate its resolved settings.

    Args:
        config_dir: Directory containing base.yaml and configuration groups.
        preset: Explicit experiment name chosen for submission.
        graph_variant: Optional study-level graph configuration group.
        scorer_variant: Optional study-level scoring strategy group.

    Returns:
        Plain dictionary suitable for the existing Pydantic experiment loader.
    """
    config_dir = Path(config_dir).expanduser().resolve()
    validate_preset_name(config_dir, preset)

    try:
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
    except ImportError as error:
        raise RuntimeError("Hydra composition requires hydra-core. Install it before using presets.") from error

    overrides = _composition_overrides(preset, graph_variant)
    if scorer_variant is not None:
        if scorer_variant != "dot_product" or graph_variant != "reduced_utgraph":
            raise ValueError("Unsupported scorer variant or graph combination.")
        overrides.append(f"scorer_variant={scorer_variant}")
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        composed = compose(config_name="base", overrides=overrides)
    values = OmegaConf.to_container(composed, resolve=True)
    if not isinstance(values, dict):
        raise ValueError("The composed experiment must be a YAML mapping.")
    validate_composed_experiment(values, preset, config_dir.parents[2])
    validate_preset_groups(config_dir, preset, values)
    validate_graph_variant(values, config_dir.parents[2], graph_variant)
    validate_scorer_variant(values, scorer_variant)
    return values


def main() -> None:
    """Preview a composed configuration without modifying files or scheduling jobs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--preset", required=True)
    parser.add_argument("--graph-variant", choices=("reduced_utgraph",))
    parser.add_argument("--scorer-variant", choices=("dot_product",))
    args = parser.parse_args()
    try:
        resolved = compose_experiment(args.config_dir, args.preset, args.graph_variant, args.scorer_variant)
    except (ValueError, RuntimeError, FileNotFoundError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(yaml.safe_dump(resolved, sort_keys=False))


if __name__ == "__main__":
    main()
