"""The internal config classes: validation, and their link to the
``resolve`` keywords."""
from __future__ import annotations

import inspect
from dataclasses import fields

import pytest

from setmatch import resolve
from setmatch.config import (
    ConvergenceConfig,
    InferenceConfig,
    ModelConfig,
    VerdictConfig,
)


@pytest.mark.parametrize(
    ("config", "field", "value"),
    [
        (ModelConfig(), "match_reliability", 1.0),
        (ModelConfig(), "cooccurrence_reliability", 0.0),
        (ModelConfig(), "verdict_reliability", 1.0),
        (ModelConfig(), "default_base_prior", 1.5),
        (ModelConfig(), "name_reliability", 0.0),
        (ModelConfig(), "name_reliability_strength", -1.0),
        (InferenceConfig(), "mcmc_max_moves_per_profile", 0),
        (InferenceConfig(), "mcmc_min_moves_per_profile", 0),
        (InferenceConfig(), "mcmc_launch_scans", 0),
        (InferenceConfig(), "exact_max_nodes", -1),
        (VerdictConfig(), "judge_batch_size", 0),
        (VerdictConfig(), "uncertain_p", 1.2),
        (ConvergenceConfig(), "max_rounds", 0),
        (ConvergenceConfig(), "convergence_tol", -0.1),
    ],
)
def test_config_rejects_out_of_range_values(config, field, value):
    cls = type(config)
    bad = {f.name: getattr(config, f.name) for f in fields(config)}
    bad[field] = value
    with pytest.raises(ValueError):
        cls(**bad)


def test_config_uncertain_p_must_not_exceed_confident_p():
    with pytest.raises(ValueError):
        VerdictConfig(uncertain_p=0.95, confident_p=0.9)


def test_every_config_field_is_a_resolve_keyword():
    """resolve builds the configs from its own keyword arguments by name
    (``from_settings(locals())``), so each config field must be one of its
    keywords, with the config's default — and no setting may be claimed
    by two configs."""
    parameters = inspect.signature(resolve).parameters
    seen: set[str] = set()
    for config in (ModelConfig, InferenceConfig, VerdictConfig, ConvergenceConfig):
        for field in fields(config):
            assert field.name not in seen, field.name
            seen.add(field.name)
            assert field.name in parameters, field.name
            assert parameters[field.name].default == field.default, field.name
