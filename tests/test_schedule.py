import numpy as np
import pytest

from finslm.config import load_config
from finslm.schedule import anneal_fraction, group_advantages, kappa_rho


def old_mlx_schedule(cfg, step):
    """The schedule as the original MLX ATOD script wrote it."""
    p = min(step / cfg["anneal_steps"], 1.0)
    kappa = cfg["kappa_start"] - (cfg["kappa_start"] - cfg["kappa_end"]) * p
    rho = cfg["rho_start"] + (cfg["rho_end"] - cfg["rho_start"]) * p
    return kappa, rho


@pytest.mark.parametrize("name", ["atod-mlx-qwen3.5-0.8b", "atod-qwen3.5-4b", "atod-qwen3.5-0.8b"])
def test_kappa_rho_matches_the_original_formulas_bit_for_bit(name):
    cfg = load_config(f"configs/finqa/{name}.yaml")
    for step in range(cfg["anneal_steps"] + 20):
        assert kappa_rho(cfg, step) == old_mlx_schedule(cfg, step)


def test_kappa_rho_endpoints():
    cfg = {"anneal_steps": 10, "kappa_start": 1.0, "kappa_end": 0.1, "rho_start": 1.0, "rho_end": 2.0}
    assert kappa_rho(cfg, 0) == (1.0, 1.0)
    assert kappa_rho(cfg, 10) == pytest.approx((0.1, 2.0))
    assert kappa_rho(cfg, 50) == kappa_rho(cfg, 10)
    assert anneal_fraction(5, 10) == 0.5


def test_group_advantages():
    rewards = np.array([1.1, 0.1, 0.1, 0.0])
    adv = group_advantages(rewards)
    assert adv == pytest.approx((rewards - rewards.mean()) / (rewards.std() + 1e-4))
    assert adv.mean() == pytest.approx(0.0)
    assert adv[0] > 0 > adv[1]
