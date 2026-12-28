"""Advantage maths shared by the GRPO and ATOD trainers."""

import numpy as np


def linear(start: float, end: float, fraction: float) -> float:
    """Linear interpolation from start to end; fraction is clipped by the caller."""
    return start + (end - start) * fraction


def anneal_fraction(step: int, anneal_steps: int) -> float:
    return min(step / anneal_steps, 1.0)


def kappa_rho(cfg: dict, step: int) -> tuple[float, float]:
    """ATOD weights at a step (arXiv 2606.27814): kappa, on the teacher's per-token log-probability gap, anneals from
    kappa_start to kappa_end, while rho, on the GRPO advantage, anneals from rho_start to rho_end."""
    f = anneal_fraction(step, cfg["anneal_steps"])
    return linear(cfg["kappa_start"], cfg["kappa_end"], f), linear(cfg["rho_start"], cfg["rho_end"], f)


def group_advantages(rewards: np.ndarray) -> np.ndarray:
    """GRPO advantage: each reward relative to its group's mean, in units of the group's spread."""
    return (rewards - rewards.mean()) / (rewards.std() + 1e-4)
