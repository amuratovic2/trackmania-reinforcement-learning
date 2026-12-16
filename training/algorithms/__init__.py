"""Resolve the algorithm used by a training run."""

from training.algorithms import ppo

ALGORITHMS = {"ppo": ppo}


def get_algorithm(name="ppo"):
    try:
        return ALGORITHMS[name]
    except KeyError as error:
        raise ValueError(f"Unknown training algorithm: {name}.") from error
