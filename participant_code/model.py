"""Starter participant network: six layers, for the driver and for the critic that judges it in training."""

import torch
from torch import nn

LAYERS = 6
WIDTH = 64


def build(inputs: int, outputs: int, output_gain: float) -> nn.Sequential:
    sizes = [inputs] + [WIDTH] * LAYERS
    layers: list[nn.Module] = []
    for size, next_size in zip(sizes, sizes[1:]):
        layers += [nn.Linear(size, next_size), nn.ELU()]
        # Orthogonal weights keep the signal alive through a deep network.
        nn.init.orthogonal_(layers[-2].weight, 2**0.5)
    layers.append(nn.Linear(WIDTH, outputs))
    nn.init.orthogonal_(layers[-1].weight, output_gain)
    return nn.Sequential(*layers)


def build_actor(obs_size: int) -> nn.Module:
    """Return pre-tanh steering and pedal means with shape [batch, 2]."""
    actor = build(obs_size, 2, 0.01)
    with torch.no_grad():
        actor[-1].bias.copy_(torch.tensor([0.0, 0.5]))  # start by driving forwards
    return actor


def build_critic(obs_size: int) -> nn.Module:
    """Return the expected future reward with shape [batch, 1]."""
    return build(obs_size, 1, 1.0)
