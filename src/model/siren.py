import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
import equinox.nn as nn
from typing import Any, Callable

from src.nn.morphogens import MORPHOGEN_TYPES, init_morphogen_fn


def _siren_init(layer: nn.Linear, gain: float, key: jax.Array) -> nn.Linear:
    """Initialize a Linear layer using SIREN uniform variance scaling."""
    init_fn = jax.nn.initializers.variance_scaling(
        6.0 / (gain * gain),
        mode='fan_in',
        distribution='uniform',
    )
    layer = eqx.tree_at(lambda l: l.weight, layer, replace_fn=lambda w: init_fn(key, w.shape))
    return eqx.tree_at(lambda l: l.bias, layer, replace_fn=jnp.zeros_like)


class SineLayer(eqx.Module):
    linear: nn.Linear
    gain: float

    def __init__(self, in_features: int, out_features: int, gain: float, init_gain: float, *, key):
        super().__init__()
        self.linear = _siren_init(nn.Linear(in_features, out_features, use_bias=True, key=key), init_gain, key)
        self.gain = gain

    def __call__(self, inputs: jax.Array) -> jax.Array:
        return jnp.sin(self.gain * self.linear(inputs))


class SIREN(eqx.Module):
    target_shape: tuple[int, int, int]
    morphogen_fn: Callable
    layers: list[SineLayer]
    output_head: nn.Linear
    morphogen_noise: float

    def __init__(
        self,
        target_shape: tuple[int, int, int],
        morphogen_type: MORPHOGEN_TYPES | list[MORPHOGEN_TYPES] | None = 'directional',
        morphogen_params: dict[str, Any] | None = None,
        siren_width: int = 128,
        siren_depth: int = 3,
        sine_gain: float = 30.0,
        morphogen_noise: float = 0.0,
        *,
        key
    ) -> None:
        super().__init__()
        assert morphogen_noise >= 0.0
        C, H, W = target_shape
        siren_key, head_key = jr.split(key, 2)

        morphogen_fn = init_morphogen_fn(morphogen_type, morphogen_params)
        morphogen_size = morphogen_fn(8, 8).shape[0]
        input_size = max(1, morphogen_size)

        layers = []
        for i in range(siren_depth):
            siren_key, layer_key = jr.split(siren_key)
            layers.append(
                SineLayer(
                    in_features=input_size if i == 0 else siren_width,
                    out_features=siren_width,
                    gain=sine_gain if i == 0 else 1.0,
                    init_gain=sine_gain,
                    key=layer_key,
                )
            )

        self.target_shape = target_shape
        self.morphogen_fn = morphogen_fn
        self.layers = layers
        self.output_head = nn.Linear(
            in_features=siren_width,
            out_features=C,
            use_bias=True,
            key=head_key,
        )
        self.morphogen_noise = float(morphogen_noise)

    def __call__(self, input: Any = None, key: jax.Array | None = None, steps=None):
        C, H, W = self.target_shape
        morphogens = self.morphogen_fn(H, W)
        if morphogens.shape[0] == 0:
            grid = jnp.zeros((H * W, 1))
        else:
            grid = jnp.asarray(morphogens).transpose(1, 2, 0).reshape(H * W, -1)
            if self.morphogen_noise > 0.0:
                assert key is not None, "PRNG key is required when morphogen_noise > 0"
                grid = grid + jr.normal(key, grid.shape) * self.morphogen_noise

        def forward_point(x):
            for layer in self.layers:
                x = layer(x)
            return self.output_head(x)

        return jax.vmap(forward_point)(grid).reshape(H, W, C).transpose(2, 0, 1)

    def __str__(self) -> str:
        #NOTE: very illegible but essentially, pic the class name from the output of `type`
        return str(type(self)).split(' ')[-1].split('.')[-1][:-2]
