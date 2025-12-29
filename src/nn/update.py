import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
import equinox.nn as nn
from jaxtyping import Float, Array


def stochastic_update(state_shape: tuple[int, ...], update_prob: float, key: jax.Array):
    _, H, W = state_shape
    return jnp.floor(jr.uniform(key, (1, H, W)) + update_prob)


def max_pool_alive(state: Float[Array, "C H W"], alive_index, alive_threshold):
    alive_value = jnp.pad(state[alive_index], pad_width=(1, 1), mode='wrap')[None]
    max_alive = nn.MaxPool2d(kernel_size=3, padding=0)(alive_value)
    return (max_alive  > alive_threshold)


def init_update_fn(
    perception_size: int,
    update_width: int,
    update_depth: int,
    state_size: int,
    key: jax.Array,
):
    conv_key, update_key = jr.split(key)
    layers: list[eqx.Module] = []

    layer_input_size = perception_size
    for _ in range(update_depth):
        update_key, conv_key = jr.split(update_key)
        layers.extend([
            nn.Conv2d(layer_input_size, update_width, kernel_size=1, key=conv_key),
            nn.Lambda(jax.nn.relu),
        ])
        layer_input_size = update_width

    layers.append(
        nn.Conv2d(layer_input_size, state_size, kernel_size=1, use_bias=False, key=update_key)
    )

    layers[-1] = eqx.tree_at(
        where=lambda l: l.weight,
        pytree=layers[-1],
        replace_fn=lambda w: jnp.zeros_like(w)
    )

    return nn.Sequential(layers)  # type: ignore
