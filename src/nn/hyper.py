from functools import partial
import jax
import jax.numpy as jnp
import jax.tree as tree
import equinox as eqx
import equinox.nn as nn
from jax import flatten_util
from typing import Callable
from jaxtyping import PyTree, Float


def make_weight_mask(template):
    """
    Create pytree mask which is True if the parameter is matrix and False if it is a vector
    """
    return tree.map(lambda x: hasattr(x, 'ndim') and x.ndim == 4, template)


def get_apply_fn(model, filter):
    _, unravel_fn = flatten_util.ravel_pytree(eqx.filter(model, filter_spec=filter))
    def apply_deltas(params, deltas):
        updatable, rest = eqx.partition(params, filter_spec=filter)
        flat_params, _ = flatten_util.ravel_pytree(updatable)
        flat_params = flat_params + deltas
        return eqx.combine(unravel_fn(flat_params), rest)
    return apply_deltas


class HyperNetwork(eqx.Module):
    mlp: nn.Sequential
    # weight_scale: Float
    use_norm: bool
    unravel_params: Callable

    def __init__(
        self,
        embedding_dim: int,
        target_template: PyTree,
        mlp_depth: int = 1,
        mlp_width: int | None = None,
        activation_fn: Callable = jax.nn.relu,
        weight_scale: float = 0.1,
        use_norm: bool = True,
        *,
        key
    ):
        flat, self.unravel_params = flatten_util.ravel_pytree(target_template)

        if mlp_width is None:
            mlp_width = embedding_dim

        mlp = nn.MLP(
            in_size=embedding_dim,
            out_size=len(flat),
            width_size=mlp_width,
            depth=mlp_depth,
            activation=jax.nn.relu,
            use_final_bias=False,  # the biases are the target network's parameters
            # final_activation=partial(jnp.clip, min=-10, max=10),  # limit the range of the deltas
            # final_activation=lambda x: weight_scale * x,  # limit the range of the deltas
            key=key,
        )

        self.mlp = eqx.tree_at(
            where=lambda m: m.layers[-1].weight,
            pytree=mlp,
            replace_fn=lambda w: jnp.zeros_like(w)
        )
        self.use_norm = use_norm
        # self.weight_scale = jnp.asarray([weight_scale])

    def __call__(self, z, unravel=True):
        deltas = self.mlp(z)
        # deltas, g = deltas[:-1], deltas[-1]
        if self.use_norm:
            deltas = deltas / jnp.linalg.norm(deltas + 1e-6)
        if unravel:
            deltas = self.unravel_params(deltas)
        return deltas

