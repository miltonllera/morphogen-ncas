import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
import equinox.nn as nn
from functools import partial
from typing import Any, Callable, Literal
from jaxtyping import Int

from src.nn.ca import run_ca
from src.nn.seeding import get_init_fn
from src.nn.perception import init_perception
from src.nn.morphogens import MORPHOGEN_TYPES, init_morphogen_fn
from src.nn.update import init_update_fn, max_pool_alive, stochastic_update


class NCA(eqx.Module):
    state_size: int
    morphogen_size: int
    n_targets: int
    target_shape: tuple[int, int, int]
    init_fn: Callable
    perception_fn: Callable
    morphogen_fn: Callable
    update_fn: Callable
    update_prob: float
    conditioning_fn: Callable
    conditioning_mode: str
    alive_index: int | None
    alive_threshold: float
    num_dev_steps: tuple[int, int]
    decay_t_min: float
    decay_tau: float | None
    morphogen_noise: float
    morphogen_noise_mode: Literal['step', 'static']

    def __init__(
        self,
        n_targets: int,
        target_shape: tuple[int, int, int],
        hidden_size,
        perception_type: Literal[
            'none',
            'identity',
            'sobel',
            'sobel-with-laplace',
            'learned',
            'laplace-wrapped',
            'laplace-same-inout',
            'laplace-same-cardinal',
        ] = 'sobel-with-laplace',
        morphogen_type: MORPHOGEN_TYPES | list[MORPHOGEN_TYPES] | None = 'mixed',
        morphogen_params: dict[str, Any] | None = None,
        init_type: str = 'central',
        update_width: int = 128,
        update_depth: int = 1,
        update_prob: float = 0.5,
        alive_index: int | None = 3,
        alive_threshold: float = 0.1,
        conditioning_mode: Literal['additive', 'concat'] = "additive",
        num_dev_steps = (48, 96),
        decay_t_min: float = 0.0,
        decay_tau: float | None = None,
        morphogen_noise: float = 0.0,
        morphogen_noise_mode: Literal['step', 'static'] = 'step',
        *,
        key
    ) -> None:
        super().__init__()
        assert .0 < update_prob <= 1.
        assert conditioning_mode == 'additive' or conditioning_mode == 'concat'
        assert morphogen_noise >= 0.0
        assert morphogen_noise_mode in ('step', 'static')

        state_size = hidden_size + 4
        conv_key, update_key = jr.split(key)

        if n_targets > 1:
            conditioning_fn = nn.Embedding(n_targets, state_size, key=key)
        else:
            conditioning_fn = lambda x: jnp.asarray([0.0])
            conditioning_mode = 'additive'  # if there is only one target we just add the 0.

        perception_fn = init_perception(perception_type, state_size, key)
        dummy_state = jnp.zeros((state_size, 8, 8))
        perception_out_size = perception_fn(dummy_state, key=conv_key).shape[0]

        morphogen_fn = init_morphogen_fn(morphogen_type, morphogen_params)
        morphogen_size = morphogen_fn(8, 8).shape[0]
        morphogen_concat = eqx.nn.Lambda(lambda x: jnp.concat([x, morphogen_fn(*x.shape[1:])]))

        layer_input_size = (
            perception_out_size + morphogen_size + state_size * (conditioning_mode == 'concat')
        )

        update_fn = init_update_fn(
            layer_input_size, update_width, update_depth, state_size, update_key
        )

        self.n_targets = n_targets
        self.state_size = state_size
        self.morphogen_size = morphogen_size
        self.target_shape = target_shape
        self.init_fn = partial(get_init_fn(init_type), shape=(state_size, *target_shape[1:]))
        self.perception_fn = perception_fn
        self.morphogen_fn = morphogen_concat
        self.update_fn = update_fn
        self.update_prob = update_prob
        self.conditioning_fn = conditioning_fn
        self.conditioning_mode = conditioning_mode
        self.alive_index = alive_index
        self.alive_threshold = alive_threshold
        self.num_dev_steps = num_dev_steps
        self.decay_t_min = float(decay_t_min)
        self.decay_tau = float(decay_tau) if decay_tau is not None else None
        self.morphogen_noise = float(morphogen_noise)
        self.morphogen_noise_mode = morphogen_noise_mode

    def __call__(
        self,
        input: Int,
        key: jax.Array,
        steps=None,
    ):
        def conditioning_fn(x, *, key):
            z = self.conditioning_fn(input)
            return jnp.tile(z[..., None, None], (1, *self.target_shape[1:]))

        def perception_fn(cell_states, conditioning_vector, key):
            if self.conditioning_mode == 'additive':
                perception = self.perception_fn(cell_states + conditioning_vector, key=key)
            else:
                perception = self.perception_fn(cell_states, key=key)
                perception = jnp.concat([perception, conditioning_vector])
            return perception

        if self.morphogen_noise > 0.0 and self.morphogen_size > 0 and self.morphogen_noise_mode == 'static':
            static_noise_key, key = jr.split(key)
            static_noise = jr.normal(
                static_noise_key, (self.morphogen_size, *self.target_shape[1:])
            ) * self.morphogen_noise
        else:
            static_noise = None

        def morphogen_fn(perception, key, step=0):
            x = self.morphogen_fn(perception)
            if self.morphogen_size > 0:
                if self.decay_tau is not None:
                    t = jnp.asarray(step, dtype=jnp.float32)
                    decay = jnp.exp(-jnp.maximum(0.0, t - self.decay_t_min) / self.decay_tau)
                    x = x.at[-self.morphogen_size:].multiply(decay)
                if self.morphogen_noise > 0.0:
                    if static_noise is not None:
                        noise = static_noise
                    else:
                        noise = jr.normal(key, x[-self.morphogen_size:].shape) * self.morphogen_noise
                    x = x.at[-self.morphogen_size:].add(noise)
            return x

        def update_fn(cell_states, perception, key, step=0):
            if self.morphogen_noise > 0.0 and self.morphogen_size > 0 and self.morphogen_noise_mode == 'step':
                m_key, u_key = jr.split(key)
            else:
                m_key, u_key = key, key
            perception = morphogen_fn(perception, m_key, step)
            update_mask = stochastic_update(cell_states.shape, self.update_prob, u_key)
            delta = self.update_fn(perception)
            new_states = cell_states + delta * update_mask
            if self.alive_index is not None:
                pre_alive = max_pool_alive(cell_states, self.alive_index, self.alive_threshold)
                post_alive = max_pool_alive(new_states, self.alive_index, self.alive_threshold)
                new_states = new_states * pre_alive * post_alive
            return new_states

        init_state = self.init_fn(key=key)
        num_dev_steps = self.num_dev_steps if steps is None else steps
        x, dev_path = run_ca(
            init_state, perception_fn, update_fn, conditioning_fn, num_dev_steps, key
        )
        return x[:self.target_shape[0]], dev_path

    def __str__(self) -> str:
        #NOTE: very illegible but essentially, pic the class name from the output of `type`
        return str(type(self)).split(' ')[-1].split('.')[-1][:-2]
