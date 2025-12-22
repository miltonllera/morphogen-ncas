import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
from typing import Callable, Literal
from jaxtyping import Float, Array

from src.nn.ca import run_ca, State
from src.nn.perception import init_perception
from src.nn.morphogens import init_morphogen_fn
from src.nn.update import init_update_fn, max_pool_alive, stochastic_update
from src.nn.conditioning import LinearConditioning


class NCA(eqx.Module):
    state_size: int
    autoencoder: Callable
    perception_fn: Callable
    update_fn: Callable
    update_prob: float
    conditioning_fn: Callable
    conditioning_mode: str
    alive_index: int | None
    alive_threshold: float
    num_dev_steps: tuple[int, int]

    def __init__(
        self,
        values_per_factor: list[int],
        hidden_size,
        autoencoder: Callable,
        perception_type: Literal['sobel', 'sobel-with-laplace', 'learned'] = 'sobel-with-laplace',
        morphogen_type: Literal[
            'gaussian',
            'directional',
            'sinusoidal',
            'mixed',
        ] | None = 'mixed',
        update_width: int = 128,
        update_depth: int = 1,
        update_prob: float = 0.5,
        alive_index: int | None = 3,
        alive_threshold: float = 0.1,
        conditioning_mode: Literal['additive', 'concat'] = "additive",
        num_dev_steps = (48, 96),
        *,
        key
    ) -> None:
        super().__init__()
        assert conditioning_mode == 'additive' or conditioning_mode == 'concat'

        state_size = hidden_size + 4
        conv_key, update_key, cond_key = jr.split(key, 3)

        conditioning_fn = LinearConditioning(
            state_size,
            autoencoder.latent_size,
            alive_index,
            alive_threshold,
            key=cond_key
        )

        perception_fn = init_perception(perception_type, state_size, key)
        dummy_state = jnp.zeros((state_size, 8, 8))
        perception_out_size = perception_fn(dummy_state, key=conv_key).shape[0]

        morphogen_fn = init_morphogen_fn(morphogen_type)
        morphogen_size = morphogen_fn(8, 8).shape[0]
        morphogen_concat = eqx.nn.Lambda(lambda x: jnp.concat([x, morphogen_fn(*x.shape[1:])]))

        layer_input_size = (
            perception_out_size + morphogen_size + state_size * (conditioning_mode == 'concat')
        )

        update_fn = init_update_fn(
            layer_input_size, update_width, update_depth, state_size, morphogen_concat, update_key
        )

        self.state_size = state_size
        self.perception_fn = perception_fn
        self.update_fn = update_fn
        self.update_prob = update_prob
        self.autoencoder = autoencoder
        self.conditioning_fn = conditioning_fn
        self.conditioning_mode = conditioning_mode
        self.alive_index = alive_index
        self.alive_threshold = alive_threshold
        self.num_dev_steps = num_dev_steps

    def __call__(self, init_state: State, prompt: Float[Array, "E"], key: jax.Array, steps=None):
        def conditioning_fn(x, *, key):
            x = x.reshape(init_state.shape[0], -1)
            x = jax.vmap(self.conditioning_fn, in_axes=(1, None), out_axes=1)(
                x, prompt, key=jr.split(key, x.shape[-1])
            )
            return x.reshape(-1, *init_state.shape[-2:])

        def perception_fn(cell_states, conditioning_vector, key):
            if self.conditioning_mode == 'additive':
                perception = self.perception_fn(cell_states + conditioning_vector, key=key)
            else:
                perception = self.perception_fn(cell_states, key=key)
                perception = jnp.concat([perception, conditioning_vector])
            return perception

        def update_fn(cell_states, perception, key):
            update_mask = stochastic_update(cell_states.shape, self.update_prob, key)
            new_states = cell_states + self.update_fn(perception) * update_mask
            if self.alive_index is not None:
                pre_alive = max_pool_alive(cell_states, self.alive_index, self.alive_threshold)
                post_alive = max_pool_alive(new_states, self.alive_index, self.alive_threshold)
                new_states = new_states * pre_alive * post_alive
            return new_states

        x, dev_path = run_ca(
            init_state, perception_fn, update_fn, conditioning_fn, self.num_dev_steps, key
        )
        return x[:3], dev_path

    def __str__(self) -> str:
        #NOTE: very illegible but essentially, pic the class name from the output of `type`
        return str(type(self)).split(' ')[-1].split('.')[-1][:-2]

