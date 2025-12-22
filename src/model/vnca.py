from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
from jax.image import resize
from typing import Callable, Literal
from jaxtyping import Float, Array

from src.nn.ca import run_ca
from src.nn.stochastic import DiagonalGaussian
from src.nn.perception import init_perception
from src.nn.update import init_update_fn, stochastic_update
from src.nn.morphogens import init_morphogen_fn


def upsample_image(image, factor, method="nearest"):
    in_shape = image.shape[1:]
    out_shape = tuple(s * factor for s in in_shape)
    return jax.vmap(lambda c: resize(c, out_shape, method))(image)


class HierarchicalNCA(eqx.Module):
    state_size: int
    encoder: Callable
    latent: DiagonalGaussian
    init_res: tuple[int, int]
    perception_fn: Callable
    update_fn_list: list[Callable]
    update_prob: float
    upsample_factor: int
    num_dev_steps: list[tuple[int, int]]

    def __init__(
        self,
        input_shape: tuple[int, int, int],
        encoder_backbone: Callable,
        latent_size: int = 64,
        nca_hidden_size: int | None = None,
        n_levels: int = 3,
        upsample_factor: int = 2,
        perception_type: Literal['sobel', 'sobel-with-laplace', 'learned'] = 'learned',
        morphogen_type: Literal[
            'gaussian',
            'directional',
            'sinusoidal',
            'mixed',
        ] | None = None,
        update_width: int = 128,
        update_depth: int = 1,
        update_prob: float = 0.5,
        num_dev_steps: tuple[int, int] = (8, 32),
        *,
        key
    ) -> None:
        super().__init__()
        conv_key, update_key, cond_key = jr.split(key, 3)
        state_size = (nca_hidden_size + 4) if nca_hidden_size is not None else latent_size

        # Init latent variable
        C, H, W = input_shape
        downsample_factor = (upsample_factor ** (n_levels -1))
        init_res = H // downsample_factor , W // downsample_factor

        encoder_output = encoder_backbone(jnp.zeros((C, H, W))).shape[0]
        latent = DiagonalGaussian(encoder_output, latent_size, cond_key)

        # perception
        perception_fn = init_perception(perception_type, state_size, key)
        perception_out_size = perception_fn(jnp.zeros((state_size, 8, 8)), key=conv_key).shape[0]

        # Update function
        morphogen_fn = init_morphogen_fn(morphogen_type)
        morphogen_size = morphogen_fn(8, 8).shape[0]
        morphogen_concat = eqx.nn.Lambda(lambda x: jnp.concat([x, morphogen_fn(*x.shape[1:])]))

        layer_input_size = perception_out_size + morphogen_size + state_size
        dummy_state = jnp.zeros((state_size, 8, 8))
        perception_out_size = perception_fn(dummy_state, key=conv_key).shape[0]

        # Update functions, one per level
        upf_list = [
            init_update_fn(
                layer_input_size,
                update_width,
                update_depth,
                state_size,
                morphogen_concat,
                update_key
            )
            for _ in range(n_levels)
        ]

        # Update steps per level; deeper levels have more steps since they have more cells
        dev_step_prog = np.geomspace(
            num_dev_steps[0],
            num_dev_steps[1],
            n_levels + 1,
            dtype=np.int32
        )
        dev_step_list = [
            (dev_step_prog[i].item(), dev_step_prog[i+1].item()) for i in range(n_levels)
        ]

        self.state_size = state_size
        self.encoder = encoder_backbone
        self.latent = latent
        self.init_res = init_res
        self.perception_fn = perception_fn
        self.update_fn_list = upf_list
        self.update_prob = update_prob
        self.upsample_factor = upsample_factor
        self.num_dev_steps = dev_step_list

    def __call__(
        self,
        input: Float[Array, "C H W"],
        key: jax.Array,
        steps: tuple[int, int] | None = None,
        sample_latent: bool = True,
    ):
        z = self.latent(self.encoder(input), key, sample=sample_latent)
        init_state = jnp.tile(z[:, None, None], (1, *self.init_res))

        perception_fn = lambda x, s, k: self.perception_fn(x, k=k)

        all_dev_paths = []
        _run_ca = partial(run_ca, perception_fn=perception_fn, conditioning_fn=lambda x, *, k: 0.0)

        for i in range(len(self.update_fn_list)):
            def update_fn(cell_states, perception, key):
                update_mask = stochastic_update(cell_states.shape, self.update_prob, key)
                new_states = cell_states + self.update_fn_list[i](perception) * update_mask
                return new_states

            ca_key, key = jr.split(key)
            level_steps = self.num_dev_steps[i] if steps is None else steps[i]
            x, dev_path = _run_ca(init_state, update_fn=update_fn, n_steps=level_steps, key=ca_key)
            if i < len(self.update_fn_list) - 1:
                init_state = upsample_image(x, self.upsample_factor, "nearest")
            all_dev_paths.append(dev_path)

        return x[:4], all_dev_paths

    def __str__(self) -> str:
        #NOTE: very illegible but essentially, pic the class name from the output of `type`
        return str(type(self)).split(' ')[-1].split('.')[-1][:-2]

