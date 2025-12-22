import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
import equinox.nn as nn
from typing import Callable, Literal


def gain_sine(gain):
    return lambda x: jnp.sin(gain * x)


def get_modulated_init(freq=1.0):
    def init_fn(key, l):
        init_ = jax.nn.initializers.variance_scaling(
            6.0 / (freq * freq),
            mode='fan_in',
            distribution='uniform',
        )

        l = eqx.tree_at(
            where=lambda l: l.weight,
            pytree=l,
            replace_fn=lambda w: init_(key, w.shape)
        )

        l = eqx.tree_at(
            pytree=l,
            where=lambda l: l.bias,
            replace_fn= lambda b: jnp.zeros_like(b)
        )

        return l
    return init_fn


class ModulatedLayer(eqx.Module):
    linear: nn.Linear
    activation_fn: Callable

    def __init__(
        self,
        in_features: int,
        out_features: int,
        activation_fn: Callable = gain_sine(1.0),
        init_fn: Callable = get_modulated_init(1.0),
        *,
        key
    ):
        super().__init__()
        self.linear = init_fn(key, nn.Linear(
            in_features=in_features,
            out_features=out_features,
            use_bias=True,
            key=key
        ))
        self.activation_fn = activation_fn

    def __call__(self, inputs: jnp.ndarray, shift_mod, scale_mod):
        x = self.linear(inputs)
        return scale_mod * self.activation_fn(x + shift_mod)


class ModulatedStack(eqx.Module):
    """
    Stack of modulated SIREN layers. The vanilla layers are described in:
        https://arxiv.org/pdf/2006.09661

    For details on why the initialization for the weight matrices and gains are defined as
    they are, see Appendix 1, but essentially:
        1. Use high gain for the first layer to match the input signal.
        2. Sample weights so that inputs are normally distributed and outputs arcsin distributed.
        3. Use the same initialization for all layers since it speeds up training,
        4. It is not necessary to use high gain beyond the first layer.

    """
    layers: list[ModulatedLayer]

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int=2,
        sine_gain: float = 30.0,
        *,
        key
    ):
        super().__init__()

        gain_init = get_modulated_init(sine_gain)
        layers = []
        for i in range(num_layers):
            key, layer_key = jr.split(key)
            layers.append(
                ModulatedLayer(
                    in_features=input_size if i == 0 else hidden_size,
                    out_features=hidden_size,
                    activation_fn=gain_sine(sine_gain if i == 0 else 1.0),
                    init_fn=get_modulated_init(1.0) if i == 0 else gain_init,
                    key=layer_key,
                ))
        self.layers = layers

    @property
    def num_mod_layers(self):
        return len(self.layers) - 1

    def __len__(self):
        return len(self.layers)

    def __call__(self, inputs: jax.Array, shift_mod: list[jax.Array], scale_mod: list[jax.Array]):
        x = inputs
        for layer, sh, sc in zip(self.layers, shift_mod, scale_mod):
            x = layer(x, sh, sc)
        return x


class ModulatedSIREN(eqx.Module):
    modulated_stack: ModulatedStack
    modulation_layers: tuple[nn.Linear, ...]
    output_head: nn.Linear
    modulation_type: str

    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_size: int,
        depth: int,
        latent_size: int,
        gain: float = 30.0,
        modulation_type: Literal['scale', 'shift', 'both'] = 'scale',
        *,
        key,
    ):
        siren_key, modulator_key, linear_key = jr.split(key, 3)
        self.modulation_type = modulation_type
        self.modulated_stack = ModulatedStack(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=depth,
            sine_gain=gain,
            key=siren_key
        )

        self.modulation_layers = nn.MLP(
            in_size=latent_size,
            out_size=1,  # doesn't matter because we are discarding the last layer
            width_size=((modulation_type == 'both') + 1) * hidden_size,
            depth=depth,
            activation=jax.nn.relu,
            key=modulator_key,
        ).layers[:-1]

        self.output_head = nn.Linear(
            in_features=hidden_size,
            out_features=output_size,
            use_bias=False,
            key=linear_key,
        )

    def __call__(self, inputs, z, key):
        h, shift_mod, scale_mod = z, [], []
        for m in self.modulation_layers:
            h = jax.nn.relu(m(h))
            if self.modulation_type == 'both':
                sh, sc = jnp.split(h, 2)
            elif self.modulation_type == 'scale':
                sc, sh = h, jnp.zeros_like(h)
            else:
                sh, sc = h, jnp.ones_like(h)
            shift_mod.append(sh)
            scale_mod.append(sc)

        x = jax.vmap(self.modulated_stack, in_axes=(0, None, None))(
            inputs, shift_mod, scale_mod
        )
        return jax.vmap(self.output_head)(x)
