import argparse
import json
import logging
from pathlib import Path

import numpy as np
import jax
import jax.random as jr
import jax.numpy as jnp
import equinox as eqx
import optax
import matplotlib.pyplot as plt
from grain import DataLoader
from grain.samplers import IndexSampler
from grain.transforms import Batch
from tqdm import tqdm, trange
from typing import Callable
from jaxtyping import Array, Float, PyTree

from src.dataset.flags import FlagDataset
from src.dataset.emojis import EmojiDataset
from src.model.nca import NCA
from src.training.checkpoint import CheckpointManager
from src.training.scheduler import cyclic_linear_schedule
from src.visualisation.utils import plot_examples
from src.utils.core import (
    cycle,
    filter_put,
    format_float,
    get_sharding_specs,
    init_wandb,
    seed_everything,
)


logging.basicConfig(level=logging.INFO)
_logger = logging.getLogger(__name__)
_logger.setLevel(logging.INFO)


def main(
    dataset_name: str,
    dataset_path: Path,
    targets: list[str] | str,
    target_size: int,
    pad_width: int,
    hidden_state: int,
    init_type: str,
    perception_type: str,
    morphogen_type: str | list[str],
    morphogen_params: dict | None,
    update_width: int,
    update_depth: int,
    update_prob: float,
    dev_steps: tuple[int, ...],
    growing: bool,
    batch_size: int,
    training_iters: int,
    val_freq: int,
    val_ratio: float,
    val_batch_size: int | None,
    learning_rate: float,
    use_lr_schedule: bool = False,
    schedule_half_cycle: int = 2000,
    cycle_scale: float = 1.0,
    save_folder: str | Path = 'data/logs/temp',
    decay_t_min: float = 0.0,
    decay_tau: float | None = None,
    morphogen_noise: float = 0.0,
    morphogen_noise_mode: str = 'step',
    seed: int | None = None,
    *,
    run,
):
    config = {k: v for k, v in locals().items() if k != 'run'}
    config['model_type'] = 'nca'

    # setup
    rng, jax_key = seed_everything(seed)

    # Loading dataset
    _logger.info("Loading dataset...")

    if dataset_name == 'flags':
        target_shape = target_size, target_size
        train_ds = val_ds = FlagDataset(targets, target_shape)
    elif dataset_name == 'emojis':
        target_shape = target_size, target_size
        pad_shape = pad_width, pad_width
        train_ds = val_ds = EmojiDataset(dataset_path, targets, target_shape, pad_shape)
    else:
        raise NotImplementedError()

    train_loader = DataLoader(
        data_source=train_ds,
        operations=[Batch(batch_size, drop_remainder=True)],
        sampler=IndexSampler(len(train_ds), shuffle=True, seed=rng.choice(2 ** 32 - 1))
    )

    val_loader = DataLoader(
        data_source=val_ds,
        operations=[Batch(1)],
        sampler=IndexSampler(len(val_ds), shuffle=False, num_epochs=1)
    )

    # Initializing model
    _logger.info("Done. Initialising model...")

    input_shape = train_ds.input_shape
    nca = NCA(
        n_targets=len(train_ds),
        target_shape=input_shape,
        hidden_size=hidden_state,
        init_type=init_type, # type: ignore
        perception_type=perception_type,  # type: ignore
        morphogen_type=morphogen_type,  # type: ignore
        morphogen_params=morphogen_params,
        update_width=update_width,
        update_depth=update_depth,
        update_prob=update_prob,
        alive_index=3 if growing else None,
        num_dev_steps=dev_steps if len(dev_steps) == 2 else dev_steps[0],
        decay_t_min=decay_t_min,
        decay_tau=decay_tau,
        morphogen_noise=morphogen_noise,
        morphogen_noise_mode=morphogen_noise_mode,  # type: ignore
        key=jax_key,
    )

    param_count = sum(x.size for x in jax.tree.leaves(nca) if isinstance(x, jax.Array))
    _logger.info(f"Initialised model {str(nca)}. Number of parameters: {param_count}.")

    # Setting up training
    _logger.info("Setting up training...")
    if use_lr_schedule:
        # schedule = cyclic_linear_schedule(
        #     min_lr=1e-7,
        #     max_lr=learning_rate,
        #     half_cycle_length=schedule_half_cycle,
        #     scale=cycle_scale
        # )
        schedule = optax.cosine_decay_schedule(learning_rate, training_iters // 2)
    else:
        schedule = optax.constant_schedule(learning_rate)

    optim = optax.chain(
        # clipping
        optax.clip_by_block_rms(1.0),
        optax.sgd(schedule, nesterov=True, momentum=0.9)
        # optax.adam(schedule, b1=0.95, b2=0.9995)
    )
    opt_state = optim.init(eqx.filter(nca, eqx.is_array))

    def compute_loss(
        model: Callable,
        batch: tuple[Float[Array, "BSE"], Float[Array, "B4HW"]],
        key: jax.Array
    ) -> Float:
        inputs, _ = batch
        # preds, _ = jax.vmap(model)(inputs, jr.split(key, len(inputs)))
        # return jnp.sum(optax.l2_loss(preds, inputs)) / len(inputs)
        preds, dev_path = jax.vmap(model)(inputs, jr.split(key, len(inputs)))
        B, S = dev_path.shape[:2]
        min_s = dev_steps[0]
        targets = np.repeat(inputs[:, None], repeats=S - min_s, axis=1)
        return jnp.sum(optax.l2_loss(dev_path[:, min_s:, :4], targets)) / (B * S)

    @eqx.filter_jit(donate='all')
    def train_step(
        model: PyTree,
        opt_state: PyTree,
        batch: tuple[Float[Array, "BSE"], Float[Array, "B4HW"]],
        key: jax.Array,
    ) -> tuple[PyTree, PyTree, Float]:
        loss_value, grads = eqx.filter_value_and_grad(compute_loss)(model, batch, key)
        updates, opt_state = optim.update(grads, opt_state, eqx.filter(model, eqx.is_array))
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss_value

    @eqx.filter_jit(donate='all-except-first')
    def val_step(
        model: PyTree,
        batch: tuple[Float[Array, "BSE"], Float[Array, "B4HW"]],
        key: jax.Array
    ) -> Float:
        inputs, _ = batch
        max_dev_steps = max(dev_steps) if isinstance(dev_steps, (tuple, list)) else dev_steps
        max_steps_eval = lambda i, k: model(i, k, steps=max_dev_steps)
        preds, dev_path = jax.vmap(max_steps_eval)(inputs, jr.split(key, len(inputs)))
        loss = jnp.sum(optax.l2_loss(preds, inputs))
        return loss

    # Setting up checkpoint manager
    best_ckpt_mng = CheckpointManager(save_folder, mode='min', best_fn='val_mse', frozen=False)
    best_ckpt_mng.init_(reset=True)  # WARNING: This will erase the folder
    # periodic_ckpt_mng = CheckpointManager(
    #     save_folder,
    #     save_freq=1,
    #     max_checkpoints=training_iters // val_freq
    # )

    save_folder = Path(save_folder)
    (save_folder / 'config.json').write_text(json.dumps(config, indent=2, default=str))

    def plot_model_recons(model, suffix):
        inputs = np.stack([val_ds[i][0] for i in range(min(len(val_ds), 20))])
        recons, dev_path = jax.vmap(model)(inputs, jr.split(jax_key, len(inputs)))
        fig = plot_examples(recons, w=5, format='NCHW')
        fig.savefig(save_folder / f"examples_{suffix}.png")  # type: ignore
        plt.close(fig)
        plt.close(fig)

    # Sharding
    batch_sharding, model_sharding = get_sharding_specs()
    if batch_sharding is not None:
        shard_batch = lambda b: filter_put(b, batch_sharding)
    else:
        shard_batch = lambda b: b

    if model_sharding is not None:
        nca = filter_put(nca, model_sharding)

    # Training
    _logger.info("Done. Training is starting...")

    for i, batch in zip(pbar := trange(training_iters), cycle(train_loader)):
        jax_key, step_key = jr.split(jax_key)
        nca, opt_state, train_loss = train_step(nca, opt_state, shard_batch(batch), step_key)
        train_loss, lr_at_step = train_loss.item(), schedule(i)
        pbar.set_postfix_str(
            f"iter: {i}; loss: {format_float(train_loss)}, lr: {format_float(lr_at_step)}"
        )
        run.log({"train_mse": train_loss, "lr": lr_at_step})

        if (i + 1) % val_freq == 0:
            val_loss, total_examples, val_key = 0.0, 0, step_key
            for batch in tqdm(val_loader, leave=False):
                val_key, step_key = jr.split(val_key)
                val_loss += val_step(nca, batch, step_key).item()
                total_examples += len(batch[0])
            val_loss /= total_examples
            best_ckpt_mng.save(i, nca, {'val_mse': val_loss})
            # periodic_ckpt_mng.save(i, nca)
            # plot_model_recons(nca, f"iter-{i}")
            run.log({"val_mse": val_loss})

    # Evaluating model
    _logger.info("Training completed. Evaluating best model...")
    save_folder = Path(save_folder)
    # periodic_ckpt_mng.manager.wait_until_finished()
    best_model = best_ckpt_mng.best_ckpt(nca)
    plot_model_recons(best_model, "best")
    _logger.info("Done. Script is terminating.")


if __name__ == "__main__":
    def maybe_string(s):
        s = str(s)
        return None if s == 'none' else s

    parser = argparse.ArgumentParser(description="Train NCA model.")

    parser.add_argument(
        "--dataset_name",
        type=str,
        default='flags',
        help="Path to the dataset file."
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=None,
        help="Path to the dataset folder."
    )
    parser.add_argument(
        "--targets",
        type=str,
        nargs='+',
        default='all',
    )
    parser.add_argument(
        "--target_size",
        type=int,
        default=40,
    )
    parser.add_argument(
        "--pad_width",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--hidden_state",
        type=int,
        default=12,
        help="Number of hideen units in the NCA."
    )
    parser.add_argument(
        "--perception_type",
        type=str,
        default="sobel-with-laplace",
        help="Perception function used in the NCA."
    )
    parser.add_argument(
        "--morphogen_type",
        type=str,
        nargs='+',
        default="mixed",
        help="Morphogen pattern(s) used in the NCA. "
            "Pass multiple types to combine them (e.g. --morphogen_type gaussian sinusoidal)."
    )
    parser.add_argument(
        "--morphogen_params",
        type=json.loads,
        default=None,
        help="JSON string of morphogen parameters. For a single morphogen type, pass params directly "
            '(e.g. \'{"sigma": 2.0}\'). For multiple types, pass a dict keyed by morphogen name '
            "(e.g. '{\"gaussian\": {\"sigma\": 2.0}, \"sinusoidal\": {\"channels\": 6}}')."
    )
    parser.add_argument(
        "--init_type",
        type=str,
        default='central',
        help="Function to intialise the NCA state."
    )
    parser.add_argument(
        "--update_width",
        type=int,
        default=128,
        help="Width of the update MLP in the NCA model. " \
            "If None, it will be set to 4 times the token dimension."
    )
    parser.add_argument(
        "--update_depth",
        type=int,
        default=1,
        help="Depth of the update layers in the NCA model."
    )
    parser.add_argument(
        "--update_prob",
        type=float,
        default=1.0,
        help="Update probability."
    )
    parser.add_argument(
        "--dev_steps",
        type=int,
        nargs="*",
        default=10,
        help="Depth of the update layers in the NCA model."
    )
    parser.add_argument(
        "--growing",
        action='store_true',
    )
    parser.add_argument(
        "--batch_size", "--bs",
        type=int,
        default=4,
        help="Batch size for training."
    )
    parser.add_argument(
        "--training_iters", "--ti",
        type=int,
        default=20_000,
        help="Number of training iterations."
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.1,
        help="Ratio of validation samples used"
    )
    parser.add_argument(
        "--val_freq",
        type=int,
        default=100,
        help="Frequency (in iterations) of validation loops."
    )
    parser.add_argument(
        "--val_batch_size",
        type=int,
        default=None,
        help="Batch size for validation. If None, it will be set to training batch size."
    )
    parser.add_argument(
        "--learning_rate", "--lr",
        type=float,
        default=1e-5,
        help="Learning rate for the optimizer."
    )
    parser.add_argument(
        "--use_lr_schedule",
        action='store_true',
        help="Whether to use a learning rate schedule."
    )
    parser.add_argument(
        "--schedule_half_cycle",
        type=int,
        default=2000,
        help="Duration of half a cycle of the linear schedule."
    )
    parser.add_argument(
        "--cycle_scale",
        type=float,
        help="Scaling value for the learning rate after each cycle. A value of 1.0 produces " \
            " a triangular schedule. A value of 0.5, the trinagular2 mode"
    )
    parser.add_argument(
        "--save_folder",
        type=Path,
        default='data/logs/temp',
        help="Folder to save the training logs and model checkpoints."
    )
    parser.add_argument(
        "--decay_t_min",
        type=float,
        default=0.0,
        help="Step t_min at which morphogen temporal decay begins."
    )
    parser.add_argument(
        "--decay_tau",
        type=float,
        default=None,
        help="Time constant tau for morphogen temporal decay exp(-(t - t_min)/tau). None disables temporal decay."
    )
    parser.add_argument(
        "--morphogen_noise",
        type=float,
        default=0.0,
        help="Standard deviation of Gaussian noise added to morphogen fields. 0.0 disables noise."
    )
    parser.add_argument(
        "--morphogen_noise_mode",
        type=str,
        choices=["step", "static"],
        default="step",
        help="Whether morphogen noise is resampled each step ('step') or held fixed per rollout ('static')."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed."
    )
    parser.add_argument(
        "--debug",
        action='store_true',
        default=False,
    )

    args = vars(parser.parse_args())

    # Unwrap single morphogen type from list
    if isinstance(args['morphogen_type'], list) and len(args['morphogen_type']) == 1:
        args['morphogen_type'] = args['morphogen_type'][0]

    if args.pop('debug'):
        args['save_folder'] = "data/logs/temp"
        wandb_mode = 'disabled'
        _logger.info("Running in debug mode. No logging to wandb.")
    else:
        wandb_mode = 'online'

    with init_wandb(mode=wandb_mode, **args) as run:
        main(**args, run=run)

