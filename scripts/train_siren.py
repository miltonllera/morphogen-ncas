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
from src.model.siren import SIREN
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
    dataset_path: Path | None,
    targets: list[str] | str,
    target_size: int,
    pad_width: int,
    morphogen_type: str | list[str],
    morphogen_params: dict | None,
    siren_width: int,
    siren_depth: int,
    sine_gain: float,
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
    morphogen_noise: float = 0.0,
    seed: int | None = None,
    *,
    run,
):
    config = {k: v for k, v in locals().items() if k != 'run'}
    config['model_type'] = 'siren'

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
    siren = SIREN(
        target_shape=input_shape,
        morphogen_type=morphogen_type,  # type: ignore
        morphogen_params=morphogen_params,
        siren_width=siren_width,
        siren_depth=siren_depth,
        sine_gain=sine_gain,
        morphogen_noise=morphogen_noise,
        key=jax_key,
    )

    param_count = sum(x.size for x in jax.tree.leaves(siren) if isinstance(x, jax.Array))
    _logger.info(f"Initialised model {str(siren)}. Number of parameters: {param_count}.")

    # Setting up training
    _logger.info("Setting up training...")
    if use_lr_schedule:
        schedule = cyclic_linear_schedule(
            min_lr=1e-7,
            max_lr=learning_rate,
            half_cycle_length=schedule_half_cycle,
            scale=cycle_scale
        )
    else:
        schedule = optax.constant_schedule(learning_rate)

    optim = optax.chain(
        # clipping
        optax.clip_by_block_rms(1.0),
        optax.sgd(schedule, nesterov=True, momentum=0.95)
    )
    opt_state = optim.init(eqx.filter(siren, eqx.is_array))

    def compute_loss(
        model: Callable,
        batch: tuple[Float[Array, "BSE"], Float[Array, "B4HW"]],
        key: jax.Array
    ) -> Float:
        inputs, _ = batch
        preds = jax.vmap(model)(inputs, jr.split(key, len(inputs)))
        return jnp.sum(optax.l2_loss(preds, inputs)) / len(inputs)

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
        max_steps_eval = lambda i, b: model(i, b)
        preds = jax.vmap(max_steps_eval)(inputs, jr.split(key, len(inputs)))
        loss = jnp.sum(optax.l2_loss(preds, inputs))
        return loss

    # Setting up checkpoint manager
    best_ckpt_mng = CheckpointManager(save_folder, mode='min', best_fn='val_mse', frozen=False)
    best_ckpt_mng.init_(reset=True)  # WARNING: This will erase the folder
    periodic_ckpt_mng = CheckpointManager(
        save_folder,
        save_freq=1,
        max_checkpoints=training_iters // val_freq
    )

    save_folder = Path(save_folder)
    (save_folder / 'config.json').write_text(json.dumps(config, indent=2, default=str))

    def plot_model_recons(model, suffix):
        inputs = np.stack([val_ds[i][0] for i in range(min(len(val_ds), 20))])
        recons = jax.vmap(model)(inputs, jr.split(jax_key, len(inputs)))
        fig = plot_examples(recons, w=4, format='NCHW')
        fig.savefig(save_folder / f"examples_{suffix}.png")  # type: ignore
        plt.close(fig)

    # Sharding
    batch_sharding, model_sharding = get_sharding_specs()
    if batch_sharding is not None:
        shard_batch = lambda b: filter_put(b, batch_sharding)
    else:
        shard_batch = lambda b: b

    if model_sharding is not None:
        siren = filter_put(siren, model_sharding)

    # Training
    _logger.info("Done. Training is starting...")

    for i, batch in zip(pbar := trange(training_iters), cycle(train_loader)):
        jax_key, step_key = jr.split(jax_key)
        siren, opt_state, train_loss = train_step(siren, opt_state, shard_batch(batch), step_key)
        train_loss, lr_at_step = train_loss.item(), schedule(i)
        pbar.set_postfix_str(
            f"iter: {i}; loss: {format_float(train_loss)}, lr: {format_float(lr_at_step)}"
        )
        run.log({"train_mse": train_loss, "lr": lr_at_step})

        if (i + 1) % val_freq == 0:
            val_loss, total_examples, val_key = 0.0, 0, step_key
            for batch in tqdm(val_loader, leave=False):
                val_key, step_key = jr.split(val_key)
                val_loss += val_step(siren, batch, step_key).item()
                total_examples += len(batch[0])
            val_loss /= total_examples
            best_ckpt_mng.save(i, siren, {'val_mse': val_loss})
            periodic_ckpt_mng.save(i, siren)
            plot_model_recons(siren, f"iter-{i}")
            run.log({"val_mse": val_loss})

    # Evaluating model
    _logger.info("Training completed. Evaluating best model...")
    periodic_ckpt_mng.manager.wait_until_finished()
    best_model = best_ckpt_mng.best_ckpt(siren)
    plot_model_recons(best_model, "best")
    _logger.info("Done. Script is terminating.")


if __name__ == "__main__":
    def maybe_string(s):
        s = str(s)
        return None if s == 'none' else s

    parser = argparse.ArgumentParser(description="Train SIREN model.")

    parser.add_argument(
        "--dataset_name",
        type=str,
        default='emojis',
        help="Name of the dataset."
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
        "--morphogen_type",
        type=str,
        nargs='+',
        default="directional",
        help="Morphogen pattern(s) used as input to the SIREN."
    )
    parser.add_argument(
        "--morphogen_params",
        type=json.loads,
        default=None,
        help="JSON string of morphogen parameters."
    )
    parser.add_argument(
        "--siren_width",
        type=int,
        default=64,
        help="Width of the SIREN model."
    )
    parser.add_argument(
        "--siren_depth",
        type=int,
        default=2,
        help="Depth of the SIREN model.",
    )
    parser.add_argument(
        "--sine_gain",
        type=float,
        default=30.0,
        help="Sine gain (omega_0) for the first SIREN layer.",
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
        default=1e-4,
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
        "--morphogen_noise",
        type=float,
        default=0.0,
        help="Standard deviation of Gaussian noise added to morphogen inputs. 0.0 disables noise."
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

