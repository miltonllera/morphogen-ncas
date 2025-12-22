import argparse
import logging
from pathlib import Path

import numpy as np
import jax
import jax.random as jr
import jax.numpy as jnp
import equinox as eqx
import optax
from grain import DataLoader
from grain.samplers import IndexSampler
from grain.transforms import Batch
from tqdm import tqdm, trange
from typing import Callable
from jaxtyping import Array, Float, PyTree

from src.dataset.flags import FlagDataset
from src.model.pm_nca import SIREN_NCA
from src.nn.backbone import init_backbone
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
    latent_size: int,
    siren_width: int,
    siren_depth: int,
    hidden_state: int,
    update_width: int,
    update_depth: int,
    dev_steps: int | tuple[int, int],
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
    seed: int | None = None,
    *,
    run,
):
    # setup
    rng, jax_key = seed_everything(seed)

    # Loading dataset
    _logger.info("Loading dataset...")

    if dataset_name == 'flags':
        dataset = FlagDataset('all', (32, 32))
    else:
        raise NotImplementedError()

    train_loader = DataLoader(
        data_source=dataset,
        operations=[Batch(batch_size, drop_remainder=True)],
        sampler=IndexSampler(len(dataset), shuffle=True, seed=rng.choice(2 ** 32 - 1))
    )

    val_loader = DataLoader(
        data_source=dataset,
        operations=[Batch(1)],
        sampler=IndexSampler(len(dataset), shuffle=False, num_epochs=1)
    )

    # Initializing model
    _logger.info("Done. Initialising model...")

    input_shape = dataset.input_shape
    encoder_backbone = init_backbone(input_shape, latent_size, variant='flag', key=jax_key)
    pm_nca = SIREN_NCA(
        input_shape=input_shape,
        encoder_backbone=encoder_backbone,
        latent_size=latent_size,
        siren_width=siren_width,
        siren_depth=siren_depth,
        nca_hidden_size=hidden_state,
        perception_type='sobel-with-laplace',
        update_width=update_width,
        update_depth=update_depth,
        update_prob=1.0,
        alive_index=None,
        num_dev_steps=(10, 15),
        key=jax_key,
    )

    # siren_decoder = eqx.nn.Conv2d(
    #     in_channels=hidden_state+4, out_channels=3, kernel_size=1, key=jax_key
    # )

    param_count = sum(x.size for x in jax.tree.leaves(pm_nca) if isinstance(x, jax.Array))
    _logger.info(f"Initialised model {str(pm_nca)}. Number of parameters: {param_count}.")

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

    # optim = optax.chain(
    #     # clipping
    #     optax.clip(1.0),
    #     # optax.clip_by_global_norm(1.0),
    #     optax.adamw(schedule, b1=0.9, b2=0.999),
    # )
    optim = optax.chain(
        # clipping
        optax.clip_by_block_rms(1.0),
        optax.sgd(schedule, nesterov=True, momentum=0.95)
    )
    opt_state = optim.init(eqx.filter(pm_nca, eqx.is_array))

    # decoder_optim = optax.chain(
    #     # clipping
    #     optax.clip_by_block_rms(1.0),
    #     optax.sgd(schedule, nesterov=True, momentum=0.95)
    # )
    # decoder_optim_state = optim.init(eqx.filter(pm_nca, eqx.is_array))

    def compute_loss(
        model: Callable,
        batch: tuple[Float[Array, "BSE"], Float[Array, "B4HW"]],
        key: jax.Array
    ) -> Float:
        inputs, targets = batch
        preds, _ = jax.vmap(model)(inputs, jr.split(key, len(inputs)))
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
        max_steps_eval = lambda i, k: model(i, k, steps=15)
        min_steps_eval = lambda i, k: model(i, k, steps=1)
        preds, _ = jax.vmap(max_steps_eval)(inputs, jr.split(key, len(inputs)))
        loss = jnp.sum(optax.l2_loss(preds, inputs))
        preds, _ = jax.vmap(min_steps_eval)(inputs, jr.split(key, len(inputs)))
        siren_loss = jnp.sum(optax.l2_loss(preds, inputs))
        return loss, siren_loss

    # Setting up checkpoint manager
    best_ckpt_mng = CheckpointManager(save_folder, mode='min', best_fn='val_mse', frozen=False)
    best_ckpt_mng.init_(reset=True)  # WARNING: This will erase the folder
    # periodic_ckpt_mng = CheckpointManager(save_folder, save_freq=1)

    # Sharding
    batch_sharding, model_sharding = get_sharding_specs()
    if batch_sharding is not None:
        shard_batch = lambda b: filter_put(b, batch_sharding)
    else:
        shard_batch = lambda b: b

    if model_sharding is not None:
        pm_nca = filter_put(pm_nca, model_sharding)

    # Training
    _logger.info("Done. Training is starting...")

    for i, batch in zip(pbar := trange(training_iters), cycle(train_loader)):
        jax_key, step_key = jr.split(jax_key)
        pm_nca, opt_state, train_loss = train_step(pm_nca, opt_state, shard_batch(batch), step_key)
        train_loss, lr_at_step = train_loss.item(), schedule(i)
        pbar.set_postfix_str(
            f"iter: {i}; loss: {format_float(train_loss)}, lr: {format_float(lr_at_step)}"
        )
        run.log({"train_mse": train_loss, "lr": lr_at_step})

        if (i + 1) % val_freq == 0:
            val_loss, siren_loss, total_examples, val_key = 0.0, 0.0, 0, step_key
            for batch in tqdm(val_loader, leave=False):
                val_key, step_key = jr.split(val_key)
                metrics = val_step(pm_nca, batch, step_key)
                val_loss += metrics[0].item()
                siren_loss += metrics[1].item()
                total_examples += len(batch[0])
            val_loss /= total_examples
            siren_loss /= total_examples
            best_ckpt_mng.save(i, pm_nca, {'val_mse': val_loss})
            # periodic_ckpt_mng.save(i, lca)
            run.log({"val_mse": val_loss, 'siren_loss': siren_loss})

    # Evaluating model
    _logger.info("Training completed. Evaluating best model...")
    save_folder = Path(save_folder)
    best_model = best_ckpt_mng.best_ckpt(pm_nca)
    inputs = np.stack([dataset[i][0] for i in range(len(dataset))])

    recons, dev_path = jax.vmap(best_model)(inputs, jr.split(jax_key, len(inputs)))
    plot_examples(recons, w=5, format='NCHW').savefig(save_folder / "full-examples.png")
    plot_examples(dev_path[:, 0, :3], w=5, format='NCHW').savefig(save_folder / "siren-examples.png")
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
        "--latent_size",
        type=int,
        default=64,
        help="Size of the latent representation used to condition the NCA.",
    )
    parser.add_argument(
        "--siren_width",
        type=int,
        default=64,
        help="Width of the SIREN model used to initialise the developmental canvas."
    )
    parser.add_argument(
        "--siren_depth",
        type=int,
        default=2,
        help="Depth of the SIREN model used to initialise the developmental canvas.",
    )
    parser.add_argument(
        "--hidden_state",
        type=int,
        default=12,
        help="Number of hideen units in the NCA."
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
        "--dev_steps",
        type=int,
        nargs="*",
        default=10,
        help="Depth of the update layers in the NCA model."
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
        "--debug",
        action='store_true',
        default=False,
    )

    args = vars(parser.parse_args())
    if args.pop('debug'):
        args['save_folder'] = "data/logs/temp"
        wandb_mode = 'disabled'
        _logger.info("Running in debug mode. No logging to wandb.")
    else:
        wandb_mode = 'online'

    with init_wandb(mode=wandb_mode, **args) as run:
        main(**args, run=run)

