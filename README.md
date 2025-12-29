# morphogen-nca

Scientific experiments using Neural Cellular Automata (NCA) and morphogen fields (mNCA) to model developmental and self-organizing processes in biology. Built with JAX, Equinox, Optax, Orbax, and Grain.

## Setup

The project requires Python `>=3.13` and is managed with [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

- On macOS, `uv sync` installs `jax>=0.8.0`.
- On Linux, `uv sync` installs `jax[cuda12]>=0.8.0`.

### Data Layout

Training and evaluation scripts expect external datasets and write logs/checkpoints under `data/` (not tracked in this repository):

```text
data/
├── datasets/
│   ├── emojis/        # PNG targets used by EmojiDataset (default path)
│   └── blossom_gen/   # Targets used by bin/run_generalisation.sh (blossom_5, blossom_6)
└── logs/              # Training outputs, checkpoints, configs, and preview images
```

### Weights & Biases

Training scripts log to Weights & Biases (`entity="mlle"`, `project="mnca"` by default in `src/utils/core.py`). Pass `--debug` to disable WandB logging and write outputs to `data/logs/temp`.

## Repository Structure

```text
.
├── bin/                      # Experiment runner scripts and SLURM template
│   ├── cluster.sh
│   ├── run_across_steps.sh
│   ├── run_capacity.sh
│   ├── run_capacity_growing.sh
│   ├── run_control_no_so.sh
│   ├── run_generalisation.sh
│   ├── run_morphogen_noise.sh
│   ├── run_single_emoji.sh
│   └── run_spatial_decay.sh
│   └── run_temporal_decay.sh
├── notebooks/
│   └── figures.ipynb         # Evaluation and figure-generation notebook
├── scripts/
│   ├── train_nca.py          # Main training script for NCA / mNCA models
│   └── train_siren.py        # Training script for the SIREN baseline
├── src/
│   ├── dataset/
│   │   ├── emojis.py         # EmojiDataset (RGBA PNG loader with premultiplied RGB & padding)
│   │   └── flags.py          # FlagDataset (procedural RGB flag targets)
│   ├── model/
│   │   ├── nca.py            # NCA / mNCA Equinox module
│   │   └── siren.py          # SIREN Equinox module (top-down baseline)
│   ├── nn/
│   │   ├── ca.py             # Cellular automaton rollout loop (lax.scan)
│   │   ├── morphogens.py     # Spatial morphogen field generators
│   │   ├── perception.py     # Local spatial perception kernels (Sobel, Laplace, learned, none)
│   │   ├── seeding.py        # Initial state seeding & mask utilities
│   │   └── update.py         # 1×1 Conv update MLP, stochastic update mask, alive masking
│   ├── training/
│   │   ├── checkpoint.py     # Orbax CheckpointManager wrapper for Equinox PyTrees
│   │   └── scheduler.py      # Cyclic linear & warmup-then-cyclic Optax LR schedules
│   ├── utils/
│   │   └── core.py           # Seeding, multi-GPU sharding, WandB setup, I/O helpers
│   └── visualisation/
│       ├── dev.py            # State/orientation plots, trajectory animations, GIF export
│       └── utils.py          # Image tiling and axis formatting helpers
├── pyproject.toml
└── uv.lock
```

## Models

### `NCA` / `mNCA` (`src/model/nca.py`)

An `equinox.Module` implementing a developmental Neural Cellular Automaton with optional spatial morphogen inputs:

- **State representation**: `state_size = hidden_size + 4`, where the first 4 channels represent RGBA and the remaining `hidden_size` channels are latent cell state.
- **Seeding (`--init_type`)**:
  - `central`: seeds channels `3:` at the grid center to `1.0`.
  - `empty`: initializes the grid to all zeros.
  - `random`: uniform random initialization in `[-1, 1]`.
- **Perception (`--perception_type`)**:
  - `none` / `identity`: no spatial neighborhood filtering (used for no-self-organization controls).
  - `sobel` / `sobel-with-laplace`: fixed Sobel `x`/`y` filters (optionally with a Laplacian filter).
  - `laplace` / `laplace-wrapped`: isotropic Laplacian with wrap padding.
  - `laplace-same-inout`: Laplacian with constant `-1` boundary padding.
  - `laplace-same-cardinal`: Laplacian with distinct constant values on each cardinal edge (`-1`, `-2`, `-3`, `-4`).
  - `learned`: depthwise `3×3` `Conv2d` perception layer.
- **Morphogens (`--morphogen_type`, `--morphogen_params`)**:
  - Single type or list of types concatenated channel-wise: `none`, `gaussian`, `directional`, `spatial_decay`, `sinusoidal`, `radial`, `bump`, `gear`, `asterisk`, `mixed`.
  - Custom parameters are passed as a JSON string via `--morphogen_params` (for multiple types, wrap them in a dict keyed by morphogen name).
- **Morphogen perturbations**:
  - *Temporal decay*: exponential decay `exp(-max(0, t - decay_t_min) / decay_tau)` controlled by `--decay_t_min` and `--decay_tau`.
  - *Gaussian noise*: additive noise with std `--morphogen_noise`, either resampled each step (`--morphogen_noise_mode step`) or held constant across a rollout (`--morphogen_noise_mode static`).
- **Update rule**: `1×1` `Conv2d` MLP (`update_depth` hidden layers of width `update_width` with ReLU activations) ending in a zero-initialized `1×1` `Conv2d` layer. Applied residually with a per-cell stochastic mask (`--update_prob`).
- **Growing mode (`--growing`)**: applies `3×3` max-pool alive masking on channel `3` (alpha) before and after each update (`alive_threshold=0.1`).
- **Multi-target conditioning**: when `n_targets > 1`, an `nn.Embedding` vector is tiled spatially and combined via `additive` (default) or `concat` conditioning.

### `SIREN` (`src/model/siren.py`)

A top-down, non-self-organizing baseline that maps spatial morphogen coordinates directly to target RGBA pixels in a single forward pass:

- Built from `siren_depth` `SineLayer` modules of width `siren_width` with SIREN uniform variance-scaled initialization.
- First layer uses frequency multiplier `sine_gain` (default `30.0`); subsequent hidden layers use `1.0`.
- Supports optional additive Gaussian noise on the morphogen input via `--morphogen_noise`.

## Training

Training is handled by two scripts using `grain` data loaders, `optax`, and Orbax checkpointing (`src/training/checkpoint.py`):

- **Datasets**:
  - `emojis` (`EmojiDataset`): loads `*.png` files from `--dataset_path` (default `data/datasets/emojis`), resizes to `(target_size, target_size)`, pads by `pad_width`, and premultiplies RGB by alpha.
  - `flags` (`FlagDataset`): procedurally generates RGB flag images (`belgium`, `brazil`, `denmark`, `france`, `germany`, `jamaica`, `italy`, `japan`, `netherlands`, `sweden`).
- **Loss**:
  - `train_nca.py`: L2 loss computed over developmental rollout steps `dev_steps[0]:` against the target image (`optax.l2_loss(dev_path[:, min_s:, :4], targets) / (B * S)`). Passing two integers to `--dev_steps MIN MAX` samples rollout length uniformly from `[MIN, MAX)`. Validation runs for `max(dev_steps)` steps.
  - `train_siren.py`: direct L2 loss between predicted image and target (`optax.l2_loss(preds, inputs) / B`).
- **Optimizer & LR schedule**:
  - Both scripts use `optax.clip_by_block_rms(1.0)` chained with Nesterov SGD (`momentum=0.9` in `train_nca.py`, `momentum=0.95` in `train_siren.py`).
  - Constant learning rate by default. Passing `--use_lr_schedule` enables `optax.cosine_decay_schedule` over `training_iters // 2` in `train_nca.py`, or `cyclic_linear_schedule` (`--schedule_half_cycle`, `--cycle_scale`) in `train_siren.py`.
- **Checkpointing & outputs** (written to `--save_folder`):
  - `config.json`: full run configuration.
  - `checkpoints/`: Orbax `best` checkpoint tracked by minimum `val_mse` (`train_siren.py` also keeps periodic checkpoints).
  - `examples_best.png`: reconstruction grid of the best checkpoint (`train_siren.py` also saves `examples_iter-<step>.png`).
- **Multi-GPU**: automatically detects multiple GPUs via `get_sharding_specs()` and shards batches across the batch dimension while replicating model parameters.

### Quick Examples

Run an NCA / mNCA training job in debug mode (no WandB):

```bash
uv run python -m scripts.train_nca \
  --dataset_name emojis \
  --targets beetle \
  --target_size 20 \
  --pad_width 10 \
  --hidden_state 12 \
  --perception_type laplace-same-inout \
  --morphogen_type directional \
  --init_type empty \
  --dev_steps 20 40 \
  --batch_size 8 \
  --training_iters 20_000 \
  --learning_rate 0.0001 \
  --debug
```

Run a SIREN baseline in debug mode:

```bash
uv run python -m scripts.train_siren \
  --dataset_name emojis \
  --targets beetle \
  --target_size 20 \
  --pad_width 10 \
  --morphogen_type directional \
  --siren_width 64 \
  --siren_depth 3 \
  --sine_gain 30.0 \
  --batch_size 8 \
  --training_iters 20_000 \
  --learning_rate 0.0001 \
  --debug
```

## Running Experiments

All experiment suites live in `bin/` and write timestamped runs to `data/logs/`. Most scripts set `XLA_PYTHON_CLIENT_PREALLOCATE='false'` and `CUDA_VISIBLE_DEVICES` at the top—adjust `CUDA_VISIBLE_DEVICES` as needed for your machine.

| Script | Description |
| --- | --- |
| `bin/run_single_emoji.sh` | Symmetry-breaking comparison on `beetle` (20×20, pad 10): standard NCA, isotropic NCA (`laplace-same-inout`, `laplace-same-cardinal`), and isotropic mNCA (`directional`, `directional` wrapped, `mixed` wrapped). 5 seeds each. |
| `bin/run_control_no_so.sh` | Top-down no-self-organization controls on `beetle`: NCA with `perception_type=none` and `SIREN`, each with `directional` and `mixed` morphogens. 5 seeds each. |
| `bin/run_across_steps.sh` | Sweeps fixed developmental step count `DS` from `SIZE + PAD` to `2 * (SIZE + PAD)` on `butterfly` using `laplace-same-inout` without morphogens. |
| `bin/run_capacity.sh` | Capacity sweep on `beetle` (40×40, pad 4) across `hidden_state` (`4 8 12`), `update_width` (`64 96 160`), and `update_prob` (`0.9`), comparing `nca`, `iso-nca-boundary-sim-break`, and `mnca-directional`. |
| `bin/run_capacity_growing.sh` | Same capacity sweep with `--growing`, `init_type=central`, and `update_prob` in `0.5 0.7 0.9` (4 seeds each). |
| `bin/run_generalisation.sh` | Tests rotation and arm-count generalisation on `blossom_5` and `blossom_6` (`data/datasets/blossom_gen`) using growing isotropic mNCA with `asterisk` morphogens. Configurable via `BASE_SEEDS` (default `5`), `CTRL_SEEDS` (default `1`), and `ITERS` (default `40_000`). |
| `bin/run_spatial_decay.sh` | Sweeps `spatial_decay` morphogen length scale `tau` (`0.1 0.25 0.5 1.0 2.0`) on `beetle`. |
| `bin/run_temporal_decay.sh` | Sweeps temporal morphogen decay parameters `decay_t_min` (`1 5 10 20`) and `decay_tau` (`2 4 8`) on `beetle`. |
| `bin/run_morphogen_noise.sh` | Sweeps Gaussian morphogen noise (`0.05 0.1 0.25 0.5 1.0`) in both `step` and `static` modes, comparing self-organizing mNCA (`laplace-same-inout`) against no-perception mNCA (`none`). |
| `bin/cluster.sh` | Example SLURM batch submission script (currently calls `./bin/run_morphogen_noise.sh`). |

Run any experiment from the repository root, for example:

```bash
./bin/run_single_emoji.sh
```

Or with overridden parameters for generalisation:

```bash
BASE_SEEDS=3 CTRL_SEEDS=2 ITERS=20_000 ./bin/run_generalisation.sh
```

## Plotting Results (`notebooks/figures.ipynb`)

Launch the analysis notebook using `uv`:

```bash
uv run jupyter lab notebooks/figures.ipynb
```

Notes before running the notebook:
- The notebook sets `os.environ["JAX_PLATFORM_NAME"] = "cpu"` so evaluation runs on CPU without contending for GPU memory.
- Cell 0 calls `rootutils.setup_root('.', dotenv=True, pythonpath=True, cwd=False)`, while dataset and checkpoint paths in later cells are written relative to `notebooks/` (e.g., `../data/datasets/emojis`, `../data/logs/...`).
- Some sections (notably **Symmetry breaking**) point to specific timestamped run directories. Update those paths if you want to plot newly trained runs.

The notebook is organized into five sections:

1. **Symmetry breaking**: loads standard NCA, isotropic NCA, isotropic mNCA, and top-down controls (`perception_type=none` and `SIREN`), computes MSE convergence curves over developmental steps, and generates a two-panel comparison figure.
2. **Generalization**: evaluates trained `blossom_5` / `blossom_6` models across unseen petal/arm counts (`K = 2..8`) and rotations (`0..360°` in `48°` steps), producing box plots and error line plots.
3. **Capacity**: aggregates `beetle` capacity runs across seeds and plots MSE distributions (violin plots) by `hidden_state`, `update_width`, and `update_prob`.
4. **Morphogen Temporal & Spatial Decay Controls**: evaluates and visualizes models trained under `spatial_decay` (`tau`) and temporal decay (`decay_t_min`, `decay_tau`).
5. **Morphogen Noise Controls**: compares self-organizing mNCA and no-perception controls across `step` and `static` Gaussian noise levels.
