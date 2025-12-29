from pathlib import Path
from typing import Callable

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from PIL import Image
from colorsys import hsv_to_rgb
from sklearn.decomposition import PCA
from matplotlib.animation import FuncAnimation
from .utils import strip


def plot_state(img: np.ndarray | jax.Array):
    img = np.asarray(img).transpose(1, 2, 0).clip(0.0, 1.0)
    plt.imshow(img, vmin=0, vmax=1)
    # plt.gca().axis('off')
    strip(plt.gca())
    for spine in plt.gca().spines.values():
        spine.set_visible(True)
    return plt.gcf()


def plot_orientation(cells: np.ndarray, use_rgb=False):
    _, H, W = cells.shape
    y, x = np.mgrid[-1:1:H*1j, -1:1:W*1j]  # between [-1;1] with H (W) points between them

    alive = cells[3] > 0.0
    rgb = cells[:3] * alive[None]

    theta = cells[-1] * alive
    u = np.cos(theta)
    v = np.sin(theta)

    # Plot
    fig, ax = plt.subplots(figsize=(6, 6))

    if use_rgb:
        rgb = (theta[np.nonzero(alive)] % (2 * np.pi)) / (2 * np.pi)
        rgb = np.asarray([hsv_to_rgb(a, 1.0, 1.0) for a in rgb])
    else:
        rgb = 'k'

    ax.quiver(
        x[alive],
        y[alive],
        u[alive],
        v[alive],
        color=rgb,
        angles='xy',
        pivot='mid',
        scale_units='xy',
        scale=W / 1.5
    )
    # plt.gca().invert_yaxis()  # optional: to match image coordinates
    strip(ax)
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    # ax.axis('auto')
    # ax.set_title("Cell orientation")
    return fig


#--------------------------------------------- Animations ----------------------------------------

def plot_dev_path(dev_path: np.ndarray | jax.Array):
    fig = plt.figure()
    ax = plt.gca()
    strip(ax)

    dev_path = dev_path.transpose(0, 2, 3, 1).clip(0.0, 1.0)

    im = plt.imshow(dev_path[0], vmin=0, vmax=1)
    def animate(i):
        ax.set_title(f"Growth step: {i}")
        im.set_array(dev_path[i])
        return im,

    ani = FuncAnimation(fig, animate, interval=200, blit=True, repeat=True, frames=len(dev_path))
    plt.close(fig)
    return ani


def plot_hidden_state(dev_path):
    S, C, H, W = dev_path.shape

    # extract alive states
    all_cell_states = dev_path.transpose(0, 2, 3, 1).reshape(S * H * W, C)
    alive_idx = np.nonzero(all_cell_states[:, 3:4])
    alive = all_cell_states[alive_idx[0]]

    # pca transform
    pca = PCA(n_components=3, whiten=True, power_iteration_normalizer='auto')
    alive_pca = pca.fit_transform(alive[..., 4:])

    # normalise to color space
    alive_pca = (alive_pca - alive_pca.min()) / (alive_pca.max() - alive_pca.min())

    path_pca = np.zeros((len(all_cell_states), 3))
    path_pca[alive_idx[0]] = alive_pca

    path_pca_image = path_pca.reshape(S, H, W, 3).transpose(0, 3, 1, 2)
    ani = plot_dev_path(path_pca_image);
    return ani


def get_morphogen_trajectory(
    model,
    height: int,
    width: int,
    num_steps: int,
    key: jax.Array | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the spatial morphogen tensor at each developmental step, applying
    any temporal decay (`decay_t_min`, `decay_tau`) and Gaussian noise
    (`morphogen_noise`, `morphogen_noise_mode`) configured on `model`.

    Returns:
        morphogen_path: Array of shape `(num_steps, M, height, width)`.
        alphas: Per-step decay multipliers of shape `(num_steps,)`.
    """
    if getattr(model, "morphogen_size", 0) == 0:
        return np.zeros((num_steps, 0, height, width), dtype=np.float32), np.ones(num_steps, dtype=np.float32)

    base = np.asarray(model.morphogen_fn(jnp.zeros((0, height, width))))[-model.morphogen_size:]
    steps = np.arange(num_steps, dtype=np.float32)
    decay_tau = getattr(model, "decay_tau", None)
    decay_t_min = float(getattr(model, "decay_t_min", 0.0))

    if decay_tau is not None:
        alphas = np.exp(-np.maximum(0.0, steps - decay_t_min) / float(decay_tau))
    else:
        alphas = np.ones_like(steps)

    morphogen_path = base[None, ...] * alphas[:, None, None, None]

    noise_std = float(getattr(model, "morphogen_noise", 0.0))
    if noise_std > 0.0:
        noise_mode = getattr(model, "morphogen_noise_mode", "step")
        rng_key = jax.random.key(0) if key is None else key
        if noise_mode == "static":
            noise = np.asarray(jax.random.normal(rng_key, base.shape)) * noise_std
            morphogen_path = morphogen_path + noise[None, ...]
        else:
            noise = np.asarray(jax.random.normal(rng_key, morphogen_path.shape)) * noise_std
            morphogen_path = morphogen_path + noise

    return morphogen_path, alphas


def _fig_to_pil(fig) -> Image.Image:
    """Render a Matplotlib figure canvas to an independent RGB PIL Image."""
    fig.canvas.draw()
    buf = np.array(fig.canvas.buffer_rgba(), copy=True)
    return Image.fromarray(buf, mode="RGBA").convert("RGB")


def _morphogen_bounds(morphogen_path: np.ndarray) -> tuple[float, float]:
    """Compute a fixed (vmin, vmax) range across all frames so decay is visible."""
    vmin = float(np.min(morphogen_path))
    vmax = float(np.max(morphogen_path))
    if np.isclose(vmin, vmax):
        vmin, vmax = (0.0, 1.0) if vmin >= 0.0 else (-1.0, 1.0)
    elif vmin >= 0.0:
        vmin = 0.0
    return vmin, vmax


def save_dev_path_gif(
    dev_path: np.ndarray | jax.Array,
    out_path: str | Path,
    morphogen_path: np.ndarray | jax.Array | None = None,
    fps: int = 10,
    title_fn: Callable[[int], str] | None = None,
    morphogen_cmap: str = "viridis",
    max_morphogen_channels: int = 4,
) -> Path:
    """
    Save an animated GIF of a single NCA developmental trajectory, optionally paired
    side-by-side with its morphogen channels over time on a fixed color scale.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rgba_path = np.asarray(dev_path)[:, :4].transpose(0, 2, 3, 1).clip(0.0, 1.0)
    num_frames = len(rgba_path)

    m_path = None
    if morphogen_path is not None:
        m_arr = np.asarray(morphogen_path)
        if m_arr.ndim == 4 and m_arr.shape[1] > 0:
            n_ch = min(m_arr.shape[1], max_morphogen_channels)
            m_path = m_arr[:num_frames, :n_ch]
            vmin, vmax = _morphogen_bounds(m_path)

    n_cols = 1 + (m_path.shape[1] if m_path is not None else 0)
    fig, axes = plt.subplots(1, n_cols, figsize=(2.6 * n_cols, 2.8), dpi=110)
    if n_cols == 1:
        axes = [axes]

    im_state = axes[0].imshow(rgba_path[0], vmin=0.0, vmax=1.0)
    axes[0].set_title("Morphology", fontsize=9)
    strip(axes[0])

    im_morphs = []
    if m_path is not None:
        for ch in range(m_path.shape[1]):
            im_m = axes[1 + ch].imshow(m_path[0, ch], cmap=morphogen_cmap, vmin=vmin, vmax=vmax)
            axes[1 + ch].set_title(f"Morphogen {ch}", fontsize=9)
            strip(axes[1 + ch])
            im_morphs.append(im_m)

    suptitle = fig.suptitle(title_fn(0) if title_fn is not None else "Step 0", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    frames: list[Image.Image] = []
    for t in range(num_frames):
        im_state.set_array(rgba_path[t])
        if m_path is not None:
            for ch, im_m in enumerate(im_morphs):
                im_m.set_array(m_path[t, ch])
        suptitle.set_text(title_fn(t) if title_fn is not None else f"Step {t}")
        frames.append(_fig_to_pil(fig))

    plt.close(fig)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=max(20, int(1000 / fps)),
        loop=0,
    )
    return out_path


def save_dev_grid_gif(
    entries: list[dict],
    out_path: str | Path,
    ncols: int = 3,
    fps: int = 10,
    morphogen_cmap: str = "viridis",
    max_morphogen_channels: int = 2,
) -> Path:
    """
    Save a synchronized grid GIF comparing multiple conditions. Each entry dict must
    contain `'label'` and `'dev_path'` (S, >=4, H, W), and optionally `'morphogen_path'`
    (S, M, H, W) which is rendered alongside the morphology in each condition cell.
    """
    if not entries:
        raise ValueError("entries must be a non-empty list")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_entries = len(entries)
    ncols = min(ncols, n_entries)
    nrows = int(np.ceil(n_entries / ncols))

    num_frames = min(len(e["dev_path"]) for e in entries)
    has_morphs = any(
        e.get("morphogen_path") is not None and np.asarray(e["morphogen_path"]).shape[1] > 0
        for e in entries
    )

    # Determine global fixed color scale across all morphogens so conditions are directly comparable
    if has_morphs:
        all_m = [
            np.asarray(e["morphogen_path"])[:num_frames, :max_morphogen_channels]
            for e in entries
            if e.get("morphogen_path") is not None and np.asarray(e["morphogen_path"]).shape[1] > 0
        ]
        m_min = min(float(m.min()) for m in all_m)
        m_max = max(float(m.max()) for m in all_m)
        if np.isclose(m_min, m_max):
            m_min, m_max = (0.0, 1.0) if m_min >= 0.0 else (-1.0, 1.0)
        elif m_min >= 0.0:
            m_min = 0.0
        n_m_cols = max(m.shape[1] for m in all_m)
    else:
        m_min, m_max, n_m_cols = 0.0, 1.0, 0

    subcols_per_entry = 1 + n_m_cols
    total_cols = ncols * subcols_per_entry
    fig, axes = plt.subplots(
        nrows,
        total_cols,
        figsize=(2.0 * total_cols, 2.3 * nrows),
        dpi=100,
        squeeze=False,
    )

    artists = []
    for idx, entry in enumerate(entries):
        r = idx // ncols
        c_base = (idx % ncols) * subcols_per_entry
        rgba_path = np.asarray(entry["dev_path"])[:num_frames, :4].transpose(0, 2, 3, 1).clip(0.0, 1.0)

        ax_s = axes[r, c_base]
        im_s = ax_s.imshow(rgba_path[0], vmin=0.0, vmax=1.0)
        ax_s.set_title(entry["label"], fontsize=8)
        strip(ax_s)

        m_raw = entry.get("morphogen_path")
        m_arr = np.asarray(m_raw)[:num_frames, :max_morphogen_channels] if m_raw is not None else None
        im_ms = []
        for ch in range(n_m_cols):
            ax_m = axes[r, c_base + 1 + ch]
            if m_arr is not None and ch < m_arr.shape[1]:
                im_m = ax_m.imshow(m_arr[0, ch], cmap=morphogen_cmap, vmin=m_min, vmax=m_max)
                ax_m.set_title(f"M{ch}", fontsize=8)
                im_ms.append((im_m, m_arr[:, ch]))
            else:
                ax_m.axis("off")
            strip(ax_m)

        artists.append((im_s, rgba_path, im_ms))

    # Hide any unused trailing grid cells
    for idx in range(n_entries, nrows * ncols):
        r = idx // ncols
        c_base = (idx % ncols) * subcols_per_entry
        for sub in range(subcols_per_entry):
            axes[r, c_base + sub].axis("off")

    suptitle = fig.suptitle("Step 0", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    frames: list[Image.Image] = []
    for t in range(num_frames):
        for im_s, rgba_path, im_ms in artists:
            im_s.set_array(rgba_path[t])
            for im_m, ch_path in im_ms:
                im_m.set_array(ch_path[t])
        suptitle.set_text(f"Step {t} / {num_frames - 1}")
        frames.append(_fig_to_pil(fig))

    plt.close(fig)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=max(20, int(1000 / fps)),
        loop=0,
    )
    return out_path

