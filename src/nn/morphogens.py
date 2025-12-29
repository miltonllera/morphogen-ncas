import math
import numpy as np
import jax.numpy as jnp
from typing import Literal


MORPHOGEN_TYPES = Literal[
    'none',
    'gaussian',
    'directional',
    'spatial_decay',
    'sinusoidal',
    'radial',
    'bump',
    'gear',
    'asterisk',
    'mixed',
]


def gaussian_field(x, y, sigma, zero_low=True):
    """
    Generate a Gaussian field.

    Args:
        x (int): Width of the field
        y (int): Height of the field
        zero_low (bool, optional): If True, field values range from 0 to 1,
            otherwise -1 to 1. Default: True
        sigma (float, optional): Controls the spread of the Gaussian. Default: 5

    Returns:
        np.Tensor: Gaussian field with shape [1, 1, x, y]
    """
    xx, yy = np.meshgrid(np.linspace(-1, 1, x), np.linspace(-1, 1, y), indexing="ij")
    if zero_low:
        field = 1 - np.exp(-(xx**2 + yy**2) * sigma)
    else:
        field = 1 - 2 * np.exp(-(xx**2 + yy**2) * sigma)
    return field[None], np.array([sigma])


def sinusoidal_fields(
    x,
    y,
    channels,
    freq_list=None,
    freq_min=1.0,
    freq_max=10.0,
    angle=0.0,
    offset=0.0,
    zero_low=False
):
    xx, yy = np.meshgrid(np.linspace(-1, 1, x), np.linspace(-1, 1, y), indexing="ij")
    freqs = (
        np.asarray(freq_list)
        if freq_list is not None
        else np.linspace(freq_min, freq_max, channels)
    )
    a, b = (0.5, 1) if zero_low else (1, 0)

    # Handle angle - can be scalar or list
    if not isinstance(angle, (list, tuple)):
        angles = [angle] * channels
    else:
        angles = list(angle)
        while len(angles) < channels:
            angles.append(angles[-1] if angles else 0.0)

    # Handle offset - can be scalar or list
    if not isinstance(offset, (list, tuple)):
        offsets = [offset] * channels
    else:
        offsets = list(offset)
        while len(offsets) < channels:
            offsets.append(offsets[-1] if offsets else 0.0)

    fields = []
    for i in range(channels):
        freq = freqs[i] if i < len(freqs) else freqs[-1]
        angle_rad = np.asarray(angles[i]) * np.pi / 180.0
        off = offsets[i]

        # Rotate coordinates to get distance along wave direction
        u = xx * np.cos(angle_rad) + yy * np.sin(angle_rad)

        # Apply frequency and phase offset
        field = a * (np.sin(freq * (u - off) * 2 * np.pi) + b)
        fields.append(field)

    return np.stack(fields), freqs


def radial_fields(x, y, channels, zero_low, freq_min=1.0, freq_max=10.0, freq_list=None):
    """
    Generate radial fields with sinusoidal patterns.

    Args:
        x (int): Width of the field
        y (int): Height of the field
        channels (int): Number of channels/fields to generate
        zero_low (bool, optional): If True, field values range from 0 to 1, otherwise -1 to 1.
                                   Default: True
        freq_min (float, optional): Minimum frequency when auto-generating. Default: 1
        freq_max (float, optional): Maximum frequency when auto-generating. Default: 10
        freq_list (list or np.Tensor, optional): Custom frequencies to use. Default: None

    Returns:
        tuple: (np.ndarray of fields with shape [1, channels, x, y],
                np.ndarray of frequencies used
            )
    """
    a, b = (0.5, 1.0) if zero_low else (1, 0)

    xx, yy = np.meshgrid(np.linspace(-1, 1, x), np.linspace(-1, 1, y), indexing="ij")
    r = np.sqrt(xx**2 + yy**2)  # Compute radial distance

    freqs = (
        np.array(freq_list)
        if freq_list is not None
        else np.linspace(freq_min, freq_max, channels)
    )

    fields = [a * (np.sin(f * r * 2 * np.pi) + b) for f in freqs]

    return np.stack(fields), freqs


def checkerboard_fields(x, y, channels, scale_list=None):
    """
    Generate checkerboard fields with different scales.

    Args:
        x (int): Width of the field
        y (int): Height of the field
        channels (int): Number of channels/fields to generate
        scale_list (list or np.Tensor, optional): Custom scale factors to use. Default: None

    Returns:
        np.Tensor: Checkerboard fields with shape [1, channels, x, y]
    """
    xx, yy = np.meshgrid(np.arange(x), np.arange(y), indexing="ij")

    scales = (
        np.array(scale_list)
        if scale_list is not None
        else np.array([2**i for i in range(channels)])
    )

    fields = [((xx // scale + yy // scale) % 2) * 2 - 1 for scale in scales]

    return np.stack(fields)[None], scales


def directional_fields(x, y, n, zero_low=True, angle_list=None, tau=None):
    """
    Generate directional fields at different angles, with optional spatial exponential decay e^(-d/tau).

    Args:
        x (int): Width of the field
        y (int): Height of the field
        n (int): Number of channels/fields to generate
        zero_low (bool, optional): If True, field values range from 0 to 1, otherwise -1 to 1.
                                   Default: True
        angle_list (list or np.ndarray optional): Custom angles to use (in degrees).
                                                  Default: None
        tau (float, optional): Spatial decay length scale from boundary (e^(-d/tau)).
                               If None, uses linear gradient. Default: None
    Returns:
        tuple: (np.Tensor of fields with shape [1, n, x, y], np.Tensor of angles used)
    """
    if angle_list is not None:
        # Convert input angles from degrees to radians
        angles = np.array(angle_list) * np.pi / 180.0
    else:
        # Generate n equally spaced angles between 0 and 360 degrees
        angles = np.linspace(0, 360 - 360 / n, n) * np.pi / 180.0

    xx, yy = np.meshgrid(np.linspace(-1, 1, x), np.linspace(-1, 1, y), indexing="ij")
    fields = []
    for a in angles:
        proj = (np.cos(a) * xx + np.sin(a) * yy + 1.0) / 2.0
        if tau is not None:
            d = 1.0 - proj
            val = np.exp(-d / float(tau))
            field = val if zero_low else 2.0 * val - 1.0
        else:
            field = proj if zero_low else (np.cos(a) * xx + np.sin(a) * yy)
        fields.append(field)
    return np.stack(fields), angles


def spatial_decay_fields(x, y, tau=0.5, mode='axis', n=2, angle_list=None, zero_low=True):
    """
    Generate morphogen fields that decay exponentially from boundaries as e^(-d/tau).
    """
    if mode == 'perimeter':
        xx, yy = np.meshgrid(np.linspace(0, 1, x), np.linspace(0, 1, y), indexing="ij")
        d = np.minimum(np.minimum(xx, 1.0 - xx), np.minimum(yy, 1.0 - yy))
        val = np.exp(-d / float(tau))
        field = val if zero_low else 2.0 * val - 1.0
        return field[None], np.array([tau])
    else:
        return directional_fields(x, y, n=n, zero_low=zero_low, angle_list=angle_list, tau=tau)


def bump_field(x, y, zero_low, radius, cutoff=1e-4):
    if not zero_low:
        raise NotImplementedError
    rsqr = radius ** 2
    xx, yy = np.meshgrid(np.linspace(-1, 1, x), np.linspace(-1, 1, y), indexing="ij")
    dsqr = xx ** 2 + yy ** 2
    field = np.exp(-( 1 / (rsqr - dsqr)))
    return (
        np.where((dsqr < rsqr) & (field > cutoff), field, 0.0)[None, None],
        np.array([radius, cutoff])
    )


def gear_field(x, y, zero_low, radius, freq, amplitude, phase, filled, blur):
    """
    Generate a gear field - circle with sinusoidal oscillations around the perimeter.

    Args:
        x (int): Width of the field
        y (int): Height of the field
        zero_low (bool): If True, field values range from 0 to 1, otherwise -1 to 1
        radius (float): Base radius of the circle (0 to 1)
        freq (float): Number of teeth/oscillations around the perimeter
        amplitude (float): Depth of the teeth/oscillations
        phase (float): Rotation angle in degrees
        filled (bool): If True, high values inside; if False, outline only
        blur (float): Edge softness (0 = sharp binary, higher = softer edges)

    Returns:
        tuple: (np.Tensor of field with shape [1, 1, x, y], np.Tensor of parameters)
    """
    xx, yy = np.meshgrid(np.linspace(-1, 1, x), np.linspace(-1, 1, y), indexing="ij")

    r = np.sqrt(xx**2 + yy**2)
    theta = np.atan2(yy, xx)

    phase_rad = float(phase) * math.pi / 180.0

    gear_r = radius + amplitude * np.cos(freq * (theta - phase_rad))

    if filled:
        if blur > 0:
            inside = (r <= gear_r).astype(float)
            distance = np.abs(r - gear_r)
            rim = np.exp(-distance / (0.1 * blur))
            field = np.clip(inside + 0.5 * rim, 0.0, 1.0)
        else:
            field = (r <= gear_r).astype(float)
    else:
        distance_from_curve = np.abs(r - gear_r)
        if blur > 0:
            field = np.exp(-distance_from_curve / (0.1 * blur))
        else:
            width = 0.03
            field = (distance_from_curve < width).astype(float)

    if not zero_low:
        field = 2 * field - 1

    return field[None], np.array(
        [radius, freq, amplitude, phase, float(filled), blur]
    )


def asterisk_field(x, y, zero_low, k, alpha, phase, filled, sharpness, blur):
    """
    Generate an asterisk field - k thin lines radiating from center.

    Args:
        x (int): Width of the field
        y (int): Height of the field
        zero_low (bool): If True, field values range from 0 to 1, otherwise -1 to 1
        k (int): Number of arms/lines radiating from center
        alpha (float): Controls the length of arms (0 to 1)
        phase (float): Rotation angle in degrees
        filled (bool): Unused, kept for API compatibility
        sharpness (float): Controls line thickness (higher = thinner, 1-20)
        blur (float): Controls edge softness (0 = sharp binary, higher = softer edges)

    Returns:
        tuple: (np.ndarray of field with shape [1, 1, x, y], np.ndarray of parameters used)
    """
    xx, yy = np.meshgrid(np.linspace(-1, 1, x), np.linspace(-1, 1, y), indexing="ij")

    phase_rad = float(phase) * math.pi / 180.0
    k_int = max(1, int(k))

    # Width inversely related to sharpness (thinner lines at higher sharpness)
    width = 0.15 / sharpness

    field = np.zeros_like(xx)

    for i in range(k_int):
        angle = 2 * math.pi * i / k_int + phase_rad

        # Perpendicular distance from line through origin at this angle
        perp_dist = np.abs(xx * math.sin(angle) - yy * math.cos(angle))

        # Distance along the arm direction (positive = in direction of angle)
        along_dist = xx * math.cos(angle) + yy * math.sin(angle)

        # Mask for arm direction and length
        in_direction = (along_dist > 0) & (along_dist < alpha)

        if blur > 0:
            # Soft edges: exponential decay from center line
            # Normalize perp_dist by width, then apply blur-controlled decay
            arm_value = np.exp(-perp_dist / (width * blur)) * in_direction.astype(float)
            field = np.maximum(field, arm_value)
        else:
            # Sharp binary edges
            in_arm = (perp_dist < width) & in_direction
            field = np.maximum(field, in_arm.astype(float))

    if not zero_low:
        field = 2 * field - 1

    return field[None], np.asarray([float(k), alpha, phase, sharpness, blur])


def mix_fields(
    x,
    y,
    n,
    zero_low=True,
    same_direction_sin=False,
    gaussian_sigma=5.0,
    sin_freq_min=1.0,
    sin_freq_max=10.0,
    sin_freq_list=None,
    dir_angle_list=None,
):
    """
    Generate a mix of different fields: Gaussian, sinusoidal, and directional.

    Args:
        x (int): Width of the field
        y (int): Height of the field
        n (int): Number of channels/fields to generate for sinusoidal and directional fields
        same_direction_sin (bool, optional): If True, all sinusoidal fields vary along x-axis.
                                             Default: False
        zero_low (bool, optional): If True, field values range from 0 to 1, otherwise -1 to 1.
                                   Default: True
        gaussian_sigma (float, optional): Controls the spread of the Gaussian. Default: 5
        sin_freq_min (float, optional): Minimum frequency for sinusoidal fields. Default: 1
        sin_freq_max (float, optional): Maximum frequency for sinusoidal fields. Default: 10
        sin_freq_list (list or np.Tensor, optional): Custom frequencies for sinusoidal
                                                        fields. Default: None
        dir_angle_list (list or np.Tensor, optional): Custom angles for directional fields.
                                                         Default: None

    Returns:
        tuple: (np.ndarray of combined fields, tuple of parameters
            (sinusoidal_params, directional_params))
    """
    gaussian, gaussian_params = gaussian_field(x, y, sigma=gaussian_sigma, zero_low=zero_low)

    sinusoidal, sinusoidal_params = sinusoidal_fields(
        x,
        y,
        n,
        freq_list=sin_freq_list,
        freq_min=sin_freq_min,
        freq_max=sin_freq_max,
        zero_low=zero_low,
    )

    directional, directional_params = directional_fields(
        x, y, n, zero_low=zero_low, angle_list=dir_angle_list
    )

    return (
        np.concat([gaussian, sinusoidal, directional], axis=0),
        (gaussian_params, sinusoidal_params, directional_params)
    )


def _make_morphogen_fn(morphogen_type: MORPHOGEN_TYPES | None, params: dict | None = None):
    p = params or {}
    if morphogen_type is None or morphogen_type == 'none':
        return lambda h, w: jnp.empty((0, h, w))
    elif morphogen_type == 'gaussian':
        return lambda h, w: gaussian_field(h, w, **{'sigma': 1.0, **p})[0]
    elif morphogen_type == 'directional':
        return lambda h, w: directional_fields(h, w, **{'n': 2, **p})[0]
    elif morphogen_type == 'spatial_decay':
        return lambda h, w: spatial_decay_fields(h, w, **{'tau': 0.5, 'mode': 'axis', 'n': 2, **p})[0]
    elif morphogen_type == 'sinusoidal':
        return lambda h, w: sinusoidal_fields(h, w, **{'channels': 4, **p})[0]
    elif morphogen_type == 'radial':
        return lambda h, w: radial_fields(h, w, **{'channels': 4, **p})[0]
    elif morphogen_type == 'bump':
        defaults = {'zero_low': True, 'radius': 0.8}
        return lambda h, w: bump_field(h, w, **{**defaults, **p})[0]
    elif morphogen_type == 'gear':
        defaults = {
            'zero_low': True, 'radius': 0.5, 'freq': 6.0,
            'amplitude': 0.1, 'phase': 0.0, 'filled': True, 'blur': 0.5,
        }
        return lambda h, w: gear_field(h, w, **{**defaults, **p})[0]
    elif morphogen_type == 'asterisk':
        defaults = {
            'zero_low': True, 'k': 6, 'alpha': 0.8,
            'phase': 0.0, 'filled': False, 'sharpness': 5.0, 'blur': 0.5,
        }
        return lambda h, w: asterisk_field(h, w, **{**defaults, **p})[0]
    elif morphogen_type == "mixed":
        defaults = {'n': 4, 'gaussian_sigma': 5.0, 'sin_freq_min': 0.5, 'sin_freq_max': 1.0}
        return lambda h, w: mix_fields(h, w, **{**defaults, **p})[0]
    else:
        raise RuntimeError(f"Unrecognized morphogen type {morphogen_type}.")


def init_morphogen_fn(
    morphogen_type: MORPHOGEN_TYPES | list[MORPHOGEN_TYPES] | None,
    morphogen_params: dict | None = None,
):
    if isinstance(morphogen_type, list):
        fns = [
            _make_morphogen_fn(mt, morphogen_params.get(mt) if morphogen_params else None)
            for mt in morphogen_type
        ]
        return lambda h, w: np.concatenate([fn(h, w) for fn in fns], axis=0)
    else:
        return _make_morphogen_fn(morphogen_type, morphogen_params)
