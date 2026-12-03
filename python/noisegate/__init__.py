"""Noise gating of image sequences, after DeForest (2017).

`calculate_beta` and `noise_gate` run on a compiled Rust backend when it is
available (it ships in the wheels on PyPI) and fall back to the pure-Python
implementation below otherwise.
"""
import math

import numpy as np
from tqdm import tqdm

try:
    from noisegate import _rust as noisegate_rs
except ImportError:  # e.g. running from a source tree without a compiled extension
    noisegate_rs = None

__all__ = ["define_image_coordinates", "define_hanning_window", "calculate_beta", "noise_gate",
           "denoise", "edge_padding", "rust_available"]


def rust_available():
    """True when the compiled Rust backend can be used."""
    return noisegate_rs is not None

fft = np.fft.fftn
ifft = np.fft.ifftn

BACKENDS = ("auto", "python", "rust")


def _use_rust(backend):
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    if backend == "rust" and noisegate_rs is None:
        raise ImportError("backend='rust' requested but the compiled extension is not available; "
                          "install from a wheel (`pip install noise-gating`) or build it with "
                          "`pip install .` (needs a Rust toolchain)")
    return backend == "rust" or (backend == "auto" and noisegate_rs is not None)


def _as_rust_inputs(data, coordinates):
    data = np.ascontiguousarray(data, dtype=np.float64)
    coords = np.asarray(coordinates, dtype=np.int64).reshape(-1, 3)
    return data, coords


def define_image_coordinates(data, width=12):
    x_width, y_width, t_width = width, width, width

    # define grid
    x_start, x_end, x_step = x_width//2, data.shape[0] - (x_width//2), 3
    y_start, y_end, y_step = y_width//2, data.shape[1] - (y_width//2), 3
    t_start, t_end, t_step = t_width//2, data.shape[2] - (t_width//2), 3

    x_ = np.arange(x_start, x_end, x_step)
    y_ = np.arange(y_start, y_end, y_step)
    t_ = np.arange(t_start, t_end, t_step)
    coordindates = []
    for x in x_:
        for y in y_:
            for t in t_:
                coordindates.append((x, y, t))
    return coordindates


def define_hanning_window(width=12):
    x_width, y_width, t_width = width, width, width

    # equation for a hanning window
    hanning_window_function = lambda x, y, t: (np.power(np.sin((x + 0.5) * np.pi / x_width), 2.0) *
                                         np.power(np.sin((y + 0.5) * np.pi / y_width), 2.0) *
                                         np.power(np.sin((t + 0.5) * np.pi / t_width), 2.0))

    # set up our hanning_window  array
    hanning_window = np.zeros((x_width, y_width, t_width))
    for x in range(hanning_window.shape[0]):
        for y in range(hanning_window.shape[1]):
            for t in range(hanning_window.shape[2]):
                hanning_window[x, y, t] = hanning_window_function(x, y, t)
    return hanning_window


def calculate_beta(data, coordinates, count=10000, percentile=50, width=12, backend="auto"):
    if _use_rust(backend):
        data, coords = _as_rust_inputs(data, coordinates)
        indices = np.random.choice(len(coords), count).astype(np.int64)
        return noisegate_rs.calculate_beta(data, coords, indices, float(percentile), width)

    xwidth, ywidth, twidth = width, width, width

    beta_stack = []

    # for count random regions of the image cube we will take the fourier transform
    # and use it to estimate the noise model, beta
    for i in np.random.choice(len(coordinates), count):
        x, y, t = coordinates[i]

        # get the data
        image_section = data[x - xwidth // 2: x + xwidth // 2,
                        y - ywidth // 2: y + ywidth // 2,
                        t - twidth // 2: t + twidth // 2].copy()
        # image_section *= hanning # multiply by hanning window

        # sum of the square root of the image section
        imbar = np.sum(np.sqrt(image_section))

        # take the fourier transform and get the magnitude
        beta_fourier = fft(image_section)
        beta_fourier_magnitude = np.abs(beta_fourier)

        # add this beta term to the stack
        beta_stack.append(beta_fourier_magnitude / imbar)

    # from all the sections use the specified percentile
    beta_approx = np.nanpercentile(np.stack(beta_stack), percentile, axis=0)
    return beta_approx


def noise_gate(data, coords, beta_approx, gamma=3, width=12, backend="auto"):
    if _use_rust(backend):
        data, coords = _as_rust_inputs(data, coords)
        beta = np.ascontiguousarray(beta_approx, dtype=np.float64)
        return noisegate_rs.noise_gate(data, coords, beta, float(gamma), width)

    apod_scale = 1 / 2.3  # I have lost track of where this number came from, but it appears to work on SUVI data

    xwidth, ywidth, twidth = width, width, width
    hanning = define_hanning_window(width=width)
    gated_image = np.zeros_like(data)

    # over all image sections
    for i in tqdm(range(len(coords))):
        x, y, t = coords[i]

        # get image section copy so as not to manipulate it
        image_section = data[x - xwidth // 2: x + xwidth // 2,
                        y - ywidth // 2: y + ywidth // 2,
                        t - twidth // 2: t + twidth // 2].copy()

        # adjust by hanning window
        # imbar = np.sum(np.sqrt(image_section))
        image_section *= hanning
        imbar = np.sum(np.sqrt(image_section))  # do imbar calculations go before or after the hanning filter?

        # determine fourier magnitude
        fourier = fft(image_section)
        fourier_magnitude = np.abs(fourier)

        # estimate noise and set the threshold to ignore
        noise = beta_approx * imbar
        threshold = noise * gamma

        # any magnitude outside this limit is noise
        gate_filter = fourier_magnitude >= threshold
        final_fourier = fourier * gate_filter

        # we can use the wiener filter instead of the gate filter here
        # wiener_filter =  (fourier_magnitude / threshold) / (1 + (fourier_magnitude / threshold))
        # final_fourier = fourier * wiener_filter

        # adjust by hanning filter again
        final_image = apod_scale * hanning * np.abs(ifft(final_fourier))

        # add into the final gated image
        gated_image[x - xwidth // 2: x + xwidth // 2,
        y - ywidth // 2: y + ywidth // 2,
        t - twidth // 2: t + twidth // 2] += final_image

    return gated_image


def edge_padding(width=12):
    """How many pixels/frames `denoise` adds to each side of every axis.

    The tiles start `width // 2` in from the edge and are spaced 3 apart, so without padding the first and last
    ~`width // 2` frames (and pixels) are covered by fewer tiles and come out dimmer, and up to a few at the end are
    not covered at all. Padding by `width` rounded up to a multiple of 3, plus 3 more, gives every original pixel
    the full set of overlapping tiles, and keeps the tile grid aligned with the unpadded one so the interior of the
    result is unchanged.
    """
    return math.ceil(width / 3) * 3 + 3


def denoise(data, gamma=3, width=12, beta_count=10000, beta_percentile=50, backend="auto", pad_edges=True):
    """Noise gate an (x, y, t) cube in one call.

    The noise model (beta) is estimated from the original data. With `pad_edges` (the default) the cube is then
    mirror-padded on every axis by `edge_padding(width)`, gated, and cropped back, so the first and last frames and
    the image borders are gated like the rest instead of fading to black. `pad_edges=False` reproduces
    `noise_gate(data, define_image_coordinates(data), ...)`.
    """
    data = np.asarray(data, dtype=np.float64)
    if min(data.shape) <= width:
        raise ValueError(f"every axis needs more than width={width} samples, got shape {data.shape}")
    coords = define_image_coordinates(data, width=width)
    beta = calculate_beta(data, coords, count=beta_count, percentile=beta_percentile, width=width, backend=backend)
    if not pad_edges:
        return noise_gate(data, coords, beta, gamma=gamma, width=width, backend=backend)

    pad = edge_padding(width)
    padded = np.pad(data, pad, mode="symmetric")
    padded_coords = define_image_coordinates(padded, width=width)
    gated = noise_gate(padded, padded_coords, beta, gamma=gamma, width=width, backend=backend)
    return gated[pad:-pad, pad:-pad, pad:-pad]
