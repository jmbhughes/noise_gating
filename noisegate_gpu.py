"""GPU backend for noise gating, built on CuPy.

Instead of looping over tiles, this backend gathers a batch of tiles into one
array, runs a single batched 3D FFT over the batch, applies the gate, runs the
inverse FFT and overlap-adds the batch back into the output cube. On a GPU that
keeps cuFFT busy with thousands of small transforms at a time.

The batched code is written against an array module ``xp`` so that the same
code runs with NumPy on the CPU. The tests use that to check it against the
reference Python implementation on machines without a GPU.

CuPy is optional. Install it with the CuPy wheel that matches your CUDA
version, for example ``pip install cupy-cuda12x``. Without CuPy, or without a
usable CUDA device, :func:`gpu_available` returns False and ``noisegate``
falls back to the CPU backends.
"""
import numpy as np

try:
    import cupy
except ImportError:  # CuPy is an optional dependency
    cupy = None

APOD_SCALE = 1 / 2.3  # same empirical constant as the reference implementation

# Tiles per batch. Each tile of width 12 holds 1728 complex128 values (27 KB),
# so 4096 tiles is about 110 MB per complex array.
DEFAULT_BATCH_SIZE = 4096

_gpu_checked = None


def gpu_available():
    """True when CuPy is installed and can run kernels on a CUDA device."""
    global _gpu_checked
    if _gpu_checked is None:
        _gpu_checked = False
        if cupy is not None:
            try:
                if cupy.cuda.runtime.getDeviceCount() > 0:
                    cupy.zeros(1).sum().item()  # make sure a kernel actually runs
                    _gpu_checked = True
            except Exception:
                pass
    return _gpu_checked


def _require_gpu():
    if cupy is None:
        raise ImportError("backend='gpu' requested but CuPy is not installed; "
                          "install the CuPy wheel for your CUDA version, e.g. `pip install cupy-cuda12x`")
    if not gpu_available():
        raise RuntimeError("backend='gpu' requested but CuPy cannot use a CUDA device")


def _hanning(xp, width, dtype):
    i = xp.arange(width, dtype=dtype)
    w = xp.sin((i + 0.5) * np.pi / width) ** 2
    return w[:, None, None] * w[None, :, None] * w[None, None, :]


def _tile_offsets(shape, width):
    """Flat offsets of every voxel of a tile, relative to the tile's corner."""
    sx, sy = shape[1] * shape[2], shape[2]
    r = np.arange(width, dtype=np.int64)
    return (r[:, None, None] * sx + r[None, :, None] * sy + r[None, None, :]).ravel()


def _tile_corners(shape, coords, width):
    """Flat index of each tile's lowest corner, with bounds checks."""
    coords = np.asarray(coords, dtype=np.int64).reshape(-1, 3)
    if width <= 0 or width % 2:
        raise ValueError(f"width must be a positive even number, got {width}")
    lo = coords - width // 2
    hi = coords + width // 2
    if len(coords) and ((lo < 0).any() or (hi > np.asarray(shape)).any()):
        raise ValueError("a tile centred on one of the coordinates extends outside the data cube")
    return lo[:, 0] * shape[1] * shape[2] + lo[:, 1] * shape[2] + lo[:, 2]


def _gather(xp, flat, corners, offsets, width):
    idx = corners[:, None] + offsets[None, :]
    return flat[idx].reshape(-1, width, width, width), idx


def _calculate_beta(xp, data, coords, indices, percentile, width):
    data = xp.asarray(data, dtype=xp.float64)
    flat = data.ravel()
    corners = xp.asarray(_tile_corners(data.shape, coords, width)[np.asarray(indices)])
    offsets = xp.asarray(_tile_offsets(data.shape, width))
    tiles, _ = _gather(xp, flat, corners, offsets, width)
    imbar = xp.sqrt(tiles).sum(axis=(1, 2, 3))
    stack = xp.abs(xp.fft.fftn(tiles, axes=(1, 2, 3))) / imbar[:, None, None, None]
    if hasattr(xp, "nanpercentile"):
        return xp.nanpercentile(stack, percentile, axis=0)
    if not bool(xp.isnan(stack).any()):
        return xp.percentile(stack, percentile, axis=0)
    # CuPy has no nanpercentile; NaNs only appear with negative data, so do it on the host
    return xp.asarray(np.nanpercentile(cupy.asnumpy(stack), percentile, axis=0))


def _scatter_add(xp, out_flat, idx, values):
    if xp is np:
        out_flat += np.bincount(idx.ravel(), weights=values.ravel(), minlength=out_flat.size)
    else:
        import cupyx
        cupyx.scatter_add(out_flat, idx.ravel(), values.ravel())


def _noise_gate(xp, data, coords, beta, gamma, width, batch_size=DEFAULT_BATCH_SIZE):
    data = xp.asarray(data, dtype=xp.float64)
    beta = xp.asarray(beta, dtype=xp.float64)
    if beta.shape != (width, width, width):
        raise ValueError(f"beta must have shape {(width,) * 3}, got {tuple(beta.shape)}")
    flat = data.ravel()
    corners_all = _tile_corners(data.shape, coords, width)
    offsets = xp.asarray(_tile_offsets(data.shape, width))
    hanning = _hanning(xp, width, xp.float64)
    window_out = APOD_SCALE * hanning
    threshold_shape = gamma * beta
    out = xp.zeros(data.size, dtype=xp.float64)

    for start in range(0, len(corners_all), batch_size):
        corners = xp.asarray(corners_all[start:start + batch_size])
        tiles, idx = _gather(xp, flat, corners, offsets, width)
        tiles *= hanning
        imbar = xp.sqrt(tiles).sum(axis=(1, 2, 3))
        fourier = xp.fft.fftn(tiles, axes=(1, 2, 3))
        del tiles
        threshold = threshold_shape[None] * imbar[:, None, None, None]
        fourier *= xp.abs(fourier) >= threshold
        del threshold
        gated = xp.abs(xp.fft.ifftn(fourier, axes=(1, 2, 3)))
        del fourier
        gated *= window_out
        _scatter_add(xp, out, idx, gated)
    return out.reshape(data.shape)


def _to_host_if(like, arr):
    """Return a NumPy array unless the caller passed a CuPy array."""
    if cupy is not None and isinstance(like, cupy.ndarray):
        return arr
    return cupy.asnumpy(arr)


def calculate_beta(data, coords, indices, percentile=50, width=12):
    """Estimate the noise model beta on the GPU from the tiles at ``coords[indices]``."""
    _require_gpu()
    return _to_host_if(data, _calculate_beta(cupy, data, coords, indices, percentile, width))


def noise_gate(data, coords, beta, gamma=3, width=12, batch_size=DEFAULT_BATCH_SIZE):
    """Noise gate ``data`` on the GPU. Returns a CuPy array if ``data`` was one, else NumPy."""
    _require_gpu()
    return _to_host_if(data, _noise_gate(cupy, data, coords, beta, gamma, width, batch_size))
