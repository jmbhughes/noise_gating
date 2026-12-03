"""Checks the batched GPU backend against the reference Python implementation.

The batched code is array-module generic, so the NumPy tests run everywhere and
cover the same code path that runs on the GPU. The CuPy tests run only when a
CUDA device is available.
"""
import numpy as np
import pytest

import noisegate
import noisegate_gpu

requires_gpu = pytest.mark.skipif(not noisegate_gpu.gpu_available(), reason="no CUDA device usable by CuPy")


def make_cube(shape=(48, 40, 30), seed=0):
    rng = np.random.default_rng(seed)
    x, y, t = np.meshgrid(*(np.linspace(-1, 1, s) for s in shape), indexing="ij")
    signal = 200 * np.exp(-((x - 0.2 * t) ** 2 + y ** 2) / 0.1) + 20
    return rng.poisson(signal).astype(np.float64)


@pytest.mark.parametrize("width", [12, 8])
def test_batched_beta_matches_python(width):
    data = make_cube()
    coords = noisegate.define_image_coordinates(data, width=width)
    np.random.seed(1)
    expected = noisegate.calculate_beta(data, coords, count=500, width=width, backend="python")
    np.random.seed(1)
    indices = np.random.choice(len(coords), 500)
    actual = noisegate_gpu._calculate_beta(np, data, coords, indices, 50.0, width)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("width,batch_size", [(12, 4096), (12, 37), (8, 100)])
def test_batched_noise_gate_matches_python(width, batch_size):
    data = make_cube()
    coords = noisegate.define_image_coordinates(data, width=width)
    np.random.seed(2)
    beta = noisegate.calculate_beta(data, coords, count=500, width=width, backend="python")
    expected = noisegate.noise_gate(data, coords, beta, gamma=3, width=width, backend="python")
    actual = noisegate_gpu._noise_gate(np, data, coords, beta, 3.0, width, batch_size)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


def test_out_of_bounds_tile_rejected():
    data = make_cube()
    with pytest.raises(ValueError):
        noisegate_gpu._noise_gate(np, data, [[2, 20, 20]], np.ones((12, 12, 12)), 3.0, 12)


def test_auto_falls_back_to_cpu_without_gpu(monkeypatch):
    monkeypatch.setattr(noisegate_gpu, "gpu_available", lambda: False)
    expected = "rust" if noisegate.noisegate_rs is not None else "python"
    assert noisegate.resolve_backend("auto") == expected


def test_auto_prefers_gpu(monkeypatch):
    monkeypatch.setattr(noisegate_gpu, "gpu_available", lambda: True)
    assert noisegate.resolve_backend("auto") == "gpu"


def test_gpu_backend_errors_clearly_without_gpu(monkeypatch):
    monkeypatch.setattr(noisegate_gpu, "gpu_available", lambda: False)
    data = make_cube()
    coords = noisegate.define_image_coordinates(data)
    with pytest.raises((ImportError, RuntimeError)):
        noisegate.noise_gate(data, coords, np.ones((12, 12, 12)), backend="gpu")


@requires_gpu
def test_gpu_matches_python():
    data = make_cube()
    coords = noisegate.define_image_coordinates(data)
    np.random.seed(3)
    beta_py = noisegate.calculate_beta(data, coords, count=500, backend="python")
    np.random.seed(3)
    beta_gpu = noisegate.calculate_beta(data, coords, count=500, backend="gpu")
    np.testing.assert_allclose(beta_gpu, beta_py, rtol=1e-10, atol=1e-14)
    expected = noisegate.noise_gate(data, coords, beta_py, backend="python")
    actual = noisegate.noise_gate(data, coords, beta_py, backend="gpu")
    assert isinstance(actual, np.ndarray)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8)


@requires_gpu
def test_gpu_keeps_cupy_input_on_device():
    import cupy
    data = make_cube()
    coords = noisegate.define_image_coordinates(data)
    out = noisegate_gpu.noise_gate(cupy.asarray(data), coords, np.ones((12, 12, 12)))
    assert isinstance(out, cupy.ndarray)
