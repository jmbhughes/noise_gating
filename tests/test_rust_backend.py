"""Checks that the Rust backend reproduces the reference Python implementation."""
import numpy as np
import pytest

import noisegate

pytestmark = pytest.mark.skipif(not noisegate.rust_available(), reason="Rust extension not built")


def make_cube(shape=(48, 40, 30), seed=0):
    rng = np.random.default_rng(seed)
    x, y, t = np.meshgrid(*(np.linspace(-1, 1, s) for s in shape), indexing="ij")
    signal = 200 * np.exp(-((x - 0.2 * t) ** 2 + y ** 2) / 0.1) + 20
    return rng.poisson(signal).astype(np.float64)


@pytest.mark.parametrize("width", [12, 8])
def test_beta_matches_python(width):
    data = make_cube()
    coords = noisegate.define_image_coordinates(data, width=width)
    np.random.seed(1)
    expected = noisegate.calculate_beta(data, coords, count=500, width=width, backend="python")
    np.random.seed(1)
    actual = noisegate.calculate_beta(data, coords, count=500, width=width, backend="rust")
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("width", [12, 8])
def test_noise_gate_matches_python(width):
    data = make_cube()
    coords = noisegate.define_image_coordinates(data, width=width)
    np.random.seed(2)
    beta = noisegate.calculate_beta(data, coords, count=500, width=width, backend="python")
    expected = noisegate.noise_gate(data, coords, beta, gamma=3, width=width, backend="python")
    actual = noisegate.noise_gate(data, coords, beta, gamma=3, width=width, backend="rust")
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


def test_float32_input_is_accepted():
    data = make_cube().astype(np.float32)
    coords = noisegate.define_image_coordinates(data)
    beta = noisegate.calculate_beta(data, coords, count=100, backend="rust")
    out = noisegate.noise_gate(data, coords, beta, backend="rust")
    assert out.dtype == np.float64 and out.shape == data.shape


def test_odd_width_rejected():
    data = make_cube()
    coords = np.array([[10, 10, 10]])
    with pytest.raises(ValueError):
        noisegate.noisegate_rs.noise_gate(data, coords, np.ones((11, 11, 11)), 3.0, 11)
