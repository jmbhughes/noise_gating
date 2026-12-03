"""Checks that mirror padding in `denoise` gates the sequence edges like the interior."""
import numpy as np
import pytest

import noisegate


def make_cube(shape, seed=0):
    rng = np.random.default_rng(seed)
    x, y, t = np.meshgrid(*(np.linspace(-1, 1, s) for s in shape), indexing="ij")
    signal = 200 * np.exp(-((x - 0.2 * t) ** 2 + y ** 2) / 0.1) + 20
    return rng.poisson(signal).astype(np.float64)


def frame_ratio(gated, data):
    return gated.mean(axis=(0, 1)) / data.mean(axis=(0, 1))


def test_padding_keeps_interior_and_fixes_edges():
    data = make_cube((64, 60, 40))
    np.random.seed(0)
    padded = noisegate.denoise(data, beta_count=2000)
    np.random.seed(0)
    unpadded = noisegate.denoise(data, beta_count=2000, pad_edges=False)

    # the tile grid stays aligned, so pixels far from every edge are identical
    s = noisegate.edge_padding(12)
    np.testing.assert_allclose(padded[s:-s, s:-s, s:-s], unpadded[s:-s, s:-s, s:-s], rtol=0, atol=1e-12)

    # without padding the first and last frames fade out and the last ones are empty
    old = frame_ratio(unpadded, data)
    assert old[0] < 0.05 and old[-1] == 0

    # with padding every frame keeps about the same brightness as the middle of the sequence
    new = frame_ratio(padded, data)
    assert np.all(np.abs(new / np.median(new) - 1) < 0.1)

    # the same holds along the image borders
    columns = padded.mean(axis=(1, 2)) / data.mean(axis=(1, 2))
    assert np.all(np.abs(columns / np.median(columns) - 1) < 0.15)


@pytest.mark.parametrize("n_frames", [13, 20])
def test_short_sequences(n_frames):
    data = make_cube((40, 36, n_frames))
    out = noisegate.denoise(data, beta_count=500)
    assert out.shape == data.shape
    # every frame, including the first and last, is gated like the middle one
    ratio = frame_ratio(out, data)
    assert np.all(np.abs(ratio / np.median(ratio) - 1) < 0.15)


def test_too_short_rejected():
    with pytest.raises(ValueError):
        noisegate.denoise(make_cube((40, 36, 12)))


def test_python_backend_matches_rust():
    if not noisegate.rust_available():
        pytest.skip("Rust extension not built")
    data = make_cube((30, 30, 14))
    np.random.seed(3)
    expected = noisegate.denoise(data, beta_count=200, backend="python")
    np.random.seed(3)
    actual = noisegate.denoise(data, beta_count=200, backend="rust")
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
