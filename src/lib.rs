//! Rust backend for the noise-gating algorithm of DeForest (2017).
//!
//! This is a port of `noisegate.calculate_beta` and `noisegate.noise_gate`.
//! The per-tile work (windowing, 3D FFT, gating, inverse FFT) runs in parallel
//! with rayon, while the overlapping tiles are summed back into the output cube
//! serially, in the same order as the Python implementation, so results are
//! deterministic and independent of the thread count.

use std::sync::Arc;

use numpy::ndarray::{Array3, ArrayView2};
use numpy::{IntoPyArray, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use rustfft::num_complex::Complex64;
use rustfft::{Fft, FftPlanner};

/// Empirical scale factor carried over from the Python implementation.
const APOD_SCALE: f64 = 1.0 / 2.3;

/// Number of tiles computed in parallel before being summed into the output.
const BATCH_TILES: usize = 4096;

/// A cubic 3D FFT of side `w` on a row-major `[x][y][t]` buffer.
struct Fft3 {
    w: usize,
    forward: Arc<dyn Fft<f64>>,
    inverse: Arc<dyn Fft<f64>>,
}

/// Per-thread scratch buffers.
struct Scratch {
    buf: Vec<Complex64>,
    rot: Vec<Complex64>,
    fft_scratch: Vec<Complex64>,
}

impl Fft3 {
    fn new(w: usize) -> Self {
        let mut planner = FftPlanner::<f64>::new();
        Fft3 {
            w,
            forward: planner.plan_fft_forward(w),
            inverse: planner.plan_fft_inverse(w),
        }
    }

    fn scratch(&self) -> Scratch {
        let n = self.w * self.w * self.w;
        let s = self
            .forward
            .get_inplace_scratch_len()
            .max(self.inverse.get_inplace_scratch_len());
        Scratch {
            buf: vec![Complex64::new(0.0, 0.0); n],
            rot: vec![Complex64::new(0.0, 0.0); n],
            fft_scratch: vec![Complex64::new(0.0, 0.0); s],
        }
    }

    /// In-place unnormalised 3D transform of `s.buf` (row-major `[x][y][t]`).
    ///
    /// Each pass transforms every line along the contiguous last axis in a single
    /// batched rustfft call, then rotates the axes so the next axis becomes
    /// contiguous. After three passes the layout is back to `[x][y][t]`.
    fn process(&self, s: &mut Scratch, inverse: bool) {
        let fft = if inverse {
            &self.inverse
        } else {
            &self.forward
        };
        for _ in 0..3 {
            fft.process_with_scratch(&mut s.buf, &mut s.fft_scratch);
            self.rotate(s);
        }
    }

    /// `[a][b][c] -> [c][a][b]`, i.e. new[c][a][b] = old[a][b][c].
    fn rotate(&self, s: &mut Scratch) {
        let w = self.w;
        // Write the destination sequentially; each destination row of length w
        // gathers one column (stride w) from the source.
        for (c, plane) in s.rot.chunks_exact_mut(w * w).enumerate() {
            for (dst, src) in plane.iter_mut().zip(s.buf[c..].iter().step_by(w)) {
                *dst = *src;
            }
        }
        std::mem::swap(&mut s.buf, &mut s.rot);
    }
}

/// Same formula as `noisegate.define_hanning_window`.
fn hanning_window(w: usize) -> Vec<f64> {
    let wf = w as f64;
    let h: Vec<f64> = (0..w)
        .map(|i| ((i as f64 + 0.5) * std::f64::consts::PI / wf).sin().powi(2))
        .collect();
    let mut out = Vec::with_capacity(w * w * w);
    for x in 0..w {
        for y in 0..w {
            for t in 0..w {
                out.push(h[x] * h[y] * h[t]);
            }
        }
    }
    out
}

fn check_width(width: usize) -> PyResult<()> {
    if width < 2 || !width.is_multiple_of(2) {
        return Err(PyValueError::new_err("width must be an even integer >= 2"));
    }
    Ok(())
}

/// Validates coordinates and returns the tile origin (lower corner) for each.
fn tile_origins(
    coords: &ArrayView2<'_, i64>,
    shape: &[usize],
    width: usize,
) -> PyResult<Vec<[usize; 3]>> {
    if coords.ncols() != 3 {
        return Err(PyValueError::new_err("coordinates must have shape (N, 3)"));
    }
    let half = (width / 2) as i64;
    coords
        .rows()
        .into_iter()
        .map(|r| {
            let mut o = [0usize; 3];
            for d in 0..3 {
                let lo = r[d] - half;
                let hi = r[d] + half;
                if lo < 0 || hi > shape[d] as i64 {
                    return Err(PyValueError::new_err(format!(
                        "coordinate ({}, {}, {}) puts a tile outside the data cube",
                        r[0], r[1], r[2]
                    )));
                }
                o[d] = lo as usize;
            }
            Ok(o)
        })
        .collect()
}

/// Copies the tile at `origin` into `s.buf`, optionally multiplying by `window`,
/// and returns imbar = sum(sqrt(tile)). `data` must be C-contiguous.
fn load_tile(
    data: &[f64],
    shape: [usize; 3],
    origin: [usize; 3],
    w: usize,
    window: Option<&[f64]>,
    s: &mut Scratch,
) -> f64 {
    let mut imbar = 0.0;
    let mut k = 0;
    for x in 0..w {
        for y in 0..w {
            let start = ((origin[0] + x) * shape[1] + origin[1] + y) * shape[2] + origin[2];
            let row = &data[start..start + w];
            let dst = &mut s.buf[k..k + w];
            match window {
                Some(win) => {
                    for ((d, &v), &h) in dst.iter_mut().zip(row).zip(&win[k..k + w]) {
                        let v = v * h;
                        imbar += v.sqrt();
                        *d = Complex64::new(v, 0.0);
                    }
                }
                None => {
                    for (d, &v) in dst.iter_mut().zip(row) {
                        imbar += v.sqrt();
                        *d = Complex64::new(v, 0.0);
                    }
                }
            }
            k += w;
        }
    }
    imbar
}

/// numpy's `_lerp`, used by `np.percentile(..., method="linear")`.
fn np_lerp(a: f64, b: f64, t: f64) -> f64 {
    let diff = b - a;
    let r = if t >= 0.5 {
        b - diff * (1.0 - t)
    } else {
        a + diff * t
    };
    if a == b {
        a
    } else {
        r
    }
}

/// Equivalent of `np.nanpercentile(values, q)` with the default linear method.
fn nanpercentile(values: &mut Vec<f64>, q: f64) -> f64 {
    values.retain(|v| !v.is_nan());
    if values.is_empty() {
        return f64::NAN;
    }
    let pos = q / 100.0 * (values.len() - 1) as f64;
    let lo = pos.floor() as usize;
    // Partial selection instead of a full sort: O(n) per column.
    let (_, a, above) = values.select_nth_unstable_by(lo, |a, b| a.total_cmp(b));
    let a = *a;
    let b = if above.is_empty() {
        a
    } else {
        above.iter().copied().fold(f64::INFINITY, f64::min)
    };
    np_lerp(a, b, pos - lo as f64)
}

/// Estimate the noise model beta from randomly selected tiles.
///
/// `indices` selects which rows of `coordinates` to sample (with replacement),
/// mirroring `np.random.choice(len(coordinates), count)` in the Python version.
#[pyfunction]
#[pyo3(signature = (data, coordinates, indices, percentile=50.0, width=12))]
fn calculate_beta<'py>(
    py: Python<'py>,
    data: PyReadonlyArray3<'py, f64>,
    coordinates: PyReadonlyArray2<'py, i64>,
    indices: PyReadonlyArray1<'py, i64>,
    percentile: f64,
    width: usize,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    check_width(width)?;
    if !(0.0..=100.0).contains(&percentile) {
        return Err(PyValueError::new_err("percentile must be in [0, 100]"));
    }
    let data = data.as_array();
    let origins = tile_origins(&coordinates.as_array(), data.shape(), width)?;
    let picks: Vec<[usize; 3]> = indices
        .as_array()
        .iter()
        .map(|&i| {
            usize::try_from(i)
                .ok()
                .and_then(|i| origins.get(i).copied())
                .ok_or_else(|| PyValueError::new_err(format!("index {i} out of range")))
        })
        .collect::<PyResult<_>>()?;
    if picks.is_empty() {
        return Err(PyValueError::new_err("indices must not be empty"));
    }

    let w = width;
    let n = w * w * w;
    let shape = [data.shape()[0], data.shape()[1], data.shape()[2]];
    let data_s = data
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("data must be C-contiguous"))?;
    let beta = py.detach(|| {
        let fft3 = Fft3::new(w);
        // stack[s * n + k] = |FFT(tile_s)|_k / imbar_s
        let mut stack = vec![0.0f64; picks.len() * n];
        stack.par_chunks_mut(n).zip(picks.par_iter()).for_each_init(
            || fft3.scratch(),
            |s, (out, &origin)| {
                let imbar = load_tile(data_s, shape, origin, w, None, s);
                fft3.process(s, false);
                for (o, c) in out.iter_mut().zip(s.buf.iter()) {
                    *o = c.norm_sqr().sqrt() / imbar;
                }
            },
        );
        // Percentile per frequency bin. Columns are gathered in blocks so each
        // pass over the samples reads whole cache lines instead of one value.
        const BLOCK: usize = 16;
        let count = picks.len();
        let mut beta = vec![0.0f64; n];
        beta.par_chunks_mut(BLOCK).enumerate().for_each(|(b, out)| {
            let k0 = b * BLOCK;
            let width = out.len();
            let mut cols = vec![Vec::with_capacity(count); width];
            for row in stack.chunks_exact(n) {
                for (col, &v) in cols.iter_mut().zip(&row[k0..k0 + width]) {
                    col.push(v);
                }
            }
            for (o, col) in out.iter_mut().zip(cols.iter_mut()) {
                *o = nanpercentile(col, percentile);
            }
        });
        beta
    });
    let arr = Array3::from_shape_vec((w, w, w), beta)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// Apply the noise gate to every tile and sum the results into a new cube.
#[pyfunction]
#[pyo3(signature = (data, coordinates, beta, gamma=3.0, width=12))]
fn noise_gate<'py>(
    py: Python<'py>,
    data: PyReadonlyArray3<'py, f64>,
    coordinates: PyReadonlyArray2<'py, i64>,
    beta: PyReadonlyArray3<'py, f64>,
    gamma: f64,
    width: usize,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    check_width(width)?;
    let data = data.as_array();
    let beta = beta.as_array();
    if beta.shape() != [width, width, width] {
        return Err(PyValueError::new_err(
            "beta must have shape (width, width, width)",
        ));
    }
    let origins = tile_origins(&coordinates.as_array(), data.shape(), width)?;
    let w = width;
    let n = w * w * w;
    let shape = [data.shape()[0], data.shape()[1], data.shape()[2]];
    let data_s = data
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("data must be C-contiguous"))?;

    let gated = py.detach(|| {
        let fft3 = Fft3::new(w);
        let hann = hanning_window(w);
        let beta: Vec<f64> = beta.iter().copied().collect();
        let inv_n = 1.0 / n as f64;
        let mut gated = Array3::<f64>::zeros((shape[0], shape[1], shape[2]));
        let mut tiles = vec![0.0f64; BATCH_TILES.min(origins.len().max(1)) * n];

        for batch in origins.chunks(BATCH_TILES) {
            let tiles = &mut tiles[..batch.len() * n];
            tiles.par_chunks_mut(n).zip(batch.par_iter()).for_each_init(
                || fft3.scratch(),
                |s, (out, &origin)| {
                    let imbar = load_tile(data_s, shape, origin, w, Some(&hann), s);
                    fft3.process(s, false);
                    for (c, &b) in s.buf.iter_mut().zip(beta.iter()) {
                        let threshold = b * imbar * gamma;
                        // |c| >= threshold, compared on squares to avoid a sqrt per bin.
                        let keep = threshold <= 0.0 || c.norm_sqr() >= threshold * threshold;
                        if !keep {
                            *c = Complex64::new(0.0, 0.0);
                        }
                    }
                    fft3.process(s, true);
                    for ((o, c), &h) in out.iter_mut().zip(s.buf.iter()).zip(hann.iter()) {
                        *o = APOD_SCALE * h * (c * inv_n).norm_sqr().sqrt();
                    }
                },
            );
            // Serial accumulation in coordinate order (matches Python, deterministic).
            let out = gated
                .as_slice_mut()
                .expect("freshly allocated array is contiguous");
            for (tile, &o) in tiles.chunks(n).zip(batch.iter()) {
                for (r, src) in tile.chunks(w).enumerate() {
                    let (x, y) = (r / w, r % w);
                    let start = ((o[0] + x) * shape[1] + o[1] + y) * shape[2] + o[2];
                    for (d, v) in out[start..start + w].iter_mut().zip(src) {
                        *d += v;
                    }
                }
            }
        }
        gated
    });
    Ok(gated.into_pyarray(py))
}

/// Returns the default number of worker threads rayon will use.
#[pyfunction]
fn num_threads() -> usize {
    rayon::current_num_threads()
}

#[pymodule]
fn noisegate_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(calculate_beta, m)?)?;
    m.add_function(wrap_pyfunction!(noise_gate, m)?)?;
    m.add_function(wrap_pyfunction!(num_threads, m)?)?;
    Ok(())
}
