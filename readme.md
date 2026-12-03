# Noise-gating

## Background
This is a python implementation of [DeForest (2017)'s approach](https://iopscience.iop.org/article/10.3847/1538-4357/aa67f1/pdf) to reducing noise in images using regional fourier 
transforms to remove noise from images. For the full details of how it works, please refer to the original paper in 
The Astrophysical Journal, Volume 838, Issue 2, article id. 155, 10 pp, 2017. 

## Setup
Since this was designed for astronomical usage, it only takes FITS as a file format.
For other uses, the code can easy be modified to read a different image format in as an array. 
If you find need for this, please contact me.

### Installing
```
pip install noise-gating
```
Prebuilt wheels include the compiled Rust backend for Linux (x86_64, aarch64), macOS (Intel, Apple Silicon)
and Windows (x86_64), for Python 3.9 and newer, so no Rust toolchain is needed.

To install straight from GitHub instead (this compiles the Rust backend, so it needs a
[Rust toolchain](https://rustup.rs)):
```
pip install git+https://github.com/jmbhughes/noise_gating
```

### Rust backend
`calculate_beta` and `noise_gate` are implemented in Rust (`src/lib.rs`, via [PyO3](https://pyo3.rs) and
[maturin](https://www.maturin.rs)) and used automatically (`backend="auto"`). Pass `backend="python"` or
`backend="rust"` to choose explicitly, or `--backend` on the command line; `noisegate.rust_available()` reports
whether the compiled backend is present. The Rust backend runs tiles in parallel; set `RAYON_NUM_THREADS` to limit
the number of threads. It matches the Python output to about 1e-13 (see `tests/test_rust_backend.py`), and
benchmark results are in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

### Developing
```
pip install maturin
maturin develop --release   # builds the extension into the current environment
pip install pytest && pytest tests
```
Pushing a `v*` tag builds wheels for all platforms in GitHub Actions and publishes them to PyPI
(see `.github/workflows/wheels.yml`).

## Running
The program has two required parameters:
* `__in_directory__`: directory containing FITS files to noise gate, order is determined by sorting on the filename
* `__out_directory__`: directory to save the noise gated FITS files in
  
The program has multiple optional parameters with defaults that can be viewed with `noisegate --help`:
* `__gamma__`: this indicates how much noise should be removed, for a more rigorous definition see DeForest (2017)
* `__beta_percentile__`: percentile used to determine the beta_approx, eqn 7 in DeForest (2017). 
* `__beta_count__`: how many image tiles are used when calculating beta_aprox, eqn 7 in DeForest (2017)
* `__width__`: size of the image tile cubes used noise gating

Example call:
```
noisegate IN_DIRECTORY OUT_DIRECTORY
```
(`python run.py IN_DIRECTORY OUT_DIRECTORY` still works from a checkout once the package is installed.)

## Results
You can see example.mp4 in this folder for the type of improvement expected. 
A frame from this movie is shown below:

![See examples/example.png](examples/example.png "example result")

The upper left is a good image, no cleaning necessary. However, we often see images like the upper right, 
dominated by shot noise. This image is created by taking the image on the upper left and adding poisson noise with as
ignal-to-noise ratio of 2. The algorithm still performs even if it's worse, although be more careful about artifacts 
showing up. I use DeForest's algorithm to create the cleaned image on the bottom left. This can be compared to simply 
smoothing the image to decrease the noise as in the bottom right. 

![See examples/currentsheet_noisegated.png](examples/currentsheet_noisegated.png "example result")
In the above image, the left is real SUVI 131 angstroms image from at flare on 2017-09-10. 
At right, is the noisegated result. 

For more examples, see the `examples` folder. 

### Denoising real SUVI 94 Å data
`examples/denoise_suvi.py` downloads a time sequence of GOES SUVI L1b images from NOAA's public AWS buckets
(no account needed), noise gates it, and writes the gated FITS files and a before/after PNG:
```
pip install noise-gating matplotlib
python examples/denoise_suvi.py --start 2026-11-30T12:00 --duration 60 --out suvi_94 --zoom 230 480 360 610
```
It uses the 94 Å (`Fe093`) long exposures from GOES-19 by default (one every 2 minutes, so an hour gives 30
frames). `--exposure short` uses the much noisier short exposures, `--channel` picks another SUVI channel,
`--satellite` another GOES satellite, and `--crop` limits processing to a region. The full 1280×1280×30 cube
took about 12 s with the Rust backend.

![See examples/suvi94_noisegated.png](examples/suvi94_noisegated.png "SUVI 94 Å before and after noise gating")


## Todo
There are many features not yet added to this code yet:
* correcting the edges of images and the time series, so they aren't blacked out
* writing a 2D version
* comparing results to DeForest's PDL version for correctness

## Author
James Marcus Hughes
hughes.jmb@gmail.com

## License
MIT, see [LICENSE](LICENSE).
