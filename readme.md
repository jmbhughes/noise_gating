# Noise gater

> [!warning]
> This code is no longer maintained. I highly suggest using [Craig DeForest's Cython version now](https://github.com/drzowie/image-noise-gate). 

## Background
This is a python implementation of [DeForest (2017)'s approach](https://iopscience.iop.org/article/10.3847/1538-4357/aa67f1/pdf) to reducing noise in images using regional fourier 
transforms to remove noise from images. For the full details of how it works, please refer to the original paper in 
The Astrophysical Journal, Volume 838, Issue 2, article id. 155, 10 pp, 2017. 

## Setup
Since this was designed for astronomical usage, it only takes FITS as a file format.
For other uses, the code can easy be modified to read a different image format in as an array. 
If you find need for this, please contact me.

To install the dependencies, install via `requirements.txt` with:
`pip install -r requirements.txt`

### Optional Rust backend (faster)
A Rust implementation of `calculate_beta` and `noise_gate` lives in `src/lib.rs` and is exposed to Python
as the `noisegate_rs` extension module (built with [PyO3](https://pyo3.rs) and [maturin](https://www.maturin.rs)).
With a Rust toolchain installed:

```
pip install maturin
maturin develop --release   # or: pip install .
```

Once built, `noisegate.calculate_beta` and `noisegate.noise_gate` use it automatically (`backend="auto"`).
Pass `backend="python"` or `backend="rust"` to choose explicitly, or `--backend` to `run.py`.
The Rust backend runs tiles in parallel; set `RAYON_NUM_THREADS` to limit the number of threads.
It matches the Python output to about 1e-13 (see `tests/test_rust_backend.py`), and benchmark
results are in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

### Optional GPU backend
If [CuPy](https://cupy.dev) is installed and can see a CUDA GPU, the FFTs run on the GPU instead.
Install the CuPy wheel for your CUDA version, for example:

```
pip install cupy-cuda12x   # or cupy-cuda13x
```

With `backend="auto"` the GPU is used when one is available, then the Rust extension, then plain Python,
so nothing changes for users without a GPU. Pass `backend="gpu"` (or `--backend gpu`) to require it.
The GPU backend gathers thousands of tiles at once and runs them through one batched FFT
(see `noisegate_gpu.py`). Passing a CuPy array to `noisegate_gpu.noise_gate` keeps the result on the device.
Benchmarks are in [`benchmarks/GPU_RESULTS.md`](benchmarks/GPU_RESULTS.md); run
`python benchmarks/benchmark_gpu.py` on a GPU machine to fill in the GPU column.

## Running
The program has two required parameters:
* `__in_directory__`: directory containing FITS files to noise gate, order is determined by sorting on the filename
* `__out_directory__`: directory to save the noise gated FITS files in
  
The program has multiple optional parameters with defaults that can be viewed with `python run.py --help`:
* `__gamma__`: this indicates how much noise should be removed, for a more rigorous definition see DeForest (2017)
* `__beta_percentile__`: percentile used to determine the beta_approx, eqn 7 in DeForest (2017). 
* `__beta_count__`: how many image tiles are used when calculating beta_aprox, eqn 7 in DeForest (2017)
* `__width__`: size of the image tile cubes used noise gating

Example call:
```
python run.py IN_DIRECTORY OUT_DIRECTORY
```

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


## Todo
There are many features not yet added to this code yet:
* correcting the edges of images and the time series, so they aren't blacked out
* writing a 2D version
* comparing results to DeForest's PDL version for correctness

## Author
James Marcus Hughes
hughes.jmb@gmail.com
