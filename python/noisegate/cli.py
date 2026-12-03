"""Command-line entry point: `noisegate IN_DIRECTORY OUT_DIRECTORY` (or `python run.py ...`)."""
import argparse
import glob
import os

import numpy as np
from astropy.io import fits

from noisegate import denoise


def load_data(path):
    fns = sorted(glob.glob(os.path.join(path, "*.fits")))
    data = []
    for i, fn in enumerate(fns):
        with fits.open(fn) as image_file:
            img = image_file[0].data

            # make sure all the entries are valid
            img[np.isnan(img)] = 0
            img[np.isinf(img)] = 0
            img[img < 0] = 0
            data.append(img)
    data = np.stack(data, axis=2)
    return fns, data


def save_data(gated_cube, fns, out_directory):
    os.makedirs(out_directory, exist_ok=True)
    for i, fn in enumerate(fns):
        new_fn = os.path.join(out_directory, os.path.basename(fn.replace(".fits", "_gated.fits")))
        with fits.open(fn) as old_fits:
            header = old_fits[0].header
            fits.writeto(new_fn, gated_cube[:, :, i], header)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Noise gate an image sequence")
    parser.add_argument("in_directory", type=str, help="location of FITS images to reprocess")
    parser.add_argument("out_directory", type=str, help="where to save the noise gated FITS images")
    parser.add_argument("--gamma", type=float, default=3.0,
                        help="ad hoc bias factor to reject noise, see eqn 12 in DeForest (2017)")
    parser.add_argument("--beta_percentile", type=float, default=50.0,
                        help="what percentile to use when calculating beta")
    parser.add_argument("--beta_count", type=int, default=10000,
                        help="how many image tiles to use when calculating beta")
    parser.add_argument("--width", type=int, default=12, help="size of the window to use for FFT tiles")
    parser.add_argument("--backend", choices=["auto", "python", "rust"], default="auto",
                        help="implementation to use; 'auto' uses the Rust extension when it is installed")
    parser.add_argument("--no-pad", action="store_true",
                        help="don't mirror-pad the cube before gating; the first and last frames and the image "
                             "borders then come out dimmer or empty (the behavior before padding was added)")
    args = parser.parse_args(argv)

    fns, data = load_data(args.in_directory)
    gated = denoise(data, gamma=args.gamma, width=args.width, beta_count=args.beta_count,
                    beta_percentile=args.beta_percentile, backend=args.backend, pad_edges=not args.no_pad)
    save_data(gated, fns, args.out_directory)


if __name__ == "__main__":
    main()
