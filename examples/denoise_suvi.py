"""Download a time sequence of GOES SUVI images and noise gate it.

SUVI's 94 Angstrom (Fe XVIII, file name channel ``Fe093``) images are photon starved, which makes them
a good test of noise gating. The script

1. lists SUVI L1b FITS files for a time range in NOAA's public GOES buckets on AWS
   (``s3://noaa-goes16``, ``noaa-goes18``, ``noaa-goes19``; no AWS account needed),
2. downloads only one exposure type (SUVI takes a long exposure and two short ones every few minutes,
   and mixing them would put a huge brightness jump into the time axis),
3. cleans the images (non-finite and negative values to 0, pixels flagged in the DQF extension replaced
   by a 3x3 median) and stacks them into an (x, y, t) cube,
4. runs noise gating (Rust backend when installed), and
5. writes the gated frames as FITS, a before/after PNG of the middle frame, and a side-by-side
   animation of every frame (MP4 with ffmpeg, or ``--movie gif``).

Example::

    python examples/denoise_suvi.py --start 2026-11-30T12:00 --duration 60 --out suvi_94

Noise gating looks at 12x12x12 (x, y, t) tiles by default, so ask for at least ~20 frames. Long 94 A
exposures come every 2 minutes on GOES-19, so an hour gives about 30 frames. The first and last few
frames and a few pixels at the image edge are only partly covered by tiles, so they come out dimmer;
use the middle of the sequence.

Requires numpy, astropy and matplotlib (``pip install noise-gating matplotlib``).
"""
import argparse
import datetime as dt
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
from astropy.io import fits

from noisegate import calculate_beta, define_image_coordinates, noise_gate

CHANNELS = ["Fe093", "Fe131", "Fe171", "Fe195", "Fe284", "He303"]
S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
# OR_SUVI-L1b-Fe093_G19_s20253001200312_e20253001200322_c20253001200577.fits
# s/e are year, day of year, hour, minute, second and tenths of a second
NAME_RE = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})(\d)_e(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})(\d)_")


def _parse_time(year, doy, hour, minute, second, tenth):
    t = dt.datetime(int(year), 1, 1, int(hour), int(minute), int(second), int(tenth) * 100_000)
    return t + dt.timedelta(days=int(doy) - 1)


def _get(url, retries=4):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return response.read()
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def list_files(satellite, channel, start, end):
    """Return (start_time, exposure_seconds, url) for every L1b FITS file starting in [start, end)."""
    bucket = f"https://noaa-{satellite}.s3.amazonaws.com"
    found = []
    hour = start.replace(minute=0, second=0, microsecond=0)
    while hour < end:
        prefix = f"SUVI-L1b-{channel}/{hour:%Y}/{hour:%j}/{hour:%H}/"
        token = None
        while True:
            query = {"list-type": "2", "prefix": prefix}
            if token:
                query["continuation-token"] = token
            root = ET.fromstring(_get(f"{bucket}/?{urllib.parse.urlencode(query)}"))
            for key in root.iter(f"{S3_NS}Key"):
                name = key.text
                match = NAME_RE.search(name)
                if not name.endswith(".fits") or not match:
                    continue
                t_start = _parse_time(*match.groups()[:6])
                t_end = _parse_time(*match.groups()[6:])
                if start <= t_start < end:
                    found.append((t_start, (t_end - t_start).total_seconds(), f"{bucket}/{name}"))
            token_el = root.find(f"{S3_NS}NextContinuationToken")
            if token_el is None:
                break
            token = token_el.text
        hour += dt.timedelta(hours=1)
    return sorted(found)


def download(files, directory, exposure):
    """Download the files of the requested exposure type, skipping ones already on disk."""
    os.makedirs(directory, exist_ok=True)
    # Long exposures last about 1 s; short ones last a few ms and round to 0 in the file name. The
    # header's SCI_OBJ separates the two kinds of short exposure ("short" and "short_flare").
    if exposure == "long":
        files = [f for f in files if f[1] >= 0.5]
    else:
        files = [f for f in files if f[1] < 0.5]
    paths = []
    for i, (_, _, url) in enumerate(files):
        path = os.path.join(directory, url.rsplit("/", 1)[1])
        if not os.path.exists(path):
            print(f"  [{i + 1}/{len(files)}] {os.path.basename(path)}")
            data = _get(url)
            with open(path + ".part", "wb") as f:
                f.write(data)
            os.replace(path + ".part", path)
        objective = fits.getheader(path, 0).get("SCI_OBJ", "")
        if objective.endswith(f"_{exposure}_exposure"):
            paths.append(path)
    return paths


def median3x3(image):
    padded = np.pad(image, 1, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
    return np.median(windows, axis=(-2, -1))


def load_cube(paths, crop=None):
    """Read cleaned images into an (x, y, t) float64 cube."""
    frames, headers = [], []
    for path in paths:
        with fits.open(path) as hdul:
            image = hdul[0].data.astype(np.float64)
            quality = hdul["DQF"].data
            header = hdul[0].header.copy()
        image[~np.isfinite(image)] = 0
        image[image < 0] = 0
        bad = quality != 0
        if bad.any():
            image[bad] = median3x3(image)[bad]
        if crop is not None:
            x0, x1, y0, y1 = crop
            image = image[y0:y1, x0:x1]
        frames.append(image)
        headers.append(header)
    return np.stack(frames, axis=2), headers


def save_gated(cube, headers, paths, directory):
    os.makedirs(directory, exist_ok=True)
    for i, (header, path) in enumerate(zip(headers, paths)):
        header["HISTORY"] = "noise gated with noisegate (DeForest 2017)"
        name = os.path.basename(path).replace(".fits", "_gated.fits")
        fits.writeto(os.path.join(directory, name), cube[:, :, i].astype(np.float32), header, overwrite=True)


def save_comparison(raw, gated, header, filename, zoom=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import AsinhNorm

    vmax = np.percentile(raw, 99.9)
    norm = AsinhNorm(linear_width=vmax / 50, vmin=0, vmax=vmax)
    rows = [(raw, gated)]
    if zoom is not None:
        x0, x1, y0, y1 = zoom
        rows.append((raw[y0:y1, x0:x1], gated[y0:y1, x0:x1]))
    fig, axes = plt.subplots(len(rows), 2, figsize=(12, 6 * len(rows)), squeeze=False)
    title = f"SUVI {header.get('WAVELNTH', ''):g} Å  {header.get('DATE-OBS', '')}  {header.get('SCI_OBJ', '')}"
    for row, images in zip(axes, rows):
        for ax, image, label in zip(row, images, ["original", "noise gated"]):
            ax.imshow(image, origin="lower", cmap="inferno", norm=norm, interpolation="nearest")
            ax.set_title(label)
            ax.set_xticks([])
            ax.set_yticks([])
    if zoom is not None:
        x0, x1, y0, y1 = zoom
        for ax in axes[0]:
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="cyan", lw=1))
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(filename, dpi=110)
    plt.close(fig)


def time_coverage(n_frames, width=12):
    """Relative weight the tiling gives each frame (1 = fully covered), mirroring define_image_coordinates.

    Frames near the start and end of the sequence are covered by fewer tiles, so they come out dimmer.
    """
    weight = np.zeros(n_frames)
    for center in range(width // 2, n_frames - width // 2, 3):
        t = np.arange(width)
        # the Hanning window is applied before and after the FFT, so each tile contributes window**2
        weight[center - width // 2 + t] += np.sin((t + 0.5) * np.pi / width) ** 4
    return weight / weight.max()


def save_movie(raw, gated, headers, filename, width=12, fps=4):
    """Animate every frame side by side: original on the left, noise gated on the right.

    Writes MP4 when ffmpeg is installed; otherwise use a .gif filename (needs Pillow).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation
    from matplotlib.colors import AsinhNorm

    # One fixed color scale for every frame, so changes over time are real changes in the data.
    vmax = np.percentile(raw[:, :, raw.shape[2] // 2], 99.9)
    norm = AsinhNorm(linear_width=vmax / 50, vmin=0, vmax=vmax)
    coverage = time_coverage(raw.shape[2], width)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4))
    images = []
    for ax, cube, label in zip(axes, (raw, gated), ["original", "noise gated"]):
        images.append(ax.imshow(cube[:, :, 0], origin="lower", cmap="inferno", norm=norm, interpolation="nearest"))
        ax.set_title(label)
        ax.set_xticks([])
        ax.set_yticks([])
    title = fig.suptitle("", y=0.975)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.88, wspace=0.02)

    def update(i):
        images[0].set_data(raw[:, :, i])
        images[1].set_data(gated[:, :, i])
        header = headers[i]
        text = (f"SUVI {header.get('WAVELNTH', ''):g} \u00c5  {header.get('DATE-OBS', '')}  "
                f"frame {i + 1}/{raw.shape[2]}")
        if coverage[i] == 0:
            text += "\n(sequence edge: no tiles cover this frame, so the gated frame is empty)"
        elif coverage[i] < 0.9:
            text += "\n(sequence edge: only partly covered by tiles, so the gated frame is dimmer)"
        title.set_text(text)
        return images + [title]

    movie = animation.FuncAnimation(fig, update, frames=raw.shape[2], blit=False)
    if filename.endswith(".gif"):
        writer = animation.PillowWriter(fps=fps)
    else:
        writer = animation.FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "18"])
    movie.save(filename, writer=writer, dpi=100)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--start", required=True, help="UTC start time, e.g. 2026-11-30T12:00")
    parser.add_argument("--duration", type=float, default=60, help="minutes of data to fetch (default 60)")
    parser.add_argument("--satellite", default="goes19", choices=["goes16", "goes18", "goes19"],
                        help="GOES satellite (default goes19, the operational GOES-East)")
    parser.add_argument("--channel", default="Fe093", choices=CHANNELS, help="SUVI channel (default Fe093 = 94 A)")
    parser.add_argument("--exposure", default="long", choices=["long", "short", "short_flare"],
                        help="exposure type to use (default long; short ones are much noisier)")
    parser.add_argument("--out", default="suvi_noisegate", help="output directory")
    parser.add_argument("--crop", type=int, nargs=4, metavar=("X0", "X1", "Y0", "Y1"),
                        help="only process this pixel region (faster)")
    parser.add_argument("--zoom", type=int, nargs=4, metavar=("X0", "X1", "Y0", "Y1"),
                        help="region (in processed-image pixels) to show enlarged in the comparison PNG")
    parser.add_argument("--movie", default="mp4", choices=["mp4", "gif", "none"],
                        help="also write a side-by-side animation of every frame (mp4 needs ffmpeg; default mp4)")
    parser.add_argument("--fps", type=float, default=4, help="frames per second of the animation")
    parser.add_argument("--gamma", type=float, default=3.0, help="noise rejection factor (DeForest 2017 eqn 12)")
    parser.add_argument("--beta_percentile", type=float, default=50.0)
    parser.add_argument("--beta_count", type=int, default=10000)
    parser.add_argument("--width", type=int, default=12, help="tile size in x, y and t")
    parser.add_argument("--backend", choices=["auto", "python", "rust"], default="auto")
    args = parser.parse_args(argv)

    start = dt.datetime.fromisoformat(args.start.rstrip("Z"))
    end = start + dt.timedelta(minutes=args.duration)

    print(f"Listing {args.satellite} SUVI {args.channel} files from {start} to {end} UTC")
    files = list_files(args.satellite, args.channel, start, end)
    if not files:
        sys.exit("No files found; check the time range and satellite.")
    paths = download(files, os.path.join(args.out, "raw"), args.exposure)
    print(f"{len(paths)} {args.exposure} exposures")
    if len(paths) < args.width:
        sys.exit(f"Need at least {args.width} frames for width={args.width}; ask for a longer --duration.")

    cube, headers = load_cube(paths, args.crop)
    print(f"Noise gating a {cube.shape} cube")
    t0 = time.perf_counter()
    coords = define_image_coordinates(cube, width=args.width)
    beta = calculate_beta(cube, coords, count=args.beta_count, percentile=args.beta_percentile,
                          width=args.width, backend=args.backend)
    gated = noise_gate(cube, coords, beta, gamma=args.gamma, width=args.width, backend=args.backend)
    print(f"  took {time.perf_counter() - t0:.1f} s")

    save_gated(gated, headers, paths, os.path.join(args.out, "gated"))
    middle = cube.shape[2] // 2
    png = os.path.join(args.out, "comparison.png")
    save_comparison(cube[:, :, middle], gated[:, :, middle], headers[middle], png, args.zoom)
    print(f"Wrote {png}")
    if args.movie != "none":
        movie = os.path.join(args.out, f"comparison.{args.movie}")
        save_movie(cube, gated, headers, movie, width=args.width, fps=args.fps)
        print(f"Wrote {movie}")


if __name__ == "__main__":
    main()
