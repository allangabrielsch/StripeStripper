#!/usr/bin/env python
"""StripeStripper: a second 1/f pass for JWST/NIRCam imaging, a common-mode correction across the four amplifiers.

Written by Allan Schweinfurth; cleaned up by Claude (Opus 5.5), 2026-12-21.

Developed for the NIRCam data of the lensed SN 2025wny, where it is section 5.5 of the reduction notebooks; with
the same inputs this script gives the same corrected pixels, bit for bit. See README.md for the method, the tests
and the results.

The idea. The four amplifiers of a NIRCam detector read their 512-column stripes at the same time (amplifiers 2 and
4 right to left). Much of the 1/f noise comes from electronics they share, so the pixels read at the same instant
(a pixel's three "twins") carry the same offset, while they see unrelated sky 512-1536 columns away. So, for every
pixel, average its twins in the other three amplifiers over background pixels (Gaussian window, sigma = 8 read
instants along the row) and subtract that. The first 1/f pass (clean_flicker_noise, one median per row and
amplifier) stays as it is; this removes the variation along the row that it can't reach.

Steps, per exposure:
  1. y = (cal - sky) * flat: read noise enters before flat fielding; the sky comes off first so that the flat's
     pattern on the sky stays out of the fit.
  2. Reorder to read time: (4 amplifiers, 2048 rows, 512 read instants), amplifiers 2 and 4 flipped.
  3. Fit only background: DQ ok, outside the first pass's source mask, outside a deep mask from the first-pass
     mosaics, outside the protected regions (the lens: 7" SW, 12" LW), no > 4 sigma outliers.
  4. Remove each amplifier's fixed profile along the row (sky gradients, picture frame): not read noise.
  5. Leave one out: amplifier k's estimate uses only the other three, so a source can't subtract its own light.
  6. Near a boundary two amplifiers share, the neighbour's twin is a sky neighbour: drop it within 64 read instants.
  7. Shrink: c = S / (N + 0.5) where N > 0.05, else 0 (N = 3 with all twins usable).
  8. Remove the median of c along each amplifier row: the first pass's row offsets stay.
  9. corrected = cal - c / flat, everywhere.

The deep mask. A faint source missing from the per-exposure masks looks like shared noise to the other amplifiers,
which then subtract a negative copy of it at its twins. The first-pass mosaics (2-3x deeper than one exposure) are
searched for sources: a pixel is masked if >= 3 sigma in any band, or >= 2 sigma in >= 2 bands (1/f streaks are
2-sigma "sources" in one band but don't repeat in the next), grown by 0.2".

Usage (jwst env with CRDS_PATH set; about 3 min for 80 exposures with 16 threads, up to ~2 GB per thread):
    python stripestripper.py EPOCH_DIR OUT_DIR [--lens RA DEC | --region FILE | --interactive] [--save] [--nproc N]

Protected regions (kept out of the fit; the first one is also where the lens tests and figures are centred):
    --lens RA DEC       degrees or sexagesimal; protects 7" (SW) and 12" (LW) around it
    --region FILE       DS9 region file in fk5/icrs: circle(ra,dec,r) protects r in both bands, point(ra,dec)
                        the 7"/12" defaults
    --interactive       click on the lens in the first-pass mosaic (zoom with the toolbar, close the window to
                        accept); snapped to the brightest smoothed pixel within 1"
    Every run writes the protected positions to OUT_DIR/protect.reg, which --region reads back: pick
    interactively once on a machine with a display, then run the batch job with --region.
    Without any of them nothing is protected (fine for an empty field, not for a bright extended object).

Reads from EPOCH_DIR:
    stage2/*_cal.fits                     the exposures before this step (SCI, DQ)
    stage1/flicker_masks/<name>_usermask.fits or <name>_mask.fits
                                          the first pass's background mask (1 = background; clean_flicker_noise
                                          save_mask=True writes *_mask.fits); without one, only the deep mask
    align/*_tweakreg.fits                 the aligned WCS; if gone, from stage3/*_crf.fits (same WCS), else from
                                          the cal file (pre-alignment)
    cmclean/pass1/*_i2d.fits              first-pass mosaics of F115W, F150W, F277W, for the deep mask: calwebb_image3
                                          on the aligned, uncorrected exposures with
                                          --steps.outlier_detection.skip=True --steps.source_catalog.skip=True
    stage3/*_i2d.fits                     the final mosaics (optional; for figure 5 only)
Writes to OUT_DIR:
    deepmask.fits                         the deep mask (F150W grid; reused if present)
    protect.reg                           the protected positions
    stripestripper_results.ecsv           per exposure: streak levels, pixel rms, lens tests
    fig1_deepmask.png                     the deep mask on the first-pass F150W mosaic
    fig2_exposure_<filter>.png            one exposure: before, after, removed, fit pixels
    fig3_streaks.png                      streak level vs averaging length, before and after
    fig4_lens_tests.png                   light removed at the lens, per exposure (with a protected region)
    fig5_mosaics.png                      first-pass vs final mosaic, and their difference
    <name>_cmclean.fits                   with --save only: the corrected exposures (~120 MB each)
"""
import argparse
import glob
import os
import re
import time
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import SigmaClip, sigma_clipped_stats
from astropy.table import Table
from astropy.visualization import simple_norm
from astropy.wcs import WCS, FITSFixedWarning
from astropy.wcs.utils import proj_plane_pixel_scales
from photutils.background import Background2D, MedianBackground
from scipy.ndimage import (affine_transform, binary_dilation, gaussian_filter, gaussian_filter1d, label,
                           uniform_filter, uniform_filter1d)
from stdatamodels.jwst.datamodels import dqflags

# All-NaN rows and columns (reference pixels, masked stretches) make numpy warn; that is expected. Filtered once
# here: warnings.catch_warnings is not thread-safe, and the exposures are corrected in threads.
warnings.filterwarnings("ignore", message="(Mean of empty slice|All-NaN slice encountered|Degrees of freedom)",
                        category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FITSFixedWarning)
# A position far off a detector: the inverse SIP polynomial diverges there; the on-detector test handles it.
warnings.filterwarnings("ignore", message=".*all_world2pix' failed to converge")

# ---- parameters ------------------------------------------------------------------------------------------------
DEEP_FWHM = (2.0, 0.4)        # detection kernels: 2 pixels (compact sources), 0.4" (faint extended light)
DEEP_SIGMA = (3.0, 2.0)       # masked if >= 3 sigma in any band, or >= 2 sigma in >= 2 bands
DEEP_GROW = 0.2               # arcsec

CM_SIGMA = 8.0                # Gaussian window along the row, read instants (4/8/16 gave the same streaks)
CM_LAMBDA = 0.5               # shrinkage
CM_PARTNER = 64               # read instants next to a shared amplifier boundary without the neighbour's twin
CM_CLIP = 4.0                 # outlier clip, sigma (MAD)
LENS_RADIUS = {"SW": 7.0, "LW": 12.0}    # arcsec protected around a lens (its halo feeds the twins otherwise)
CM_TAG = "cmclean"            # history marker of corrected files

DO_NOT_USE = dqflags.pixel["DO_NOT_USE"]
WIDTHS = (1, 2, 4, 8, 16, 32, 64, 128, 256)   # averaging lengths of the streak metric, pixels along the row
FILTERS = ("F115W", "F150W", "F277W")

# colours (validated categorical slots 1-2, light background) and greys
C_AFTER, C_LW, C_BEFORE, C_REF = "#257de0", "#f47230", "#666666", "#9c9c9c"


# ---- protected regions ------------------------------------------------------------------------------------------
def parse_coord(ra, dec):
    """SkyCoord from degrees or sexagesimal strings (hh:mm:ss / dd:mm:ss or 7h16m34s / +38d21m07s)."""
    sexa = any(c in str(ra) for c in ":hms ")
    return SkyCoord(ra, dec, unit=(u.hourangle if sexa else u.deg, u.deg))


def read_region(path):
    """Protected regions [(SkyCoord, {"SW": r, "LW": r})] from a DS9 region file (fk5 or icrs; circles, points)."""
    out, system = [], None
    for line in open(path):
        line = line.split("#")[0].strip()
        if line.lower() in ("fk5", "icrs", "j2000"):
            system = line.lower()
        m = re.match(r"(circle|point)\s*\(([^)]*)\)", line, re.I)
        if not m:
            continue
        if system is None:
            raise SystemExit(f"{path}: only fk5/icrs region files are read (image coordinates depend on the mosaic)")
        args = [a.strip() for a in m.group(2).split(",")]
        c = parse_coord(args[0], args[1])
        if m.group(1).lower() == "circle":
            r = args[2]
            r = float(r[:-1]) if r.endswith('"') else float(r[:-1]) * 60 if r.endswith("'") else \
                float(r.rstrip("d")) * 3600
            out.append((c, {"SW": r, "LW": r}))
        else:
            out.append((c, dict(LENS_RADIUS)))
    if not out:
        raise SystemExit(f"{path}: no circle or point regions found")
    return out


def write_region(protect, path):
    with open(path, "w") as f:
        f.write("# StripeStripper protected regions: point = 7\" (SW) / 12\" (LW); circle = its radius in both\nfk5\n")
        for c, r in protect:
            if r == LENS_RADIUS:
                f.write(f"point({c.ra.deg:.8f},{c.dec.deg:.8f})\n")
            else:
                f.write(f"circle({c.ra.deg:.8f},{c.dec.deg:.8f},{r['SW']:.3f}\")\n")


def pick_interactive(i2d):
    """Show a mosaic; return the clicked position, snapped to the brightest smoothed pixel within 1"."""
    if plt.get_backend().lower() == "agg":
        raise SystemExit("--interactive needs a display (no interactive matplotlib backend)")
    with fits.open(i2d) as hd:
        sci, w = hd["SCI"].data.astype(float), WCS(hd["SCI"].header)
    scale = proj_plane_pixel_scales(w).mean() * 3600
    b = max(1, int(np.ceil(max(sci.shape) / 2000)))                    # display at most ~2000 px across
    disp = block_mean(sci, b)
    _, med, sd = sigma_clipped_stats(disp[np.isfinite(disp)])
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(disp, origin="lower", cmap="gray",
              norm=simple_norm(disp, "asinh", vmin=med - sd, vmax=med + 50 * sd, asinh_a=0.02))
    ax.set_title(f"{os.path.basename(i2d)}\nzoom with the toolbar, click on the lens, close the window to accept",
                 fontsize=10)
    picked = {}

    def onclick(ev):
        tb = fig.canvas.toolbar
        if ev.inaxes is not ax or (tb is not None and tb.mode):             # zooming or panning
            return
        x, y = ev.xdata * b + (b - 1) / 2, ev.ydata * b + (b - 1) / 2      # block -> mosaic pixel
        picked["xy"] = snap(sci, x, y, int(round(1.0 / scale)))
        for a in picked.get("artists", []):
            a.remove()
        px, py = ((v - (b - 1) / 2) / b for v in picked["xy"])
        picked["artists"] = [ax.add_patch(plt.Circle((px, py), LENS_RADIUS["SW"] / scale / b, fill=False,
                                                     color=C_LW, lw=1.5)), ax.plot(px, py, "+", color=C_LW, ms=12)[0]]
        c = w.pixel_to_world(*picked["xy"])
        ax.set_xlabel(f"picked {c.to_string('hmsdms', precision=2)} (circle: {LENS_RADIUS['SW']:.0f}\" protected in SW)")
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", onclick)
    plt.show()
    if "xy" not in picked:
        raise SystemExit("nothing picked")
    return w.pixel_to_world(*picked["xy"])


def snap(sci, x, y, r):
    """The brightest pixel of the image smoothed with sigma = 2 px, within r px of (x, y)."""
    x0, y0 = int(round(x)), int(round(y))
    ys, xs = slice(max(y0 - r, 0), y0 + r + 1), slice(max(x0 - r, 0), x0 + r + 1)
    cut = gaussian_filter(np.nan_to_num(sci[ys, xs]), 2.0)
    yy, xx = np.mgrid[ys, xs]
    cut[np.hypot(xx - x, yy - y) > r] = -np.inf
    j, i = np.unravel_index(np.argmax(cut), cut.shape)
    return float(xx[j, i]), float(yy[j, i])


# ---- read-time order and the correction ----------------------------------------------------------------------
def to_time(a):
    """(2048, 2048) detector image -> (4, 2048, 512): amplifier, row, read instant (amps 2 and 4 read leftwards)."""
    return np.stack([a[:, 512 * k:512 * (k + 1)][:, ::-1] if k % 2 else a[:, 512 * k:512 * (k + 1)]
                     for k in range(4)])


def from_time(t):
    return np.concatenate([t[k][:, ::-1] if k % 2 else t[k] for k in range(4)], axis=1)


def common_mode(y, fit, own):
    """The common-mode 1/f estimate for one detector image.

    y: (cal - sky) * flat; fit: pixels allowed into the fit; own: background pixels (for the row offsets).
    """
    smooth = lambda a: gaussian_filter1d(a, CM_SIGMA, axis=-1, mode="constant")
    with np.errstate(all="ignore"):
        T = to_time(np.where(fit, y, np.nan))
        T -= np.nanmedian(T, axis=2, keepdims=True)                         # row offsets (~0 after the first pass)
        T[np.abs(T) > CM_CLIP * 1.4826 * np.nanmedian(np.abs(T))] = np.nan  # what the masks missed
        T -= np.nan_to_num(np.nanmean(T, axis=1, keepdims=True))            # fixed structure along the row
        m = np.isfinite(T)
        s, n = smooth(np.where(m, T, 0)), smooth(m.astype(float))           # local sums along each row, per amp
        S, N = s.sum(0) - s, n.sum(0) - n                                   # ... over the other three amps only
        j = np.arange(512)
        for a, b, jb in ((0, 1, 511), (1, 2, 0), (2, 3, 511)):              # amps sharing a boundary at instant jb:
            near = np.abs(j - jb) < CM_PARTNER                              # there the twin is a sky neighbour
            for tgt, src in ((a, b), (b, a)):
                S[tgt] -= smooth(np.where(m[src] & near, T[src], 0))
                N[tgt] -= smooth((m[src] & near).astype(float))
        c = np.where(N > 0.05, S / (N + CM_LAMBDA), 0.0)                    # twin average, shrunk where few twins
        c -= np.nan_to_num(np.nanmedian(np.where(to_time(own), c, np.nan), axis=2, keepdims=True))  # keep row offsets
    return from_time(c)


def streaks(img, ok, widths=WIDTHS):
    """Scatter of w-pixel means along the rows (read-time order) on pixels `ok`, relative to pure pixel noise."""
    with np.errstate(all="ignore"):
        T = to_time(np.where(ok, img, np.nan))
        T -= np.nanmedian(T, axis=2, keepdims=True)
        sd = 1.4826 * np.nanmedian(np.abs(T))
        T[np.abs(T) > 4 * sd] = np.nan
        m = np.isfinite(T)
        out = []
        for w in widths:
            num = uniform_filter1d(np.where(m, T, 0), w, axis=2, mode="constant")
            den = uniform_filter1d(m.astype(float), w, axis=2, mode="constant")
            out.append(np.nanstd(np.where(den > 0.5, num / np.maximum(den, 1e-9), np.nan)) / (sd / np.sqrt(w)))
    return np.array(out), sd


# ---- the deep mask -----------------------------------------------------------------------------------------------
def detection_snr(i2d):
    """S/N of the background-subtracted mosaic smoothed at two scales (the larger of the two at each pixel)."""
    with fits.open(i2d) as hd:
        sci, wht, hdr = hd["SCI"].data.astype(np.float32), hd["WHT"].data, hd["SCI"].header
    w = WCS(hdr)
    scale = proj_plane_pixel_scales(w).mean() * 3600
    valid = (wht > 0) & np.isfinite(sci)
    src = np.zeros(sci.shape, bool)
    for _ in range(2):                       # second pass: background with the first pass's detections masked
        bkg = Background2D(sci, int(round(2.0 / scale)), filter_size=3, mask=~valid | src, sigma_clip=SigmaClip(3.0),
                           bkg_estimator=MedianBackground(), exclude_percentile=80)
        d = np.where(valid, sci - bkg.background, 0).astype(np.float32)
        snr = np.zeros(sci.shape, np.float32)
        for fwhm in (DEEP_FWHM[0], DEEP_FWHM[1] / scale):
            s = fwhm / 2.355
            norm = gaussian_filter(valid.astype(np.float32), s)
            ratio = np.where(norm > 0.5, gaussian_filter(d, s) / np.maximum(norm, 1e-6), 0) / bkg.background_rms
            sky = valid & (np.abs(d) < 3 * bkg.background_rms) & (norm > 0.99)
            snr = np.maximum(snr, ratio / (1.4826 * np.median(np.abs(ratio[sky] - np.median(ratio[sky])))))
        src = valid & (snr > 2)
    return snr, valid, w, scale


def detections(snr, valid, threshold, scale):
    """Pixels above threshold in connected segments of >= 8 px (SW) or >= 4 px (LW)."""
    lab, _ = label(valid & (snr > threshold))
    return (np.bincount(lab.ravel()) >= (4 if scale > 0.04 else 8))[lab] & (lab > 0)


def onto(mask, w_from, w_to, shape_to):
    """A boolean mask from one mosaic grid onto another (nearest pixel), with the largest residual of the map.

    Both are tangent-plane grids, so the map between them is affine; it is fitted on 50 x 50 points.
    """
    gy, gx = (a.ravel() for a in np.mgrid[0:shape_to[0] - 1:50j, 0:shape_to[1] - 1:50j])
    fx, fy = w_from.world_to_pixel(w_to.pixel_to_world(gx, gy))
    A = np.c_[gy, gx, np.ones(gx.size)]
    cy, cx = (np.linalg.lstsq(A, v, rcond=None)[0] for v in (fy, fx))
    resid = max(np.abs(A @ cy - fy).max(), np.abs(A @ cx - fx).max())
    out = affine_transform(mask.astype(np.uint8), np.array([cy[:2], cx[:2]]), offset=(cy[2], cx[2]),
                           output_shape=shape_to, order=0, cval=0)
    return out > 0, resid


def build_deep_mask(pass1, out_file):
    """The deep mask on the F150W grid from the first-pass mosaics {filter: i2d file}; written to out_file."""
    det = {}
    for filt in FILTERS:
        snr, valid, w, scale = detection_snr(pass1[filt])
        det[filt] = dict(d2=detections(snr, valid, DEEP_SIGMA[1], scale),
                         d3=detections(snr, valid, DEEP_SIGMA[0], scale), valid=valid, w=w, scale=scale)
        del snr
    ref = det["F150W"]
    n2, any3 = np.zeros(ref["valid"].shape, np.uint8), np.zeros(ref["valid"].shape, bool)
    for filt, d in det.items():
        d2, d3, resid = d["d2"], d["d3"], 0.0
        if filt != "F150W":
            (d2, resid), (d3, _) = (onto(d[k], d["w"], ref["w"], ref["valid"].shape) for k in ("d2", "d3"))
        n2 += d2
        any3 |= d3
        print(f"  {filt}: detected at 2σ {100 * d['d2'][d['valid']].mean():.1f} % of the mosaic, at 3σ "
              f"{100 * d['d3'][d['valid']].mean():.1f} %" + (f" (grid map residual {resid:.3f} px)" if resid else ""))
    g = int(round(DEEP_GROW / ref["scale"]))
    yy, xx = np.mgrid[-g:g + 1, -g:g + 1]
    deep = binary_dilation(any3 | (n2 >= 2), structure=xx**2 + yy**2 <= g**2) & ref["valid"]
    single = (n2 == 1) & ~any3 & ref["valid"]
    hdr = ref["w"].to_header()
    hdr["COMMENT"] = "1 = source: >= 3 sigma in any band or >= 2 sigma in >= 2 bands (pass-1 mosaics), grown 0.2 arcsec"
    fits.writeto(out_file, deep.astype(np.uint8), hdr, overwrite=True)
    print(f"  deep mask: {100 * deep[ref['valid']].mean():.1f} % of the mosaic; left out as single-band 2σ "
          f"detections (streaks, noise): {100 * single.mean() / ref['valid'].mean():.1f} %")


# ---- one exposure -----------------------------------------------------------------------------------------------
def wcs_source(epoch, name):
    """The file that carries the exposure's aligned WCS (see the module docstring)."""
    for pattern in (f"{epoch}/align/{name}_tweakreg.fits", f"{epoch}/stage3/{name}_*crf.fits"):
        found = sorted(glob.glob(pattern))
        if found:
            return found[0]
    return f"{epoch}/stage2/{name}_cal.fits"


def background_mask(epoch, name):
    """The first 1/f pass's background mask (True = background) and where it came from."""
    for suffix in ("_usermask.fits", "_mask.fits"):
        f = f"{epoch}/stage1/flicker_masks/{name}{suffix}"
        if os.path.exists(f):
            return fits.getdata(f, "SCI") > 0, suffix[1:-5]
    return np.ones((2048, 2048), bool), "none"


def flat_field(hdr0):
    if "CRDS_PATH" not in os.environ:
        raise SystemExit("set CRDS_PATH (the flat comes from the local CRDS cache)")
    f = fits.getdata(f"{os.environ['CRDS_PATH']}/references/jwst/nircam/{hdr0['R_FLAT'].replace('crds://', '')}", "SCI")
    f = f.astype(float)
    return np.where(np.isfinite(f) & (f > 0.3), f, 1.0)


def correct_exposure(epoch, name, deep, deep_w, protect=(), out_dir=None, keep=False, show=False):
    """Correct one exposure; return its measurements.

    protect: [(SkyCoord, {"SW": r, "LW": r})], kept out of the fit; lens tests around the first one.
    out_dir: write the corrected exposure to out_dir/<name>_cmclean.fits. keep: also return the corrected image.
    show: keep small images for figure 2 (they are kept anyway when the first protected position is on the detector).
    """
    with fits.open(f"{epoch}/stage2/{name}_cal.fits") as hd:
        hdr0, before, dq = hd[0].header, hd["SCI"].data.astype(float), hd["DQ"].data
    wsrc = wcs_source(epoch, name)
    hdr = fits.getheader(wsrc, "SCI")
    w = WCS(hdr)
    scale = np.sqrt(hdr["PIXAR_A2"])
    band = "LW" if scale > 0.04 else "SW"
    flat = flat_field(hdr0)

    # the masks
    yy, xx = np.mgrid[:2048, :2048]
    mx, my = (np.rint(v).astype(int) for v in deep_w.all_world2pix(*w.all_pix2world(xx, yy, 0), 0))
    inside = (mx >= 0) & (my >= 0) & (mx < deep.shape[1]) & (my < deep.shape[0])
    deep_here = np.zeros((2048, 2048), bool)
    deep_here[inside] = deep[my[inside], mx[inside]]
    good = ((dq & DO_NOT_USE) == 0) & np.isfinite(before)
    good[:4] = good[-4:] = False
    good[:, :4] = good[:, -4:] = False                                     # reference pixels
    user, mask_from = background_mask(epoch, name)
    own = good & user & ~deep_here                                         # background pixels
    fit = own.copy()
    for k, (c, rad) in enumerate(protect):
        px, py = (float(v) for v in w.world_to_pixel(c))
        r = np.hypot(xx - px, yy - py) * scale
        fit &= r >= rad[band]
        if k == 0:
            lx, ly, r_lens = px, py, r

    # the correction
    sky = np.median(before[own])
    corr = common_mode((before - sky) * flat, fit, own) / flat
    after = before - corr
    if out_dir:
        save_exposure(epoch, name, wsrc, after, f"{out_dir}/{name}_cmclean.fits",
                      f"{CM_TAG}: common-mode 1/f correction (StripeStripper; sigma {CM_SIGMA} px, lambda "
                      f"{CM_LAMBDA}, partner {CM_PARTNER}, {len(protect)} protected regions, deep mask)")

    # what it did
    (sb, sd), (sa, _) = streaks(before, own), streaks(after, own)
    noise = np.random.default_rng(zlib.crc32(name.encode())).standard_normal((2048, 2048))
    floor, _ = streaks(noise - common_mode(noise, fit, own), own)         # pure white noise, same masks
    res = dict(name=name, filter=hdr0["FILTER"], band=band, wcs_from=os.path.basename(os.path.dirname(wsrc)),
               mask_from=mask_from, fit=fit.mean(), deep_added=(deep_here & good & user).mean(), sd=sd,
               rms_ratio=np.nanstd(after[own]) / np.nanstd(before[own]), before=sb, after=sa, floor=floor)

    r = int(round(2.0 / scale))
    if protect:
        xi, yi = int(round(lx)), int(round(ly))
        on_det = r + 10 <= xi < 2048 - r - 10 and r + 10 <= yi < 2048 - r - 10
    else:
        xi = yi = 1024
        on_det = False
    if on_det:                                                             # lens tests
        rng = np.random.default_rng(1)
        ky, kx = np.mgrid[-r:r + 1, -r:r + 1]
        disk = kx**2 + ky**2 <= r**2
        ap = lambda a, cx, cy: np.nansum(a[cy - r:cy + r + 1, cx - r:cx + r + 1][disk])
        cen = rng.integers(r + 10, 2048 - r - 10, size=(300, 2))
        rand = np.array([ap(corr, cx, cy) for cx, cy in cen])
        lens = np.nansum((before - np.nanmedian(before[(r_lens > 3) & (r_lens < 4) & good]))[(r_lens < 2) & good])
        annulus = lambda rr: corr[(rr >= 5) & (rr < 8) & own].mean()
        ann_rand = [annulus(np.hypot(xx - cx, yy - cy) * scale) for cx, cy in cen[:30]]
        res.update(z=(ap(corr, xi, yi) - rand.mean()) / rand.std(),
                   pct=100 * (ap(corr, xi, yi) - rand.mean()) / lens,
                   ring=1000 * (annulus(r_lens) - np.mean(ann_rand)) / sd)
    if on_det or show:          # small images for figure 2: the whole detector (every 4th pixel) and 20" around (xi, yi)
        med = np.nanmedian(before[own])
        sm = lambda img: uniform_filter(np.nan_to_num(img, nan=med), (2, 16))   # 2 rows x 16 columns
        hc = int(round(10 / scale))
        sl = (slice(max(yi - hc, 0), yi + hc), slice(max(xi - hc, 0), xi + hc))
        res["fig"] = dict(full=[a[::4, ::4].astype(np.float32) for a in (sm(before), sm(after), sm(corr))]
                          + [fit[::4, ::4]], zoom=[before[sl], after[sl], corr[sl], fit[sl]],
                          centre_full=(xi / 4, yi / 4), centre_zoom=(xi - sl[1].start, yi - sl[0].start),
                          radius=protect[0][1][band] if on_det else None, scale=scale)
    if keep:
        res["image"] = after
    return res


def save_exposure(epoch, name, wsrc, after, out_file, history):
    """Write the corrected exposure: the aligned file if it exists, else the cal file with the aligned WCS."""
    from stdatamodels.jwst import datamodels
    from jwst.assign_wcs.util import update_fits_wcsinfo
    aligned = wsrc.endswith("_tweakreg.fits")
    with datamodels.open(wsrc if aligned else f"{epoch}/stage2/{name}_cal.fits") as m:
        if not aligned and not wsrc.endswith("_cal.fits"):
            with datamodels.open(wsrc) as src:
                m.meta.wcs = src.meta.wcs
            update_fits_wcsinfo(m)
        m.data = after.astype(np.float32)
        m.add_history_entry(history)
        m.save(out_file)


# ---- figures ------------------------------------------------------------------------------------------------
def block_mean(a, k):
    """Mean over k x k pixel blocks."""
    ny, nx = (s // k * k for s in a.shape)
    return np.nanmean(a[:ny, :nx].reshape(ny // k, k, nx // k, k), axis=(1, 3))


def bare(ax, title):
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def mosaic_centre(w, centre):
    """Pixel position of `centre` (SkyCoord) in a mosaic."""
    return tuple(int(round(float(v))) for v in w.world_to_pixel(centre))


def default_centre(i2d):
    """Without a protected region: the middle of the fully covered 40" field closest to the mosaic's middle.

    (The mosaic's middle pixel itself can fall into the gap between the NIRCam modules.)
    """
    with fits.open(i2d) as hd:
        wht, w = hd["WHT"].data, WCS(hd["SCI"].header)
    k = 16
    frac = uniform_filter(block_mean((wht > 0).astype(float), k),
                          max(1, int(round(40 / (proj_plane_pixel_scales(w).mean() * 3600) / k))), mode="constant")
    yy, xx = np.mgrid[:frac.shape[0], :frac.shape[1]]
    score = np.where(frac >= frac.max() - 1e-6, -np.hypot(yy - frac.shape[0] / 2, xx - frac.shape[1] / 2), -np.inf)
    j, i = np.unravel_index(np.argmax(score), score.shape)
    return w.pixel_to_world(i * k + (k - 1) / 2, j * k + (k - 1) / 2)


def fig_deepmask(pass1_f150w, deep, deep_w, centre, out):
    with fits.open(pass1_f150w) as hd:
        p1 = hd["SCI"].data
    x, y = mosaic_centre(deep_w, centre)
    h = int(20 / (proj_plane_pixel_scales(deep_w).mean() * 3600))      # a 40" field
    sl = (slice(max(y - h, 0), y + h), slice(max(x - h, 0), x + h))
    c, dm = block_mean(p1[sl], 2), block_mean(deep[sl].astype(float), 2) >= 0.5
    _, med, sd = sigma_clipped_stats(c[np.isfinite(c)])
    fig, axs = plt.subplots(1, 2, figsize=(14, 7.3))
    for ax in axs:
        ax.imshow(c, cmap="gray", vmin=med - sd, vmax=med + 2 * sd, origin="lower")
    axs[1].imshow(np.ma.masked_where(~dm, dm), cmap="autumn", alpha=0.45, vmin=0, vmax=1, origin="lower")
    bare(axs[0], "F150W first-pass mosaic, 40″ field, 2 × 2 pixel means (−1σ … +2σ)")
    bare(axs[1], "deep mask (yellow): ≥ 3σ in any band or ≥ 2σ in ≥ 2 bands, grown 0.2″")
    plt.tight_layout()
    plt.savefig(out, dpi=110)
    plt.close(fig)


def fig_exposure(r, out):
    """Before, after, removed and fit pixels: the whole detector and 20" around the lens (detector orientation)."""
    f = r["fig"]
    fig, axs = plt.subplots(2, 4, figsize=(18, 10), layout="constrained")
    where = "the lens" if f["radius"] else "the detector centre"
    for row, (imgs, (cx, cy), what) in enumerate(((f["full"], f["centre_full"], "whole detector, every 4th pixel"),
                                                  (f["zoom"], f["centre_zoom"], f"20″ × 20″ around {where}"))):
        b, a, c, fm = imgs
        sm = (lambda img: img) if row == 0 else (lambda img: uniform_filter(np.nan_to_num(img, nan=np.nanmedian(b[fm])), (2, 16)))
        _, smed, ssd = sigma_clipped_stats(sm(b)[fm])
        for col, (img, title) in enumerate(((sm(b), f"before ({what})"), (sm(a), "after"),
                                            (c, "removed (±0.5 σ_pixel)"), (fm, "pixels in the fit (white)"))):
            ax = axs[row, col]
            if col == 2:
                ax.imshow(img, cmap="RdBu_r", vmin=-0.5 * r["sd"], vmax=0.5 * r["sd"], origin="lower")
            elif col == 3:
                ax.imshow(img, cmap="gray", vmin=0, vmax=1, origin="lower")
            else:
                ax.imshow(img, cmap="gray", vmin=smed - 3 * ssd, vmax=smed + 3 * ssd, origin="lower")
            if f["radius"]:
                rad = f["radius"] / f["scale"] / (4 if row == 0 else 1)
                ax.add_patch(plt.Circle((cx, cy), rad, fill=False, color=C_LW, lw=1.2))
            bare(ax, title)
    note = f"; circle: the {f['radius']:.0f}″ protected region" if f["radius"] else ""
    fig.suptitle(f"{r['name']} ({r['filter']}), detector orientation: rows = read direction, amplifier boundaries "
                 f"every 512 columns. Before/after smoothed over 2 rows × 16 columns (±3σ of that){note}", fontsize=10)
    plt.savefig(out, dpi=100)
    plt.close(fig)


def fig_streaks(res, out):
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.8), gridspec_kw=dict(width_ratios=(1, 1, 1, 0.8)))
    filters = [f for f in FILTERS if any(r["filter"] == f for r in res)]
    for ax, filt in zip(axs, filters):
        rs = [r for r in res if r["filter"] == filt]
        for key, colour, ls, lab in (("before", C_BEFORE, "-", "before (first 1/f pass only)"),
                                     ("after", C_AFTER, "-", "after this step"),
                                     ("floor", C_REF, "--", "white noise after this step (the floor)")):
            v = np.array([r[key] for r in rs])
            ax.fill_between(WIDTHS, *np.percentile(v, (16, 84), axis=0), color=colour, alpha=0.15, lw=0)
            ax.plot(WIDTHS, np.median(v, axis=0), ls, color=colour, lw=2, label=lab)
        ax.axhline(1, color=C_REF, lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(WIDTHS, [str(w) for w in WIDTHS])
        ax.set_xlabel("averaging length along the row [pixels]")
        ax.set_title(f"{filt}: {len(rs)} exposures (median, 16–84 %)", fontsize=10)
        ax.grid(alpha=0.25, lw=0.5)
    axs[0].set_ylabel("scatter of row means / pure pixel noise")
    axs[0].legend(fontsize=9, frameon=False, loc="upper left")
    ax = axs[3]
    for i, filt in enumerate(filters):
        v = [r["rms_ratio"] for r in res if r["filter"] == filt]
        ax.plot(i + np.linspace(-0.2, 0.2, len(v)), v, "o", ms=5, color=C_AFTER, alpha=0.7)
    ax.axhline(1, color=C_REF, lw=0.8)
    ax.set_xticks(range(len(filters)), filters)
    ax.set_ylabel("pixel rms after / before (background)")
    ax.set_title("pixel noise, per exposure", fontsize=10)
    ax.grid(alpha=0.25, lw=0.5, axis="y")
    plt.tight_layout()
    plt.savefig(out, dpi=110)
    plt.close(fig)


def fig_lens_tests(res, out):
    lr = sorted([r for r in res if "z" in r], key=lambda r: (r["band"], r["filter"], r["name"]))
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, key, ylab in zip(axs, ("z", "pct", "ring"),
                             ("z: light removed within 2″ vs 300 random apertures",
                              "light removed within 2″ [% of the lens]", "mean correction 5–8″ from the lens [mσ]")):
        for band, colour in (("SW", C_AFTER), ("LW", C_LW)):
            idx = [i for i, r in enumerate(lr) if r["band"] == band]
            v = np.array([lr[i][key] for i in idx])
            if not len(v):
                continue
            m = v.mean()
            e = 1 / np.sqrt(len(v)) if key == "z" else (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan)
            ax.fill_between([idx[0] - 0.4, idx[-1] + 0.4], m - e, m + e, color=colour, alpha=0.15, lw=0)
            ax.plot([idx[0] - 0.4, idx[-1] + 0.4], [m, m], color=colour, lw=1.5)
            ax.plot(idx, v, "o", ms=7, color=colour, label=f"{band}: mean {m:+.2f} ± {e:.2f}")
        ax.axhline(0, color=C_REF, lw=0.8)
        ax.set_xticks(range(len(lr)), [f"{r['filter']} {r['name'][20:25]}" for r in lr], rotation=90, fontsize=7)
        ax.set_ylabel(ylab, fontsize=9)
        ax.legend(fontsize=9, frameon=False)
        ax.grid(alpha=0.25, lw=0.5, axis="y")
    fig.suptitle("Lens tests for every exposure that contains the lens; line and band: mean ± its error per band; "
                 "0 = no bias", fontsize=10)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    plt.savefig(out, dpi=110)
    plt.close(fig)


def fig_mosaics(pairs, centre, where, out):
    """First-pass vs final mosaic, 30" field; prints the sky-box rms in 0.25" and 1" boxes 8-20" from the centre."""
    fig, axs = plt.subplots(len(pairs), 3, figsize=(16, 5.4 * len(pairs)), squeeze=False)
    for row, (filt, (f_pass1, f_final)) in enumerate(pairs.items()):
        imgs = {}
        for lab, f in (("first pass", f_pass1), ("final", f_final)):
            with fits.open(f) as hd:
                sci, w = hd["SCI"].data, WCS(hd["SCI"].header)
            scale = proj_plane_pixel_scales(w).mean() * 3600
            x, y = mosaic_centre(w, centre)
            h = int(round(20 / scale))
            imgs[lab] = sci[y - h:y + h, x - h:x + h]
        yy, xx = np.mgrid[-h:h, -h:h]
        outer = np.hypot(xx, yy) * scale >= 8
        line = []
        for B in (0.25, 1.0):
            n, rms = int(round(B / scale)), []
            for lab in ("first pass", "final"):
                img = imgs[lab]
                _, med, sd = sigma_clipped_stats(img[outer & np.isfinite(img)])
                keep = outer & np.isfinite(img) & (np.abs(img - med) < 2.5 * sd)
                means = [img[i:i + n, j:j + n][keep[i:i + n, j:j + n]].mean() for i in range(0, 2 * h - n, n)
                         for j in range(0, 2 * h - n, n) if keep[i:i + n, j:j + n].mean() > 0.8]
                rms.append(np.std(means))
            line.append(f"{B}″ boxes {100 * (rms[1] / rms[0] - 1):+.0f} %")
        print(f"  {filt}, sky rms 8–20″ from the centre, first pass -> final: " + ", ".join(line))
        for lab in imgs:                    # each mosaic minus its own sky: skymatch sets the pedestals independently
            imgs[lab] = imgs[lab] - sigma_clipped_stats(imgs[lab][outer & np.isfinite(imgs[lab])])[1]
        k, b = int(round(15 / scale)), (3 if scale < 0.04 else 2)          # 30" field, 3 x 3 (SW) or 2 x 2 (LW) blocks
        blocks = lambda img: block_mean(img[h - k:h + k, h - k:h + k], b)
        _, med, sd = sigma_clipped_stats(blocks(imgs["final"])[blocks(outer.astype(float)) == 1])
        for col, (t, img) in enumerate((("first pass", imgs["first pass"]), ("final", imgs["final"]),
                                        ("difference (removed)", imgs["first pass"] - imgs["final"]))):
            lo, hi = (-3 * sd, 3 * sd) if col == 2 else (med - 3 * sd, med + 3 * sd)
            axs[row, col].imshow(blocks(img), cmap="gray", vmin=lo, vmax=hi, origin="lower")
            bare(axs[row, col], f"{filt}: {t}" + (f"   (sky rms {', '.join(line)})" if col == 2 else ""))
    fig.suptitle(f"30″ × 30″ around {where}, north up, each mosaic minus its sky, block means of 3 × 3 (SW) or 2 × 2 "
                 "(LW) pixels, ±3σ of the final mosaic. The final mosaics are the ones in stage3/.", fontsize=10)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    plt.savefig(out, dpi=100)
    plt.close(fig)


# ---- main -------------------------------------------------------------------------------------------------------
def summary(res):
    i = [WIDTHS.index(w) for w in (8, 32, 128)]
    fmt = lambda v: "/".join(f"{x:.2f}" for x in v[i])
    print("streaks (scatter of 8/32/128-pixel row means / pure noise; median per filter), before -> after [floor]:")
    for filt in FILTERS:
        rs = [r for r in res if r["filter"] == filt]
        if not rs:
            continue
        med = lambda key: np.median([r[key] for r in rs], axis=0)
        print(f"  {filt}: {fmt(med('before'))} -> {fmt(med('after'))} [{fmt(med('floor'))}]; pixel rms × "
              f"{med('rms_ratio'):.3f}; fit uses {100 * med('fit'):.0f} % of the pixels (deep mask "
              f"{100 * med('deep_added'):.0f} % beyond the first pass's mask)")
    for band in ("SW", "LW"):
        lr = [r for r in res if "z" in r and r["band"] == band]
        if lr:
            sem = lambda key: np.std([r[key] for r in lr], ddof=1) / np.sqrt(len(lr))
            mean = lambda key: np.mean([r[key] for r in lr])
            print(f"lens tests, {band}, {len(lr)} exposures: z {mean('z'):+.2f} ± {1 / np.sqrt(len(lr)):.2f}; removed "
                  f"{mean('pct'):+.2f} ± {sem('pct'):.2f} % of the lens light within 2″; ring 5–8″ "
                  f"{mean('ring'):+.1f} ± {sem('ring'):.1f} mσ")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 epilog="Details: the module docstring and README.md.")
    ap.add_argument("epoch", help="epoch folder (stage2/, stage1/flicker_masks/, cmclean/pass1/, ...)")
    ap.add_argument("out", help="output folder (created)")
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--lens", nargs=2, metavar=("RA", "DEC"), help="protect 7\" (SW) / 12\" (LW) around it")
    where.add_argument("--region", metavar="FILE", help="DS9 region file (fk5/icrs circles and points)")
    where.add_argument("--interactive", action="store_true", help="click on the lens in the first-pass mosaic")
    ap.add_argument("--save", action="store_true", help="also write the corrected exposures (~120 MB each)")
    ap.add_argument("--nproc", type=int, default=int(os.environ.get("NSLOTS", 4)), help="threads (default NSLOTS or 4)")
    args = ap.parse_args()
    if not args.interactive:
        plt.switch_backend("Agg")
    epoch, out = os.path.abspath(args.epoch), os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()

    pass1 = {re.search(r"clear-(f\d+w)", f).group(1).upper(): f
             for f in sorted(glob.glob(f"{epoch}/cmclean/pass1/*_i2d.fits"))}

    # protected regions
    if args.lens:
        protect = [(parse_coord(*args.lens), dict(LENS_RADIUS))]
    elif args.region:
        protect = read_region(args.region)
    elif args.interactive:
        show = pass1.get("F150W") or next(iter(pass1.values()), None) or next(iter(sorted(glob.glob(f"{epoch}/stage3/*_i2d.fits"))), None)
        if show is None:
            raise SystemExit("no mosaic to click on")
        protect = [(pick_interactive(show), dict(LENS_RADIUS))]
        plt.switch_backend("Agg")
    else:
        protect = []
    write_region(protect, f"{out}/protect.reg")
    for c, r in protect:
        print(f"protected: {c.to_string('hmsdms', precision=2)} ({c.ra.deg:.6f}, {c.dec.deg:.6f}), "
              f"{r['SW']:g}″ SW / {r['LW']:g}″ LW")
    if not protect:
        print("protected: nothing (no --lens, --region or --interactive)")
    centre, where = None, ""                       # figures 1 and 5 need a centre; both need first-pass mosaics
    if protect:
        centre, where = protect[0][0], "the lens"
    elif pass1:
        centre, where = default_centre(pass1.get("F150W", next(iter(pass1.values())))), "a fully covered field"

    deep_file = f"{out}/deepmask.fits"
    if os.path.exists(deep_file):
        print(f"deep mask: reusing {deep_file}")
    else:
        if sorted(pass1) != sorted(FILTERS):
            raise SystemExit(f"first-pass mosaics of {', '.join(FILTERS)} needed in {epoch}/cmclean/pass1/")
        print("deep mask from the first-pass mosaics:")
        build_deep_mask(pass1, deep_file)
    with fits.open(deep_file) as hd:
        deep, deep_w = hd[0].data > 0, WCS(hd[0].header)
    prod = f"{epoch}/cmclean/deepmask.fits"
    if os.path.exists(prod) and prod != deep_file:
        p = fits.getdata(prod) > 0
        print(f"  differs from {prod} in {(p != deep).sum() if p.shape == deep.shape else 'shape'} pixels")
    if "F150W" in pass1:
        fig_deepmask(pass1["F150W"], deep, deep_w, centre, f"{out}/fig1_deepmask.png")

    names = sorted(os.path.basename(f)[:-len("_cal.fits")] for f in glob.glob(f"{epoch}/stage2/*_cal.fits"))
    if not names:
        raise SystemExit(f"no exposures in {epoch}/stage2/")
    first = {}                                     # without a lens: figure 2 shows each filter's first exposure
    for n in names:
        first.setdefault(fits.getval(f"{epoch}/stage2/{n}_cal.fits", "FILTER"), n)
    wfrom = {os.path.basename(os.path.dirname(wcs_source(epoch, n))) for n in names}
    print(f"correcting {len(names)} exposures ({args.nproc} threads; WCS from {', '.join(sorted(wfrom))}"
          + ("; WARNING: pre-alignment WCS" if "stage2" in wfrom else "") + ")")
    with ThreadPoolExecutor(args.nproc) as pool:
        res = list(pool.map(lambda n: correct_exposure(epoch, n, deep, deep_w, protect, out if args.save else None,
                                                       show=not protect and n in first.values()), names))
    masks = {r["mask_from"] for r in res}
    print(f"  done, {time.time() - t0:.0f} s; first-pass masks: {', '.join(sorted(masks))}")
    summary(res)

    cols = ["name", "filter", "band", "wcs_from", "mask_from", "fit", "deep_added", "sd", "rms_ratio"]
    t = Table(rows=[[r[c] for c in cols] for r in res], names=cols)
    for key in ("before", "after", "floor"):
        for k, w in enumerate(WIDTHS):
            t[f"{key}_{w}"] = [r[key][k] for r in res]
    for key in ("z", "pct", "ring"):
        t[key] = [r.get(key, np.nan) for r in res]
    t.meta["comments"] = ["StripeStripper: before/after/floor_<w> = scatter of w-pixel row means / pure noise; "
                          "z, pct, ring: lens tests around the first protected position (NaN = not on the detector)"]
    t.write(f"{out}/stripestripper_results.ecsv", overwrite=True)

    for filt in FILTERS:
        r = next((r for r in res if r["filter"] == filt and "fig" in r), None)
        if r:
            fig_exposure(r, f"{out}/fig2_exposure_{filt}.png")
    fig_streaks(res, f"{out}/fig3_streaks.png")
    if any("z" in r for r in res):
        fig_lens_tests(res, f"{out}/fig4_lens_tests.png")
    pairs = {}
    for filt, f in pass1.items():
        final = f"{epoch}/stage3/{os.path.basename(f)}"
        if os.path.exists(final):
            pairs[filt] = (f, final)
    if pairs:
        print("mosaics (first pass vs the final mosaics in stage3/):")
        fig_mosaics(dict(sorted(pairs.items())), centre, where, f"{out}/fig5_mosaics.png")
    print(f"results and figures in {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
