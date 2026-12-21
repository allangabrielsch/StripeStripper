# StripeStripper

**Takes the last 1/f stripes off JWST/NIRCam images**, after STScI's `clean_flicker_noise` has done what it can.

Each pixel's 1/f noise is estimated from the pixels that the detector's other three amplifiers read at the same
instant, using background sky only, and then subtracted. The object you care about (a lens, a galaxy) is
protected, and the script checks that none of its light is removed.

Written by Allan Schweinfurth; cleaned up by Claude (Opus 5.5). It was developed for the NIRCam imaging of the
lensed supernova SN 2025wny (GO 5564 obs 1, GO 12574 obs 3), and all numbers below come from that data.

![Before, after, and what was removed](docs/exposure_F150W.png)
*One F150W exposure of 2026-10-29, in detector orientation (rows are the read direction). Top: the whole detector. Bottom:
20″ × 20″ around the lens. From left to right: before, after (both smoothed over 2 rows × 16 columns), the
pattern removed, and the pixels used by the fit. The circle is the protected region around the lens.*

## Why

NIRCam's 1/f noise shows up as streaks along the detector rows. `clean_flicker_noise` with `fit_by_channel=True`
removes one offset per row and amplifier, which is the slow part of that noise. What it leaves are streaks that vary
*along* a row, over tens to hundreds of pixels. In this data, means over 8/32/128 pixels along a row still scattered
1.3/1.8/2.3× as much as pure pixel noise would. The NSClean option (`fit_method=fft`) is limited to NIRSpec in
jwst 3.0.

## How it works

The four amplifiers read their 512-column stripes at the same time, and amplifiers 2 and 4 read right to left:

```
one detector row, all four amplifiers reading at once (one pixel per 10 µs)
 amp 1          | amp 2          | amp 3          | amp 4
 col 0 → 511    | col 1023 → 512 | col 1024→1535  | col 2047 → 1536
```

So every pixel has three **twins**, the pixels the other amplifiers read at the same instant. Much of the 1/f noise
comes from electronics the amplifiers share, so the twins carry the same offset, while they see unrelated sky
512–1536 columns away. Lined up by read time, the amplifiers' residuals correlate at 0.63 (SW) and 0.35 (LW); lined
up by column position, at only about 0.1. That makes about 90 % (SW) and 55 % (LW) of the leftover noise shared,
and so removable.

For each exposure:

1. Undo the flat and subtract the sky: `y = (cal − sky) × flat`. Read noise enters before flat fielding.
2. Reorder to read time: 4 amplifiers × 2048 rows × 512 read instants.
3. Fit only background pixels: DQ good, outside the first pass's source mask, outside the **deep mask** (below),
   outside the **protected regions**, and no > 4σ outliers.
4. Remove each amplifier's fixed profile along the row: sky gradients and the "picture frame" at the edges.
5. **Leave one out:** amplifier *k*'s estimate is the Gaussian-weighted (σ = 8 read instants) average of the other
   three only, so a source can never subtract its own light.
6. Near a boundary shared by two amplifiers, the neighbour's twin is also a neighbour on the sky. That amplifier is
   dropped within 64 read instants of the boundary.
7. Shrink toward zero where few twins are usable: `c = S / (N + 0.5)`.
8. Subtract the median of `c` along each amplifier row, so the first pass's row offsets stay as they are.
9. `corrected = cal − c / flat`, everywhere.

**The deep mask.** A faint source missing from the per-exposure masks looks like shared noise to the other
amplifiers, which then subtract a negative copy of it at its twins. So sources are found in first-pass mosaics,
which are 2–3× deeper than one exposure. A pixel is masked if it is ≥ 3σ in any band or ≥ 2σ in at least two
bands: the 1/f streaks are 2σ "sources" in one band, but they don't repeat in the next. The mask is grown by 0.2″.

**Protected regions.** A bright extended object next to an amplifier boundary feeds its own halo into its twins.
Around the lens of SN 2025wny, 7″ (SW) and 12″ (LW) keep that below the noise. A 5″ disk left a ring at 5–8″.

## Results (SN 2025wny, both epochs, 160 exposures)

![Streaks before and after](docs/streaks.png)
*The 2026-10-29 epoch (80 exposures). Scatter of row means against the averaging length, as a multiple of pure pixel noise: before (grey), after (blue),
and pure white noise after the same correction (dashed), which is the lowest this metric can go. Right: the change
in pixel rms per exposure.*

| | SW (F115W, F150W) | LW (F277W) |
|---|---|---|
| Row streaks at 8 / 32 / 128 px, × pure noise | 1.3 / 1.8 / 2.3 → 1.15 / 1.37 / 1.57 | 1.22 / 1.62 / 2.00 → 1.18 / 1.47 / 1.67 |
| White-noise floor of that metric | 1.06 / 1.14 / 1.18 | 1.10 / 1.26 / 1.30 |
| Pixel rms | −3 % | −1 % |
| Mosaic sky rms in 0.25″ / 1″ boxes | −10…−12 % / −7…−9 % | −1 % / 0…−1 % |
| Lens light removed within 2″ (8 exposures per band and epoch) | +0.03 ± 0.20 %, +0.13 ± 0.25 % | −0.01 ± 0.02 %, −0.01 ± 0.03 % |

- Fake sources injected without a mask keep their flux to within −1…+2 %. `clean_flicker_noise`'s row median takes
  8–12 % of such a source.
- LW gains little: only about 55 % of its leftover noise is shared, and its masks remove more pixels.

![Mosaics](docs/mosaics.png)
*2026-10-29, 30″ around the lens: first-pass mosaic, final mosaic, and their difference (the sky rms change is in the titles).*

## Usage

Run it in an environment with the `jwst` pipeline (tested with jwst 3.0.0, photutils 3.1, astropy 8.0), with
`CRDS_PATH` pointing to a local CRDS cache that holds the NIRCam flats.

```
python stripestripper.py EPOCH_DIR OUT_DIR [--lens RA DEC | --region FILE | --interactive] [--save] [--nproc N]
```

It takes about 3 min for 80 exposures with 16 threads, and up to about 2 GB per thread.

**What to protect:**

| Option | What it protects |
|---|---|
| `--lens RA DEC` | 7″ (SW) / 12″ (LW) around the position (degrees or sexagesimal) |
| `--region FILE` | a DS9 region file in fk5/icrs: `circle(ra,dec,r")` protects r in both bands, `point(ra,dec)` gets 7″/12″ |
| `--interactive` | shows the first-pass mosaic; zoom with the toolbar, click on the lens, close the window. The click snaps to the brightest smoothed pixel within 1″ |
| none | nothing is protected: fine for an empty field, not near a bright extended object |

Every run writes the protected positions to `OUT_DIR/protect.reg`, which `--region` reads back. On a cluster, pick
the lens interactively once on a machine with a display, then run the batch job with `--region`.

**Inputs** (an epoch folder laid out like this):

| Path | What |
|---|---|
| `stage2/*_cal.fits` | the exposures after `calwebb_image2`, without resampling (SCI, DQ) |
| `stage1/flicker_masks/<name>_usermask.fits` or `<name>_mask.fits` | the first pass's background mask (1 = background); `clean_flicker_noise --save_mask=True` writes `*_mask.fits`. Without one, only the deep mask is used |
| `align/*_tweakreg.fits` | the aligned WCS; if gone, taken from `stage3/*_crf.fits`, else from the cal files (pre-alignment) |
| `cmclean/pass1/*_i2d.fits` | first-pass mosaics of F115W, F150W and F277W: `calwebb_image3` on the aligned, uncorrected exposures with `--steps.outlier_detection.skip=True --steps.source_catalog.skip=True` |
| `stage3/*_i2d.fits` | the final mosaics (optional, for figure 5) |

**Outputs** (in `OUT_DIR`):

| File | What |
|---|---|
| `deepmask.fits` | the deep mask on the F150W grid (reused when present) |
| `protect.reg` | the protected positions |
| `stripestripper_results.ecsv` | per exposure: streak levels (before, after, white-noise floor) at 1–256 px, pixel rms ratio, fraction of pixels in the fit, lens tests |
| `fig1_deepmask.png` | the deep mask on the first-pass F150W mosaic |
| `fig2_exposure_<filter>.png` | one exposure per filter: before, after, removed, fit pixels |
| `fig3_streaks.png` | streak level against averaging length, before and after |
| `fig4_lens_tests.png` | light removed at the lens, per exposure (only with a protected region) |
| `fig5_mosaics.png` | first-pass vs final mosaic, and the difference |
| `<name>_cmclean.fits` | with `--save` only: the corrected exposures (about 120 MB each), ready for `calwebb_image3` |

**The lens tests**, for every exposure that contains the first protected position:
- **z:** the light removed within 2″, compared with 300 random 2″ apertures;
- **%:** the same light as a percentage of the lens light within 2″;
- **ring:** the mean correction 5–8″ from the lens, compared with 30 random annuli, in thousandths of the pixel noise.

## Limitations

- A strip about 20 pixels wide along each shared amplifier boundary stays nearly uncorrected (step 6).
- What remains is 1/f noise that differs between the amplifiers, which no common-mode correction can reach.
- The `ERR` arrays are not changed. Rescale them to the measured pixel rms before using them as weights.
- The filters are fixed to F115W, F150W and F277W (the deep mask needs all three), and the deep mask lives on the
  F150W grid. Other filter sets need `FILTERS` and `build_deep_mask` adapted.
- skymatch's default "mode" statistic changes slightly between the first and the final pass (about 0.01–0.02 MJy/sr
  per detector in SW). This comes from noise in that statistic, not from this correction. Fit a local sky in models.
