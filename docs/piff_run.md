# `psf_fomo.piff_run`: Piff on Roman L2 exposures

An interface to Piff's own configuration and execution, for whole exposures (all SCAs at
once). Everything is a Piff config: `PiffRun.run` gives the same PSF as `piffify` on the
same config, and the config can be written as a YAML file for `piffify`. Plain Piff configs
and SLURM scripts for the same inputs are in `examples/piff/`.

## Inputs

`l2_input(data_type, files, catalog, filter_name, scas=None, stamp_size=25, **options)`
builds Piff's `input` field.

| `data_type` | `files` | Piff input |
|---|---|---|
| `'PIT-L2'` | one HLIS PIT ffov FITS file (image HDU number = SCA) | `Files`: `image_ext` = SCAs (default all 18), `noise` / `gain` from each HDU header (`BKGNDVAR`, `EQVGAIN`, via `ImageHeaderValue`), `sky: median`, `badpix_zeros: True` |
| `'SOC-L2'` | SOC L2 ASDF files, one per SCA (list or glob pattern) | `RomanFiles` (image, noise, gain, DQ mask from the file): `ramp_fit: uniform` (data + dumo), `sky: sep` |

- The chip number of each image is its SCA: the HDU number (PIT) or the file's
  `meta.instrument.detector` (SOC). Piff's RomanOptics uses it to choose the SCA.
- SOC glob patterns are expanded to an explicit, sorted list (Piff reads the SCA of each
  image from an explicit list only). `scas=[...]` picks files by their detector.
- `catalog`: one FITS catalog per exposure with `ra`, `dec` in degrees; Piff keeps, for each
  SCA, the rows on that SCA.
- `filter_name`: F name (`'F158'`) or GalSim name (`'H158'`), given explicitly.
- `**options`: any Piff input option, applied last, e.g. `flag_col='psf_flag'`,
  `sky='median'`, `ramp_fit='optimal'`, `good_dq_bits=4`.

SOC files need the `asdf` and `gwcs` packages, and `sep` for `sky: sep`.

## Star catalogs

`detect_stars(input, detection_config=None, kron_factor=2.5, min_radius=1.75)` runs SEP
on every image of an `input` field, read as Piff reads it (`read_images`: same sky
subtraction, mask and background-only weights; the input's catalog is not needed), and
returns one joint catalog: `sca`, `ra`, `dec` [deg], `x`, `y` (1-based image pixels),
`flux_auto`, `snr_auto_bkg` (background and read noise only), `r50` [pix], `clean`, and the
other columns of `psf_fomo.utils.detect.measure_sources`.

`flag_psf_stars(catalog, min_snr=20, max_snr=None, min_sep=1.0, size_nsigma=3,
max_masked=None, reject_deblended=True)` adds `psf_flag` (0 = PSF star candidate; bits:
1 deblended, 2 low S/N, 4 high S/N, 8 size off the SCA's stellar `r50` locus, 16 neighbor
closer than `min_sep` arcsec, 32 masked aperture, 64 no valid photometry) and `r50_locus`.
The locus is the most common `r50` of the detections passing the other cuts, with a width
from their scaled MAD. Piff skips rows with `psf_flag != 0` when the input has
`flag_col='psf_flag'`; its own `select` cuts still apply.

`flag_psf_stars` recomputes only its own bits (1–64) and keeps the ones set by the steps
below.

### Gaia stars and the size–magnitude locus

A cleaner selection keeps only Gaia stars and selects them on a moment size measured on the
stamps Piff fits:

```python
cat = detect_stars(inp)
cat = match_gaia_stars(cat, gaia_catalog=None, obs_time=observation_time(inp))
cat = measure_stars(cat, inp)                               # T_wmom_0.4, mag_auto, ...
cat, loci = select_psf_locus(cat, size="T_wmom_0.4", mag_max=None)
cat = flag_psf_stars(cat, min_snr=20, min_sep=1.0, size_nsigma=None)
write_catalog(cat, "stars.fits")
loci[11].plot(); plot_size_mag(cat, size="T_wmom_0.4")
```

- `match_gaia_stars(catalog, gaia_catalog=None, obs_time=None, radius_arcsec=0.11,
  margin_arcsec=10)`: `psf_fomo.utils.detect.match_gaia` (mutual nearest neighbors, Gaia
  proper motion moved to `obs_time`). Gaia is queried from the archive per SCA
  (`query_gaia_catalog`; needs `astroquery` and network access) unless a Gaia table or file
  is given. Unmatched detections get bit 128 (`no_gaia`).
- `observation_time(input)`: `DATE-OBS` / `MJD-OBS` of the FITS headers, or the start time
  of the first SOC ASDF file; None (with a warning in the match) when missing.
- `measure_stars(catalog, input, algorithms=("wmom",), wmom_fwhm=(0.4,), zeropoint=0)`:
  Piff's input cuts the stamps (same stamp size, sky, mask and weights as the fit) and
  `psf_fomo.moments.measure.measure_star` measures them: `T_<a>` [arcsec²], `sigma_<a>`
  [arcsec], `e1_<a>`, `e2_<a>`, `flux_<a>`, `flag_<a>` (−1 = no stamp), and
  `mag_auto` = `zeropoint` − 2.5 log10 `flux_auto`.
- `select_psf_locus(catalog, size="T_wmom_0.4", mag="mag_auto", order=1, k=3, mag_max=None,
  bright_limit=None, gaia_only=True, **settings)`: `psf_fomo.piff_datafit.locus.select_locus`
  on each SCA (locus center a polynomial of the position, band ±k robust σ, saturation turn
  detected from the data). Bits: 256 off locus, 512 saturated, 1024 fainter than `mag_max`,
  2048 size not measured; an SCA with too few stars for a locus gets 256 for all its stars
  (with a warning). Returns the catalog (with `locus_reason`) and `{sca: LocusResult}`.

`write_catalog(catalog, path)` writes it as FITS; `plot_size_mag(catalog, size="r50",
mag=None, sca=None)` shows size against magnitude (`mag_auto` when present) with the Gaia
matches and the candidates marked. Needs `sep`.

## Full config

`piff_config(input, psf, select=None, output=None, joint=True, nproc=1,
shape_method='wmom', shape_weight_fwhm=0.4, verbose=1)`

- `psf`: a `PiffFitConfig` (the same model builder as for simulations: `set_optics`,
  `add_kernel`, `add_pixelgrid`, `set_outliers`, `set_iterations`) or a Piff `psf` dict.
- Default (`joint=True`): one PSF for all SCAs. RomanOptics has one set of aberrations per
  SCA (and gets `nproc`); other components (PixelGrid, kernels) are one model across the
  focal plane, interpolated in field coordinates. `joint=False`: one independent PSF per SCA
  (Piff's `SingleChip`, `nproc` SCAs in parallel).
- `select`: Piff's `select` field (e.g. `min_snr`, `max_snr_weight`, `size_reject`,
  `min_sep`, `reserve_frac`, `seed`).
- `output`: Piff's `output` field, or just its `file_name`.
- `shape_method`: Piff's global shape method for the whole run (selection cuts, model
  initialization, shape statistics). Default wmom with a 0.4″ FWHM weight.

## Running

```python
from psf_fomo.piff_simfit import PiffFitConfig
from psf_fomo.piff_run import PiffRun, l2_input, piff_config, load_piff_run

inp = l2_input("PIT-L2", "ffov_files/ffov_664.fits", "star_cats/stars_664.fits", "H158")
model = PiffFitConfig()
model.set_optics("free", max_zernike=12, prior_sigma=3e-3)
model.add_pixelgrid(size=5, order=2)
model.set_outliers(chisq_nsigma=10, max_remove=0.03, max_centroid=0.2)
config = piff_config(inp, model, select={"min_snr": 50, "min_sep": 1.0},
                     output="output/ffov_664.piff", nproc=18)

run = PiffRun(config)
run.write_yaml("output/piff.yaml")   # piffify output/piff.yaml gives the same PSF
start = run.initialize()             # the initial model, before any fit iteration
res = run.run()                      # Piff's fit, writes output/ffov_664.piff
res.sca_summary                      # one row per SCA
```

- `PiffRun.run(write_output=True)`: `piff.process` (Input → Select → fit) and Piff's
  Output (`.piff` file, `stats`) when the config has an `output` field. Piff's global shape
  method is restored afterwards.
- `PiffRun.initialize()`: the same Input, Select and PSF; then, once for a joint fit (or per
  SCA with `joint=False`), what Piff's `fit` does before iterating (flux/center and parameter initialization,
  one reflux), followed by the model Poisson update of the weights and a reflux. Nothing is
  written.
- `PiffRun.from_yaml(path)`: a run from any Piff YAML config.

## Results

`PiffRunResult`:

- `psf` (one PSF for a joint fit, a `SingleChipPSF` for per-SCA fits; `psf_of(sca)` gives
  the PSF used for one SCA), `config`,
  `stars` (fit and reserve stars with their stamps), `objects` (every object Piff made a
  stamp of, before the selection).
- `table`: one row per star: `sca`, `x`, `y` (native pixels), `u`, `v` (arcsec), `flux`,
  `center_u`, `center_v` (arcsec), `chisq`, `dof`, `reserve`, `flagged`.
- `sca_summary`: one row per SCA: `n_fit`, `n_reserve`, `n_flagged`, `chisq`, `dof`,
  `chisq_dof` (unflagged fit stars), `niter`, `max_iter`, `hit_max_iter` (Piff used every
  allowed iteration).
- `stars_of(sca=None, which='fit'|'reserve'|'all')`, `scas`.
- `save(folder)`: `psf.piff`, `piff.yaml`, `stars.fits`, `sca_summary.fits`, `run.yaml`.

Model vs data (for an initialized or a fitted run):

- `compute_moments(algorithms=('wmom',), wmom_fwhm=(0.4,))`: moments of each data stamp and
  of the model drawn on the same stamp (Piff's flux and center; measured about the catalog
  position with the same weight). Table `moments`: `sca`, `x`, `y`, `u`, `v`, `reserve`,
  `algorithm`, `T_ref` / `T_model` (data / model, arcsec²), `e1_*`, `e2_*`, `dT_T`, `de1`,
  `de2` (model − data), `flag` (0 = usable). `moment_summary()`: means and errors.
- `plot_mean_stamps(which)`: mean data, model and residual stamps of all SCAs (each star
  divided by its flux).
- `plot_sca_residuals(which)`: mean residual stamp of each SCA, one color scale.
- `plot_moment_residuals(algorithm)`: histograms of dT/T, de1, de2, fit and reserve stars.
- `plot_moment_field(algorithm, which)`: the same at the star positions across the focal
  plane (field coordinates u, v).

```python
start = run.initialize()
start.compute_moments()
start.plot_sca_residuals()
start.plot_moment_field()
```

Comparing runs of the same stars (e.g. the initial and the fitted model):
`compare_runs([start, res])` gives one row per SCA with χ²/dof and the mean dT/T, de1, de2
of each run; `plot_compare([start, res])` overlays their residual histograms.

A complete example (detection, catalog, initial model vs data, optional fit) with the Piff
configs of `examples/piff/`: `examples/psf_fomo/initial_check.py`.

`load_piff_run(piff_file, config)` reads a `.piff` file (from `piffify` or `save`) with the
config that made it; the stamps are re-read from the images through the config's input, as
Piff's `plotify` does (without the `max_snr_weight` cap or the model Poisson term of the
fit).
