# Changelog

## Branch `roman_cycle10` (unreleased)

Works with the `roman_cycle10` branches of GalSim and Piff (Cycle 10 Roman reference data,
installed with `galsim_download_roman`).

- `galsim.roman.getWCS` calls use its new signature: the simulation's Roman WCS
  (`set_wcs('roman', ..., pa=...)`) and `L2Image.check_orientation(pa_deg=...)` take the
  position angle of the telescope V3 axis (GalSim's `telescope_PA`);
  `check_orientation(pa_is_fpa=...)` was removed.
- Piff configs written by psf-fomo use Piff's current key names (`image_ext`, `weight_ext`,
  `badpix_ext`, `cat_ext`) and `ImageHeaderValue` for header values (`noise`, `gain`).
- Removed `PiffDataFit.set_attitude` and `attitude_support()`: Piff's RomanOptics orients the
  PSF from the image WCS and has no attitude options. `L2Image.attitude` is kept (recorded
  only).
- RomanOptics `nominal_interp` follows Piff's new options (`direct`, `bilinear2`,
  `triangle2c`, `quadratic2c`, `bilinear3`, `spline3`, `bilinear5`) in
  `PiffFitConfig.set_optics` and `RomanSimulation.set_psf_model`; the default is Piff's
  `bilinear3` (3×3 grid of sample PSFs per SCA; was `bilinear`, the 4 corners). Piff's old
  names `bilinear` / `five_point` (also in saved settings) are translated to `bilinear2` /
  `quadratic2c`. `direct` is refused for the `'fast'` truth mode (use `'exact'`).
- Default moments are `wmom` with a 0.4″ FWHM weight: `StarCatalog.select_stars` (new
  `shape_weight_fwhm`; selections saved earlier keep `gauss`), `StarCatalog.measure` and
  `measure_objects` (`algorithms=("wmom",)`).
- New `psf_fomo.piff_run` (`docs/piff_run.md`): Piff runs on whole L2 exposures, HLIS PIT
  ffov files (`'PIT-L2'`) or SOC L2 ASDF files (`'SOC-L2'`). `l2_input`, `piff_config`
  (all SCAs fitted jointly by default, per SCA with `joint=False`), `PiffRun` (`run` as
  `piffify`,
  `initialize`, `write_yaml`, `from_yaml`), `PiffRunResult` (per-star and per-SCA tables,
  `compute_moments`, `plot_mean_stamps`, `plot_sca_residuals`, `plot_moment_residuals`,
  `plot_moment_field`), `load_piff_run`; `detect_stars` (SEP on every SCA as Piff reads the
  images, one joint catalog), `flag_psf_stars` (`psf_flag` for Piff's `flag_col`),
  `write_catalog`, `plot_size_mag`, `compare_runs` and `plot_compare` (e.g. initial vs
  fitted model).
- `piff_run`: Gaia-based PSF star selection on the joint catalog: `match_gaia_stars`
  (`observation_time`, `query_gaia_catalog`), `measure_stars` (moments on Piff's stamps),
  `select_psf_locus` (size–magnitude locus per SCA); new `psf_flag` bits 128–2048;
  `flag_psf_stars` keeps bits it does not set; `plot_size_mag` takes any size and
  magnitude column and one SCA.
- `utils.detect.measure_sources(..., to_world=None)`: optional pixel → sky function (for
  images without a FITS WCS header).
- `examples/psf_fomo/initial_check.py`: detection, catalog and initial model vs data with
  the Piff configs of `examples/piff/`.
- `examples/piff/`: plain Piff configurations (`pit_l2.yaml` for HLIS PIT ffov files,
  `soc_l2.yaml` for SOC L2 ASDF files; RomanOptics convolved with the fixed charge
  diffusion plus a PixelGrid; joint fits of all SCAs, per-SCA form described) and
  SLURM scripts to run
  `piffify` on many exposures.

## 0.1.0 (unreleased)

First version shared with others.

- Simulation module (`psf_fomo.sim`): Roman star images with controlled PSF errors, Gaussian
  or Roman noise, simple or Roman WCS, save/load, YAML configuration.
- Moments module (`psf_fomo.moments`): Piff's moment algorithms on native, noiseless and
  oversampled images; comparisons between simulations.
- Piff fits of simulations (`psf_fomo.piff_simfit`): model builder (`PiffFitConfig`), in-memory and
  file-based fits, diagnostics, ρ statistics, plots.
- Reference solver (`psf_fomo.reference`): joint χ² optimum of the fitted model.
- Real-data fits (`psf_fomo.piff_datafit`): L2 images, detection catalogs, star selection, Piff
  fits, reference optimum; synthetic L2 files from simulations
  (`psf_fomo.piff_datafit.synthetic`).
- Helpers for real data (`psf_fomo.utils`, optional dependencies `pip install ".[utils]"`):
  ASDF → FITS conversion (`convert_asdf_to_fits`), SEP detection catalogs with
  optional Gaia matching (`detect_sources`), and their plots (`plot_detections`,
  `plot_detection_sizes`).
- Piff pinned to `main` at `280064f`.
- Kernel models: signed `GaussianMoments` (ours) and Piff's `GaussianBlur` (kind `'blur'`).
  The former broadening-only `GaussianMoments(signed=False)` (kind `'positive'`) was removed;
  use `'blur'`.
- Star selection cuts for simulation fits (`PiffSimFit.set_cuts`), the same as for real
  data and built by one function (`piff_simfit.fitting.make_cuts`). Default `min_sep` = 2.5″ for
  both (simulations: per observation); rejected stars in `PiffSimFitResult.rejected`.
- Roman noise kinds `set_noise('roman-L1')` (every `galsim.roman` effect, uncorrected) and
  `set_noise('roman-L2')` (without nonlinearity, IPC and quantization, which L1 → L2
  processing removes); the earlier `'roman'` is refused for new settings and loads as
  `'roman-L1'` from saved configurations.
- Chromatic by default: simulations draw chromatic PSFs with a flat SED
  (`set_chromatic('flat' | file | galsim.SED | None)`); `PiffFitConfig` fits a monochromatic
  RomanOptics by default (`set_optics(chromatic=False)`); `chromatic=True` is allowed only
  for RomanOptics alone (Piff draws Convolve and Sum models without the stars' SEDs) and
  `piff_config` refuses it otherwise; real-data fits with a chromatic model assume a flat SED
  for every star (`PiffDataFit.set_sed`). Saved chromatic simulations
  include `sed.fits` for Piff's file input.
- Truth optical PSF modes, `set_psf_model(spatial_interpolation=...)`: `'fast'` (default;
  Piff's corner blending with each corner summed over the filter once per SCA and
  observation), `'piff'` (Piff's model, drawn as Piff draws it) and `'exact'`
  (`galsim.roman.getPSF` at each star). The sum over the filter in `'fast'` and `'exact'`
  uses `n_waves` wavelengths (10 by default; None = every 5 nm). Configurations
  saved without `spatial_interpolation` load as `'piff'`.
- Measured sizes are in arcsec: `T` (and every `T_*` column) in arcsec², `sigma` in arcsec,
  in the moments, Piff-validation and real-data tables (earlier: native pix² and pix).
  Moment tables saved before are converted when loaded. Kernel parameters stay in pix².
- Component images include the native pixel response by default
  (`component_image(..., include_pixel=True)`, also `plot_components`); new
  `plot_component_images()` on fit results: every model component alone at one position,
  native and oversampled.
- Roman science frame everywhere: needs a GalSim with its science-frame update (GalSim
  `main`), whose `galsim.roman` WCS and PSFs are in the frame of L2 files. `L2Image` has no
  `frame` option and fits files as they are (a working copy only to clean non-finite pixels,
  `image_cleaned.fits`); removed `flip_axis`, `flip_wcs_header`, `compare_frames`,
  `to_science_frame`, `simulation_to_l2(frame=...)` and the `x_l2`, `y_l2` columns. Fits
  saved on the earlier flipped working copy are refused by `load_data_fit`.
- Plot colors are named matplotlib colors; American spelling throughout.
- `PiffDataFit.set_attitude` is off by default (experimental; needs unreleased GalSim/Piff
  changes, see `attitude_support()`). (Removed on branch `roman_cycle10`.)
