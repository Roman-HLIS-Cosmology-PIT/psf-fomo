# psf-fomo with the Piff configs of `../piff/`

`initial_check.py` runs psf-fomo on one exposure with the same Piff config as the plain
Piff example (`../piff/pit_l2.yaml` or `soc_l2.yaml`: same model, selection and shape
method; only the input files change):

1. detection on every SCA, as Piff reads the images, and one joint star catalog with a
   `psf_flag` column (PSF star candidates = 0), written where the config's input expects it.
   With `USE_GAIA = True` (default) only Gaia stars are kept, their wmom size is measured
   on Piff's stamps and the size–magnitude locus of each SCA is selected
   (`locus_scaNN.png`); with `USE_GAIA = False` a quicker selection on SEP's `r50`;
2. Piff's initial model (before any fit iteration) compared with the data:
   - `size_mag.png`: detections, Gaia matches and PSF star candidates;
   - `initial_mean_stamps.png`: mean data, model and residual stamps, all SCAs;
   - `initial_sca_residuals.png`: mean residual stamp of each SCA;
   - `initial_moment_residuals.png`: model − data dT/T, de1, de2 (wmom, 0.4″);
   - `initial_moment_field.png`: the same across the focal plane;
3. optionally (`RUN_FIT = True`) the fit and the same plots (`fitted_*.png`).

The config it uses is written to `OUT/piff.yaml`; `piffify OUT/piff.yaml` gives the same
fit as step 3.

Edit the settings at the top of the script (data type, config, files, SCAs, filter,
catalog and output paths) and run

```bash
python initial_check.py
```

or run its steps one by one in a notebook. Needs `sep` (`pip install ".[utils]"`); SOC
files also `asdf` and `gwcs`; the Gaia query `astroquery` and network access (or set
`GAIA_CATALOG` to a Gaia file). Usage of the functions: `docs/piff_run.md`.
