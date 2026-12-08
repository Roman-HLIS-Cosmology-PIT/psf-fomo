"""Piff runs on Roman L2 exposures, all SCAs of an exposure at once.

An interface to Piff's own configuration and execution: everything here is a Piff config,
and `PiffRun.run` gives the same PSF as ``piffify`` on that config.

- `l2_input`: Piff's ``input`` field for HLIS PIT ffov files (``'PIT-L2'``) or SOC L2 ASDF
  files (``'SOC-L2'``); chip number = SCA.
- `piff_config`: the full Piff config (all SCAs fitted jointly by default, or per SCA with
  ``SingleChip``);
  the model from a `psf_fomo.piff_simfit.PiffFitConfig` or a Piff ``psf`` dict.
- `PiffRun`: ``run`` (as ``piffify``), ``initialize`` (the initial model, no fit),
  ``write_yaml`` / ``from_yaml``.
- `PiffRunResult`, `load_piff_run`: the PSF with its stars, per-star and per-SCA tables,
  data vs model moments and plots (`psf_fomo.piff_run.plotting`); reloaded from a ``.piff``
  file and its config.
- `detect_stars`, `flag_psf_stars`, `write_catalog` (`psf_fomo.piff_run.detect`): one
  joint star catalog of an exposure (SEP on every SCA, read as Piff reads it), with a
  ``psf_flag`` column for Piff's ``flag_col``; `match_gaia_stars`, `measure_stars`
  (moments on Piff's stamps) and `select_psf_locus` (size–magnitude locus per SCA) for a
  Gaia-based selection.

Plain Piff configs and batch scripts for the same inputs: ``examples/piff/``.
"""
from .config import DATA_TYPES, l2_input, piff_config
from .detect import (detect_stars, flag_psf_stars, match_gaia_stars, measure_stars,
                     observation_time, read_images, select_psf_locus, write_catalog)
from .plotting import compare_runs, plot_compare, plot_size_mag
from .run import PiffRun, PiffRunResult, load_piff_run

__all__ = ["DATA_TYPES", "l2_input", "piff_config", "PiffRun", "PiffRunResult",
           "load_piff_run", "detect_stars", "flag_psf_stars", "match_gaia_stars",
           "measure_stars", "observation_time", "select_psf_locus", "read_images",
           "write_catalog", "plot_size_mag", "compare_runs", "plot_compare"]
