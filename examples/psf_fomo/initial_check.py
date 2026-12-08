"""Initial check of one Roman exposure with psf-fomo, using the Piff config of ../piff/.

1. Read the Piff config (model, selection, shape method) from ../piff/pit_l2.yaml (or
   soc_l2.yaml) and point its input at this exposure.
2. Detect sources on every SCA (the images as Piff reads them), keep the Gaia stars,
   measure their wmom size on Piff's stamps, select the size–magnitude locus per SCA, apply
   the remaining cuts, and write the joint catalog that Piff reads (``flag_col: psf_flag``).
   With USE_GAIA = False: the quick selection (S/N, neighbors, SEP r50 locus) instead.
3. Piff's initial model (no fit) and the data: mean stamps, mean residual per SCA, and
   moment residuals (wmom, 0.4″ weight) as histograms and across the focal plane.
4. Optionally the full fit (as piffify) and the same plots.

The config used is written to OUT/piff.yaml: ``piffify OUT/piff.yaml`` gives the same fit as
step 4. Edit the settings below and run ``python initial_check.py``, or run the steps one
by one in a notebook. Needs ``sep`` (``pip install ".[utils]"``); the Gaia query needs
``astroquery`` and network access (or set GAIA_CATALOG to a Gaia table file).
"""
from pathlib import Path

import matplotlib.pyplot as plt

from psf_fomo.io import read_yaml
from psf_fomo.piff_run import (PiffRun, compare_runs, detect_stars, flag_psf_stars,
                               l2_input, match_gaia_stars, measure_stars, observation_time,
                               plot_compare, plot_size_mag, select_psf_locus, write_catalog)

# Settings ------------------------------------------------------------------------------
DATA_TYPE = "PIT-L2"                       # or "SOC-L2"
CONFIG = Path(__file__).resolve().parent.parent / "piff" / "pit_l2.yaml"   # soc_l2.yaml
FILES = "ffov_files/ffov_664.fits"         # SOC-L2: a list or glob of the ASDF files
SCAS = None                                # e.g. [3, 11, 16]; None = all
FILTER = "H158"
CATALOG = "star_cats/stars_664.fits"       # written in step 2
OUT = Path("check_664")                    # plots, piff.yaml, and the fit if RUN_FIT
USE_GAIA = True                            # Gaia stars + wmom locus; False: quick r50 cuts
GAIA_CATALOG = None                        # None: query the Gaia archive; or a FITS file
MAG_MAX = None                             # faint limit of the locus (mag_auto units)
RUN_FIT = False
# ----------------------------------------------------------------------------------------


def save(fig, name):
    fig.savefig(OUT / name, dpi=120, bbox_inches="tight")
    plt.close(fig)


def diagnose(result, prefix):
    """Moments and the comparison plots of an initialized or fitted run."""
    print(result.sca_summary)
    result.compute_moments(algorithms=("wmom",), wmom_fwhm=(0.4,))
    print(result.moment_summary())
    save(result.plot_mean_stamps(), f"{prefix}_mean_stamps.png")
    save(result.plot_sca_residuals(), f"{prefix}_sca_residuals.png")
    save(result.plot_moment_residuals(), f"{prefix}_moment_residuals.png")
    save(result.plot_moment_field(), f"{prefix}_moment_field.png")


OUT.mkdir(parents=True, exist_ok=True)

# 1. The Piff config: the same model, selection and shape method as for piffify; the input
#    is rebuilt for this exposure (same keys as in the YAML file).
config = read_yaml(CONFIG)
config["input"] = l2_input(DATA_TYPE, FILES, CATALOG, FILTER, scas=SCAS,
                           stamp_size=config["input"]["stamp_size"], flag_col="psf_flag")
config["output"]["dir"] = str(OUT)
config["output"]["file_name"] = "psf.piff"

# 2. Detection on every SCA → one catalog with sca, ra, dec and psf_flag (0 = candidate).
#    Piff's own selection (config["select"]) still applies to the candidates.
catalog = detect_stars(config["input"])
if USE_GAIA:
    catalog = match_gaia_stars(catalog, gaia_catalog=GAIA_CATALOG,
                               obs_time=observation_time(config["input"]))
    catalog = measure_stars(catalog, config["input"])           # T_wmom_0.4 on Piff's stamps
    catalog, loci = select_psf_locus(catalog, size="T_wmom_0.4", mag_max=MAG_MAX)
    catalog = flag_psf_stars(catalog, min_snr=20, min_sep=1.0, size_nsigma=None)
    for sca, locus in loci.items():
        save(locus.plot(), f"locus_sca{sca:02d}.png")
    save(plot_size_mag(catalog, size="T_wmom_0.4"), "size_mag.png")
else:
    catalog = flag_psf_stars(catalog, min_snr=20, min_sep=1.0, size_nsigma=3)
    save(plot_size_mag(catalog), "size_mag.png")
write_catalog(catalog, CATALOG)
print(f"{len(catalog)} detections, {int((catalog['psf_flag'] == 0).sum())} PSF candidates")

run = PiffRun(config)
run.write_yaml(OUT / "piff.yaml")

# 3. The initial model vs the data.
start = run.initialize()
diagnose(start, "initial")

# 4. The fit (same as piffify OUT/piff.yaml), compared the same way.
if RUN_FIT:
    result = run.run()
    diagnose(result, "fitted")
    print(compare_runs([start, result]))        # per SCA: χ²/dof and mean residuals
    save(plot_compare([start, result]), "initial_vs_fitted.png")
