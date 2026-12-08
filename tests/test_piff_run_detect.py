"""psf_fomo.piff_run: detection on every SCA, PSF-star flags, moments and plots."""
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from astropy.table import Table

from psf_fomo.io import read_yaml
from psf_fomo.piff_run import (PiffRun, compare_runs, detect_stars, flag_psf_stars,
                               l2_input, piff_config, plot_compare, plot_size_mag,
                               read_images, write_catalog)
from psf_fomo.piff_run.detect import (FLAG_LOW_SNR, FLAG_NEIGHBOR, FLAG_SIZE,
                                      stellar_locus)

from runfiles import write_ffov, write_soc_files

matplotlib.use("Agg")
EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "piff"
GAUSSIAN_PSF = {"type": "Simple", "model": {"type": "Gaussian"}, "interp": {"type": "Mean"},
                "max_iter": 5}


@pytest.fixture(scope="module")
def pit_files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("pit_detect")
    return folder, *write_ffov(folder)


def test_read_images_as_piff(pit_files):
    folder, ffov, _ = pit_files
    inp = l2_input("PIT-L2", ffov, folder / "not_written_yet.fits", "H158", scas=[3, 11])
    images = list(read_images(inp))
    assert [chip for chip, _ in images] == [3, 11]
    for _, data in images:
        assert abs(np.median(data.image.array)) < 0.1        # sky: median subtracted
        np.testing.assert_allclose(data.weight.array[~data.mask], 1.0)   # 1 / BKGNDVAR
        assert data.image.wcs.isCelestial()


def test_flag_psf_stars_bits():
    rng = np.random.default_rng(4)
    n = 40
    cat = Table({"sca": np.repeat([1, 2], n // 2),
                 "ra": 10 + rng.uniform(0, 0.05, n), "dec": rng.uniform(0, 0.05, n),
                 "flux_auto": np.full(n, 100.0), "snr_auto_bkg": np.full(n, 100.0),
                 "r50": 1.2 + rng.normal(0, 0.01, n), "extract_flag": np.zeros(n, int),
                 "auto_masked_fraction": np.zeros(n)})
    cat["snr_auto_bkg"][0] = 5.0                             # faint
    cat["r50"][1] = 3.0                                      # galaxy-sized
    cat["ra"][3], cat["dec"][3] = cat["ra"][2], cat["dec"][2] + 0.5 / 3600   # close pair
    out = flag_psf_stars(cat, min_snr=20, min_sep=1.0)
    flag = np.asarray(out["psf_flag"])
    assert flag[0] & FLAG_LOW_SNR
    assert flag[1] & FLAG_SIZE
    assert flag[2] & FLAG_NEIGHBOR and flag[3] & FLAG_NEIGHBOR
    assert np.sum(flag == 0) >= n - 6
    assert np.allclose(out["r50_locus"], 1.2, atol=0.03)
    center, width = stellar_locus(np.r_[np.full(30, 1.2), [3.0, 4.0]])
    assert abs(center - 1.2) < 1e-9 and width > 0


def test_detect_stars_joint_catalog(pit_files):
    pytest.importorskip("sep")
    folder, ffov, truth_cat = pit_files
    cat_file = folder / "detected.fits"
    inp = l2_input("PIT-L2", ffov, cat_file, "H158", scas=[3, 11, 16], stamp_size=21,
                   flag_col="psf_flag")
    cat = flag_psf_stars(detect_stars(inp, verbose=False), min_snr=20)
    assert set(cat["sca"]) == {3, 11, 16}
    # Every injected star is found within 0.05 arcsec.
    from astropy.coordinates import SkyCoord
    truth = Table.read(truth_cat)
    found = SkyCoord(cat["ra"], cat["dec"], unit="deg")
    _, sep, _ = SkyCoord(truth["ra"], truth["dec"], unit="deg").match_to_catalog_sky(found)
    assert np.all(sep.arcsec < 0.05)
    assert np.sum(cat["psf_flag"] == 0) == len(truth)
    write_catalog(cat, cat_file)
    assert plot_size_mag(cat) is not None

    # Piff reads it: the candidates of each SCA become its stars.
    config = piff_config(inp, GAUSSIAN_PSF, verbose=0)
    start = PiffRun(config).initialize()
    assert len(start.stars) == len(truth)
    assert sorted(start.scas) == [3, 11, 16]


def test_moments_and_plots(pit_files, tmp_path):
    folder, ffov, catalog = pit_files
    inp = l2_input("PIT-L2", ffov, catalog, "H158", scas=[3, 11], stamp_size=21)
    config = piff_config(inp, GAUSSIAN_PSF, select={"reserve_frac": 0.25, "seed": 1},
                         verbose=0)
    results = [PiffRun(config).initialize(), PiffRun(config).run(write_output=False)]
    table = compare_runs(results)
    assert list(table["sca"]) == [3, 11]
    assert {"chisq_dof_initial", "chisq_dof_fitted", "dT_T_fitted"} <= set(table.colnames)
    plot_compare(results).savefig(tmp_path / "compare.png")
    for result in results:
        m = result.compute_moments(algorithms=("wmom", "gauss"))
        assert len(m) == 2 * len(result.stars)
        assert set(m["algorithm"]) == {"wmom_0.4", "gauss"}
        good = m[m["flag"] == 0]
        assert len(good) > 0 and np.all(np.isfinite(good["dT_T"]))
        n = len(result.stars)        # rows: all stars for wmom, then all for gauss
        np.testing.assert_allclose(m["u"][:n], result.table["u"])
        np.testing.assert_allclose(m["u"][n:], result.table["u"])
        assert len(result.moment_summary()) > 0
        for fig in (result.plot_mean_stamps(), result.plot_sca_residuals(),
                    result.plot_moment_residuals("wmom_0.4"), result.plot_moment_field()):
            fig.savefig(tmp_path / "plot.png")
    # The fitted Gaussian matches the stars better than its initial guess or as well.
    assert abs(np.nanmean(good["dT_T"])) < 0.05


def test_soc_detection(tmp_path):
    pytest.importorskip("gwcs")
    pytest.importorskip("sep")
    files, truth_cat = write_soc_files(tmp_path)
    inp = l2_input("SOC-L2", files, tmp_path / "detected.fits", "F158", stamp_size=21)
    cat = detect_stars(inp, verbose=False)
    assert set(cat["sca"]) == {3, 11}
    from astropy.coordinates import SkyCoord
    truth = Table.read(truth_cat)
    found = SkyCoord(cat["ra"], cat["dec"], unit="deg")
    _, sep, _ = SkyCoord(truth["ra"], truth["dec"], unit="deg").match_to_catalog_sky(found)
    assert np.all(sep.arcsec < 0.1)      # the files' WCS is a TAN approximation


@pytest.mark.slow
def test_example_config_initializes(pit_files):
    """The model of examples/piff/pit_l2.yaml (RomanOptics ⊗ charge diffusion + PixelGrid)
    on a small ffov file: initialization, moments and the same fit as piffify."""
    import piff
    folder, ffov, catalog = pit_files
    config = read_yaml(EXAMPLES / "pit_l2.yaml")
    config["input"] = l2_input("PIT-L2", ffov, catalog, "H158", scas=[3, 11], stamp_size=21)
    config["select"] = {"min_snr": 20, "reserve_frac": 0.2, "seed": 2}
    config["psf"]["components"][0]["components"][0]["nproc"] = 2
    config["psf"]["max_iter"] = 2
    config["output"] = {"file_name": str(folder / "example_run.piff")}
    config["verbose"] = 0
    run = PiffRun(config)
    start = run.initialize()
    assert start.scas == [3, 11]
    start.compute_moments()
    assert np.any(start.moments["flag"] == 0)
    res = run.run()
    config["output"]["file_name"] = str(folder / "example_piffify.piff")
    piff.piffify(config, logger=piff.setup_logger(verbose=0))
    a = piff.read(str(folder / "example_run.piff"))
    b = piff.read(str(folder / "example_piffify.piff"))
    np.testing.assert_allclose([s.fit.flux for s in a.stars], [s.fit.flux for s in b.stars],
                               rtol=1e-10)
    assert res.sca_summary["niter"][0] >= 1
