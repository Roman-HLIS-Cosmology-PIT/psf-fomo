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


def test_flag_psf_stars_keeps_gaia_and_locus_bits():
    from psf_fomo.piff_run.detect import FLAG_NO_GAIA, FLAG_OFF_LOCUS
    n = 10
    cat = Table({"sca": np.ones(n, int), "ra": 10 + np.arange(n) * 1e-3, "dec": np.zeros(n),
                 "flux_auto": np.full(n, 100.0), "snr_auto_bkg": np.full(n, 100.0),
                 "r50": np.full(n, 1.2), "extract_flag": np.zeros(n, int),
                 "psf_flag": np.zeros(n, np.int32)})
    cat["psf_flag"][0] = FLAG_NO_GAIA
    cat["psf_flag"][1] = FLAG_OFF_LOCUS | FLAG_LOW_SNR      # stale cut bit is recomputed
    out = flag_psf_stars(cat, min_snr=20, size_nsigma=None)
    assert out["psf_flag"][0] == FLAG_NO_GAIA
    assert out["psf_flag"][1] == FLAG_OFF_LOCUS
    assert np.all(out["psf_flag"][2:] == 0)


def test_select_psf_locus_bits():
    from psf_fomo.piff_run import select_psf_locus
    from psf_fomo.piff_run.detect import FLAG_BAD_SIZE, FLAG_NO_GAIA, FLAG_OFF_LOCUS
    rng = np.random.default_rng(2)
    n = 60
    cat = Table({"sca": np.repeat([3, 11], n // 2), "x": rng.uniform(1, 4088, n),
                 "y": rng.uniform(1, 4088, n), "mag_auto": rng.uniform(-12, -8, n),
                 "T_wmom_0.4": 0.03 * (1 + rng.normal(0, 0.01, n)),
                 "flag_wmom_0.4": np.zeros(n, int), "gaia_match": np.ones(n, bool),
                 "psf_flag": np.zeros(n, np.int32)})
    cat["T_wmom_0.4"][0] = 0.06                              # galaxy-sized
    cat["flag_wmom_0.4"][1] = 1                              # failed measurement
    cat["gaia_match"][2] = False
    cat["psf_flag"][2] = FLAG_NO_GAIA                        # not used by the locus
    out, loci = select_psf_locus(cat)
    assert set(loci) == {3, 11}
    flag = np.asarray(out["psf_flag"])
    assert flag[0] & FLAG_OFF_LOCUS and out["locus_reason"][0] == "off_locus"
    assert flag[1] & FLAG_BAD_SIZE
    assert flag[2] == FLAG_NO_GAIA and out["locus_reason"][2] == ""
    assert np.sum(flag == 0) >= n - 6
    # Too few stars on an SCA: warned, all its stars flagged off_locus.
    few = cat[:3].copy()
    few["sca"] = 7
    with pytest.warns(UserWarning, match="no locus"):
        out, loci = select_psf_locus(few, gaia_only=False)
    assert loci == {} and np.all(out["psf_flag"] & FLAG_OFF_LOCUS)


def test_observation_time_from_fits_header(tmp_path):
    from astropy.io import fits
    from psf_fomo.piff_run import observation_time
    path = tmp_path / "ffov.fits"
    header = fits.Header({"DATE-OBS": "2027-05-01T10:00:00"})
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.zeros((4, 4)), header=header)]
                 ).writeto(path)
    when = observation_time({"image_file_name": str(path), "image_ext": [1]})
    assert when.isot.startswith("2027-05-01T10:00:00")


def test_gaia_moments_locus_on_ffov(pit_files):
    pytest.importorskip("sep")
    from psf_fomo.piff_run import match_gaia_stars, measure_stars, select_psf_locus
    folder, ffov, truth_cat = pit_files
    inp = l2_input("PIT-L2", ffov, folder / "gaia_cat.fits", "H158", scas=[3, 11, 16],
                   stamp_size=21, flag_col="psf_flag")
    cat = detect_stars(inp, verbose=False)
    gaia = Table.read(truth_cat)
    gaia["source_id"] = np.arange(len(gaia))
    with pytest.warns(UserWarning, match="no observation time"):
        cat = match_gaia_stars(cat, gaia_catalog=gaia, verbose=False)
    assert np.sum(cat["gaia_match"]) == len(gaia)            # every injected star matched

    cat = measure_stars(cat, inp)
    matched = np.asarray(cat["gaia_match"], dtype=bool)
    assert np.all(cat["flag_wmom_0.4"][matched] == 0)
    T = np.asarray(cat["T_wmom_0.4"])[matched]
    assert np.all(np.isfinite(T) & (T > 0))
    assert np.all(np.isfinite(cat["mag_auto"][matched]))

    cat, loci = select_psf_locus(cat)
    assert set(loci) == {3, 11, 16}
    assert set(cat["locus_reason"][~matched]) <= {""}
    cat = flag_psf_stars(cat, min_snr=20, size_nsigma=None)
    assert np.sum(cat["psf_flag"] == 0) >= 0.8 * len(gaia)
    fig = plot_size_mag(cat, size="T_wmom_0.4", sca=11)
    assert len(fig.axes[0].collections) == 3                 # detections, Gaia, candidates
    loci[11].plot()


def test_piff_property_cols_do_not_follow_radec_rows(pit_files):
    """Piff keeps each image's rows of an ra/dec catalog for the positions but reads
    property_cols from the uncut catalog (measure_stars matches by position instead);
    flag_col is applied before that and is correct."""
    import piff
    folder, ffov, truth_cat = pit_files
    truth = Table.read(truth_cat)
    truth["row"] = np.arange(len(truth))
    truth["flag"] = np.zeros(len(truth), int)
    truth["flag"][16:32] = 1                                  # all stars of SCA 11
    path = folder / "rows.fits"
    truth.write(path, overwrite=True)
    inp = l2_input("PIT-L2", ffov, path, "H158", scas=[3, 11, 16], stamp_size=21,
                   property_cols=["row"])
    objects, _, _, _ = piff.Input.process(inp, {"input": inp}, logger=piff.setup_logger(0))
    rows = {c: sorted(int(o.data.properties["row"]) for o in objects
                      if o.data.properties["chipnum"] == c) for c in (3, 11, 16)}
    assert rows[3] == list(range(16)) and rows[16] == list(range(16))   # not 32..47
    inp["flag_col"] = "flag"
    objects, _, _, _ = piff.Input.process(inp, {"input": inp}, logger=piff.setup_logger(0))
    assert {o.data.properties["chipnum"] for o in objects} == {3, 16}
