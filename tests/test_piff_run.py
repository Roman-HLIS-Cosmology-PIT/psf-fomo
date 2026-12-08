"""psf_fomo.piff_run: Piff configs for L2 exposures, and runs equal to piffify."""
import copy

import numpy as np
import piff
import pytest

from psf_fomo.piff_run import PiffRun, l2_input, load_piff_run, piff_config
from psf_fomo.piff_run.config import SOC_CHIPNUM
from psf_fomo.piff_simfit import PiffFitConfig

from runfiles import write_ffov, write_soc_files

# Cheap model for runs: one Gaussian per SCA.
GAUSSIAN_PSF = {"type": "Simple", "model": {"type": "Gaussian"}, "interp": {"type": "Mean"},
                "max_iter": 5}
SELECT = {"min_snr": 20, "reserve_frac": 0.25, "seed": 3}


def test_pit_input():
    inp = l2_input("PIT-L2", "ffov_1.fits", "stars_1.fits", "F158", scas=[3, 11],
                   flag_col="psf_flag")
    assert inp["image_file_name"] == "ffov_1.fits"
    assert inp["image_ext"] == [3, 11]
    assert inp["chipnum"] == "@input.image_ext"
    assert inp["noise"] == {"type": "ImageHeaderValue", "key": "BKGNDVAR"}
    assert inp["gain"] == {"type": "ImageHeaderValue", "key": "EQVGAIN"}
    assert inp["sky"] == "median" and inp["badpix_zeros"] is True
    assert inp["bandpass"] == {"type": "RomanBandpass", "name": "H158"}
    assert (inp["ra_col"], inp["dec_col"], inp["stamp_size"]) == ("ra", "dec", 25)
    assert inp["flag_col"] == "psf_flag"
    assert l2_input("PIT-L2", "f.fits", "c.fits", "H158")["image_ext"] == list(range(1, 19))
    # Options override the defaults.
    assert l2_input("PIT-L2", "f.fits", "c.fits", "H158", sky=5.0)["sky"] == 5.0


def test_input_errors():
    with pytest.raises(ValueError, match="data_type"):
        l2_input("L2", "f.fits", "c.fits", "H158")
    with pytest.raises(TypeError, match="one ffov file"):
        l2_input("PIT-L2", ["a.fits", "b.fits"], "c.fits", "H158")
    for scas in ([0], [19], [3, 3], []):
        with pytest.raises(ValueError, match="scas"):
            l2_input("PIT-L2", "f.fits", "c.fits", "H158", scas=scas)
    with pytest.raises(ValueError, match="filter"):
        l2_input("PIT-L2", "f.fits", "c.fits", "F999")
    with pytest.raises(ValueError, match="no files match"):
        l2_input("SOC-L2", "nowhere/*.asdf", "c.fits", "H158")


def test_soc_input_expands_patterns(tmp_path):
    for sca in (11, 2):
        (tmp_path / f"exp_wfi{sca:02d}_cal.asdf").touch()
    inp = l2_input("SOC-L2", str(tmp_path / "exp_wfi*_cal.asdf"), "c.fits", "H158")
    assert inp["type"] == "RomanFiles"
    assert inp["image_file_name"] == [str(tmp_path / "exp_wfi02_cal.asdf"),
                                      str(tmp_path / "exp_wfi11_cal.asdf")]
    assert inp["ramp_fit"] == "uniform" and inp["sky"] == "sep"
    assert inp["chipnum"] == SOC_CHIPNUM


def test_soc_input_selects_scas_from_files(tmp_path):
    asdf = pytest.importorskip("asdf")
    for sca in (2, 5, 11):
        tree = {"roman": {"meta": {"instrument": {"detector": f"WFI{sca:02d}"}}}}
        asdf.AsdfFile(tree).write_to(tmp_path / f"f{sca}.asdf")
    files = sorted(str(p) for p in tmp_path.glob("*.asdf"))
    inp = l2_input("SOC-L2", files, "c.fits", "H158", scas=[11, 2])
    assert inp["image_file_name"] == [str(tmp_path / "f11.asdf"), str(tmp_path / "f2.asdf")]
    with pytest.raises(ValueError, match=r"SCA\(s\) \[7\]"):
        l2_input("SOC-L2", files, "c.fits", "H158", scas=[7])


def test_piff_config_joint_and_single_chip():
    inp = l2_input("PIT-L2", "f.fits", "c.fits", "H158")
    model = PiffFitConfig()
    model.set_optics("pinned")
    model.add_pixelgrid(size=5, order=2)

    # Default: one joint fit; RomanOptics gets nproc.
    config = piff_config(inp, model, select={"min_snr": 50}, output="out.piff", nproc=6)
    psf = config["psf"]
    assert psf["type"] == "Sum"
    optics = psf["components"][0]["components"][0]
    assert optics["type"] == "RomanOptics" and optics["filter_name"] == "H158"
    assert optics["nproc"] == 6
    assert config["shape_method"] == "wmom" and config["shape_weight_fwhm"] == 0.4
    assert config["select"] == {"min_snr": 50}
    assert config["output"] == {"file_name": "out.piff"}
    assert "modules" not in config

    single = piff_config(inp, model, joint=False, nproc=6, shape_method="hsm")
    psf = single["psf"]
    assert psf["type"] == "SingleChip" and psf["single_type"] == "Sum" and psf["nproc"] == 6
    assert "nproc" not in psf["components"][0]["components"][0]
    assert single["shape_method"] == "hsm" and "shape_weight_fwhm" not in single
    assert "output" not in single and "select" not in single

    # A psf dict is used as given (only wrapped); a SingleChip dict is kept.
    config = piff_config(inp, GAUSSIAN_PSF, joint=False)
    assert config["psf"]["single_type"] == "Simple"
    assert config["psf"]["model"] == GAUSSIAN_PSF["model"]
    assert piff_config(inp, config["psf"], joint=False)["psf"] == config["psf"]
    assert piff_config(inp, GAUSSIAN_PSF)["psf"] == GAUSSIAN_PSF
    with pytest.raises(ValueError, match="joint=False"):
        piff_config(inp, config["psf"])


def _star_arrays(stars):
    """Positions, fit results and status of stars, sorted by (chipnum, x, y)."""
    def params(p):  # a Sum stores one array per component
        return np.concatenate([np.ravel(q) for q in p]) if isinstance(p, list) else np.ravel(p)
    rows = sorted(
        (s["chipnum"], s.image_pos.x, s.image_pos.y, s.fit.flux, *s.fit.center, s.fit.chisq,
         *params(s.fit.params), s.is_reserve, s.is_flagged) for s in stars)
    return np.array(rows, dtype=float)


def assert_same_psf(psf1, psf2):
    """Same chips, stars, fitted parameters and χ² (to round-off); joint or per SCA."""
    np.testing.assert_allclose(_star_arrays(psf1.stars), _star_arrays(psf2.stars),
                               rtol=1e-10, atol=1e-12)
    if isinstance(psf1, piff.SingleChipPSF):
        assert sorted(psf1.psf_by_chip) == sorted(psf2.psf_by_chip)
        pairs = [(psf1.psf_by_chip[c], psf2.psf_by_chip[c]) for c in psf1.psf_by_chip]
    else:
        assert not isinstance(psf2, piff.SingleChipPSF)
        pairs = [(psf1, psf2)]
    for p1, p2 in pairs:
        assert p1.niter == p2.niter
        np.testing.assert_allclose(p1.chisq, p2.chisq, rtol=1e-10)


@pytest.fixture(scope="module")
def pit_files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("pit")
    return folder, *write_ffov(folder)


def pit_config(folder, ffov, catalog, name, scas=(3, 11, 16), joint=False):
    inp = l2_input("PIT-L2", ffov, catalog, "H158", scas=list(scas), stamp_size=21)
    return piff_config(inp, GAUSSIAN_PSF, select=SELECT, output=str(folder / name),
                       joint=joint, verbose=0)


@pytest.mark.parametrize("joint", [True, False])
def test_run_equals_piffify(pit_files, joint):
    folder, ffov, catalog = pit_files
    run = PiffRun(pit_config(folder, ffov, catalog, f"run_{joint}.piff", joint=joint))
    res = run.run()
    assert res.output_file == str(folder / f"run_{joint}.piff")
    assert isinstance(res.psf, piff.SingleChipPSF) != joint
    assert res.scas == [3, 11, 16]
    assert set(res.sca_summary["sca"]) == {3, 11, 16}
    assert np.all(res.sca_summary["n_fit"] > 0) and np.all(res.sca_summary["n_reserve"] > 0)

    # piffify on the YAML file written by the run (as from the command line).
    run.write_yaml(folder / f"piff_{joint}.yaml")
    config = piff.read_config(str(folder / f"piff_{joint}.yaml"))
    config["output"]["file_name"] = str(folder / f"piffify_{joint}.piff")
    piff.piffify(config, logger=piff.setup_logger(verbose=0))

    from_run = piff.read(str(folder / f"run_{joint}.piff"))
    from_piffify = piff.read(str(folder / f"piffify_{joint}.piff"))
    assert_same_psf(from_run, from_piffify)
    assert_same_psf(res.psf, from_piffify)


def test_run_keeps_the_shape_method(pit_files):
    folder, ffov, catalog = pit_files
    before = (piff.get_shape_method(), piff.get_shape_weight_fwhm())
    PiffRun(pit_config(folder, ffov, catalog, "shape.piff", scas=[3])).run(write_output=False)
    assert (piff.get_shape_method(), piff.get_shape_weight_fwhm()) == before
    assert not (folder / "shape.piff").exists()


@pytest.mark.parametrize("joint", [True, False])
def test_initialize_and_load(pit_files, tmp_path, joint):
    folder, ffov, catalog = pit_files
    name = f"init_{joint}.piff"
    config = pit_config(folder, ffov, catalog, name, scas=[3, 16], joint=joint)
    start = PiffRun(config).initialize()
    assert start.initialized_only
    assert start.scas == [3, 16]
    if not joint:
        assert sorted(start.psf.psf_by_chip) == [3, 16]
    assert np.all(start.sca_summary["niter"] == 0)
    assert np.all(np.isfinite(start.sca_summary["chisq_dof"]))
    for sca in (3, 16):
        stars, rows = start.stars_of(sca)
        assert len(stars) == len(rows) > 0 and np.all(rows["sca"] == sca)
        image = start.psf.draw(x=80.0, y=80.0, chipnum=sca, stamp_size=21)
        assert image.array.sum() > 0
    assert not (folder / name).exists()

    # Save and reload: the stamps come back from the images through the config's input.
    res = PiffRun(config).run()
    res.save(tmp_path / "saved")
    loaded = load_piff_run(tmp_path / "saved" / "psf.piff", tmp_path / "saved" / "piff.yaml")
    assert_same_psf(loaded.psf, res.psf)
    assert loaded.objects is None
    by_pos = {(s["chipnum"], round(s.image_pos.x, 6), round(s.image_pos.y, 6)): s
              for s in res.stars}
    for s in loaded.stars:
        orig = by_pos[(s["chipnum"], round(s.image_pos.x, 6), round(s.image_pos.y, 6))]
        np.testing.assert_array_equal(s.image.array, orig.image.array)
    np.testing.assert_allclose(loaded.table["flux"], res.table["flux"])


def test_soc_run_equals_piffify(tmp_path):
    pytest.importorskip("gwcs")
    pytest.importorskip("sep")
    files, catalog = write_soc_files(tmp_path)
    inp = l2_input("SOC-L2", files, catalog, "F158", stamp_size=21)
    config = piff_config(inp, GAUSSIAN_PSF, select=SELECT, output=str(tmp_path / "run.piff"),
                         joint=False, verbose=0)
    res = PiffRun(config).run()
    assert res.scas == [3, 11]            # chip numbers read from the files' detector names

    piffify_config = copy.deepcopy(config)
    piffify_config["output"]["file_name"] = str(tmp_path / "piffify.piff")
    piff.piffify(piffify_config, logger=piff.setup_logger(verbose=0))
    assert_same_psf(piff.read(str(tmp_path / "run.piff")),
                    piff.read(str(tmp_path / "piffify.piff")))


@pytest.mark.slow
def test_romanoptics_run_equals_piffify(pit_files):
    """Joint RomanOptics (pinned, 2 SCAs in parallel) + PixelGrid; also its initialization."""
    folder, ffov, catalog = pit_files
    model = PiffFitConfig()
    model.set_optics("pinned")
    model.add_pixelgrid(size=5, order=0)
    model.set_iterations(max_iter=3)
    inp = l2_input("PIT-L2", ffov, catalog, "H158", scas=[3, 11], stamp_size=21)
    config = piff_config(inp, model, select=SELECT, output=str(folder / "ro_run.piff"),
                         nproc=2, verbose=0)
    run = PiffRun(config)
    start = run.initialize()
    assert start.scas == [3, 11] and np.all(start.sca_summary["niter"] == 0)
    res = run.run()
    config["output"]["file_name"] = str(folder / "ro_piffify.piff")
    piff.piffify(config, logger=piff.setup_logger(verbose=0))
    a, b = piff.read(str(folder / "ro_run.piff")), piff.read(str(folder / "ro_piffify.piff"))
    assert_same_psf(a, b)
    assert res.scas == [3, 11]
