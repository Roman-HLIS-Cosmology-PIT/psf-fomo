"""Run Piff on a config (`PiffRun`), its result (`PiffRunResult`), `load_piff_run`.

`PiffRun.run` is what Piff's ``piffify`` does: ``piff.config.process`` (Input → Select → PSF
fit) and, if the config has an ``output`` field, Piff's Output (the ``.piff`` file and any
``stats``). The same config written with `PiffRun.write_yaml` and run with ``piffify`` gives
the same PSF.

`PiffRun.initialize` stops before Piff's first iteration: the initial state of the model,
for comparison with the data before any fitting.

Example
-------
>>> run = PiffRun(config)                    # e.g. from psf_fomo.piff_run.piff_config
>>> run.write_yaml("out/piff.yaml")          # piffify out/piff.yaml gives the same fit
>>> start = run.initialize()                 # initial model, no fit
>>> res = run.run()                          # Piff's fit; writes config['output'] if set
>>> res.sca_summary
>>> res = load_piff_run("output/ffov_664.piff", "out/piff.yaml")
"""
import copy
import time
from pathlib import Path

import numpy as np
import galsim
import piff
from astropy.table import Table, vstack

from ..io import read_yaml, write_yaml
from ..moments.measure import DEFAULT_WMOM_FWHM
from ..piff_datafit.fit import initialize_stars
from ..piff_simfit.fitting import piff_shape_method
from ..piff_simfit.residuals import moment_residuals, moment_summary
from . import plotting


class PiffRun:
    """One Piff run defined by a Piff config dict.

    Parameters
    ----------
    config : dict
        A full Piff config (``input``, ``psf``, optional ``select``, ``output``,
        ``shape_method``, ...), e.g. from `psf_fomo.piff_run.piff_config` or a YAML file
        (`from_yaml`). It is copied; Piff runs on a fresh copy each time.
    """

    def __init__(self, config):
        if not isinstance(config, dict) or "input" not in config or "psf" not in config:
            raise ValueError("config must be a Piff config dict with 'input' and 'psf'")
        self.config = copy.deepcopy(config)

    @classmethod
    def from_yaml(cls, path):
        """A run from a Piff YAML config file (as given to ``piffify``)."""
        return cls(read_yaml(path))

    def write_yaml(self, path):
        """Write the config as a YAML file that ``piffify`` runs."""
        write_yaml(path, self.config)

    def run(self, write_output=True, logger=None):
        """Run Piff as ``piffify``: read, select, fit, and write the ``output`` field.

        Parameters
        ----------
        write_output : bool
            Write Piff's output (``.piff`` file and ``stats``) when the config has an
            ``output`` field. Default True.
        logger : logging.Logger, optional
            Default: Piff's logger at the config's ``verbose`` level (as ``piffify``).

        Returns
        -------
        PiffRunResult
            The fitted PSF, with the fitted stars (stamps in memory).
        """
        config = copy.deepcopy(self.config)
        logger = logger or piff.setup_logger(verbose=config.get("verbose", 1))
        t0 = time.time()
        # Piff sets its global shape method for the run; it is restored afterwards so the
        # rest of a session is not changed.
        with piff_shape_method(config.get("shape_method", "hsm"),
                               config.get("shape_weight_fwhm")):
            psf = piff.process(config, logger)
            output_file = None
            if write_output and "output" in config:
                output = piff.Output.process(config["output"], config, logger=logger)
                output.write(psf, logger=logger)
                output_file = output.file_name
        return PiffRunResult(psf, self.config, psf.stars, objects=psf.initial_objects,
                             seconds=time.time() - t0, output_file=output_file)

    def initialize(self, logger=None):
        """Piff's run up to its first fit iteration: the initial model, not fitted.

        The same Input, Select and PSF as `run`; then, for each SCA of a ``SingleChip`` PSF
        (or once for a joint PSF), what Piff's ``fit`` does before iterating
        (``initialize_flux_center``, ``initialize_params``, one reflux), followed by the
        model's Poisson update of the weights and a reflux, as at the end of an iteration
        that left the model at its initial values. Nothing is written.

        Returns
        -------
        PiffRunResult
            ``initialized_only`` True; χ² and dof are Piff's for the initial model.
        """
        config = copy.deepcopy(self.config)
        logger = logger or piff.setup_logger(verbose=config.get("verbose", 1))
        t0 = time.time()
        with piff_shape_method(config.get("shape_method", "hsm"),
                               config.get("shape_weight_fwhm")):
            if "modules" in config:
                galsim.config.ImportModules(config)
            objects, wcs, pointing, bandpass = piff.Input.process(config["input"], config,
                                                                  logger=logger)
            stars = piff.Select.process(config.get("select", {}), objects, config,
                                        logger=logger)
            psf = piff.PSF.process(config["psf"], config, logger=logger)
            psf.set_context(wcs, pointing, bandpass)
            initialize_psf(psf, stars, logger)
        return PiffRunResult(psf, self.config, psf.stars, objects=objects,
                             seconds=time.time() - t0, initialized_only=True)


def initialize_psf(psf, stars, logger):
    """Initialize ``psf`` on ``stars`` without fitting (see `PiffRun.initialize`).

    A ``SingleChip`` PSF gets one initialized copy of its PSF per chip, as its ``fit`` does
    (``nproc`` chips in parallel).
    """
    if not isinstance(psf, piff.SingleChipPSF):
        initialize_stars(psf, stars, logger)
        return psf
    chipnums = list(psf.wcs.keys())
    output = piff.util.run_multi(initialize_chip, psf.nproc, raise_except=False,
                                 args=[(c,) for c in chipnums], logger=logger,
                                 kwargs=dict(single_psf=psf.single_psf, stars=stars,
                                             wcs=psf.wcs))
    psf.psf_by_chip = {c: p for c, p in zip(chipnums, output) if p is not None}
    failed = [c for c, p in zip(chipnums, output) if p is None]
    if failed:
        logger.warning("Initialization failed for chipnums: %s", failed)
    psf.stars = [s for c in psf.psf_by_chip for s in psf.psf_by_chip[c].stars]
    return psf


def initialize_chip(chipnum, single_psf, stars, wcs, logger):
    """One chip of `initialize_psf`, mirroring Piff's ``single_chip_run``."""
    psf_chip = copy.deepcopy(single_psf)
    stars_chip = [s for s in stars if s["chipnum"] == chipnum]
    psf_chip.set_context({chipnum: wcs[chipnum]})
    logger.info("Initializing chip %s with %d stars", chipnum, len(stars_chip))
    initialize_stars(psf_chip, stars_chip, logger)
    return psf_chip


class PiffRunResult:
    """A Piff PSF of one exposure, with its stars and config.

    Attributes
    ----------
    psf : piff.PSF
        The fitted (or only initialized) PSF; a ``SingleChipPSF`` for per-SCA fits.
    config : dict
        The Piff config of the run.
    stars : list of piff.Star
        Fit and reserve stars (``psf.stars``) with their stamps.
    objects : list of piff.Star or None
        Every catalog object Piff's Input made a stamp of (before the selection); None
        after `load_piff_run`.
    table : astropy.table.Table
        One row per star (see `star_table`).
    sca_summary : astropy.table.Table
        One row per SCA (see `sca_summary`).
    seconds : float or None
        Wall time of the run.
    initialized_only : bool
        True for `PiffRun.initialize`.
    output_file : str or None
        The ``.piff`` file Piff wrote (or that was loaded).
    moments : astropy.table.Table or None
        Data vs model moments (`compute_moments`).
    """

    def __init__(self, psf, config, stars, objects=None, seconds=None, initialized_only=False,
                 output_file=None):
        self.psf = psf
        self.config = copy.deepcopy(config)
        self.stars = list(stars)
        self.objects = objects
        self.seconds = seconds
        self.initialized_only = initialized_only
        self.output_file = None if output_file is None else str(output_file)
        self.table = star_table(self.stars)
        self.sca_summary = sca_summary(psf, self.table)
        self.moments = None

    def compute_moments(self, algorithms=("wmom",), wmom_fwhm=(DEFAULT_WMOM_FWHM,)):
        """Moments of every star's data stamp and of the model drawn on the same stamp.

        Both are measured about the catalog position with the same weight (see
        `psf_fomo.piff_simfit.residuals`, comparison ``'data'``); the model is drawn at the
        star's flux and center from Piff (fitted, or initial after `PiffRun.initialize`).

        Parameters
        ----------
        algorithms : sequence of str
            Any of 'wmom', 'gauss', 'hsm', 'am'. Default ('wmom',).
        wmom_fwhm : float or sequence of float
            wmom weight FWHM(s), arcsec. Default (0.4,).

        Returns
        -------
        astropy.table.Table
            Also stored as ``self.moments``: one row per star × algorithm with ``sca``,
            ``x``, ``y``, ``u``, ``v``, ``reserve``, ``algorithm``, ``T_ref`` / ``T_model``
            (data / model, arcsec²), ``e1_*``, ``e2_*``, ``dT_T``, ``de1``, ``de2``
            (model − data), ``flag`` (0 = both measured, Piff did not flag the star).
        """
        table = self.table.copy()
        table["flag"] = table["flagged"]
        out = []
        for alg in algorithms:
            m = moment_residuals(self.psf, self.stars, table, native=(alg,),
                                 wmom_fwhm=wmom_fwhm, comparisons=("data",))
            n_labels = len(m) // max(len(self.stars), 1)
            # One row per star and label, star-major: add the field position.
            m["u"] = np.repeat(np.asarray(table["u"]), n_labels)
            m["v"] = np.repeat(np.asarray(table["v"]), n_labels)
            out.append(m)
        self.moments = vstack(out)
        return self.moments

    def moment_summary(self, columns=("dT_T", "de1", "de2")):
        """Mean, std, error on the mean, n, n_flagged of the moment residuals per
        (algorithm, fit/reserve)."""
        if self.moments is None:
            raise ValueError("no moments: call compute_moments() first")
        return moment_summary(self.moments, columns)

    def plot_mean_stamps(self, which="fit"):
        """Mean data, model and residual stamps, all SCAs (see `plotting.plot_mean_stamps`)."""
        return plotting.plot_mean_stamps(self, which)

    def plot_sca_residuals(self, which="fit"):
        """Mean residual stamp of each SCA (see `plotting.plot_sca_residuals`)."""
        return plotting.plot_sca_residuals(self, which)

    def plot_moment_residuals(self, algorithm=None):
        """Histograms of model − data dT/T, de1, de2 (see `plotting.plot_moment_residuals`)."""
        return plotting.plot_moment_residuals(self, algorithm)

    def plot_moment_field(self, algorithm=None, which="all"):
        """Moment residuals across the focal plane (see `plotting.plot_moment_field`)."""
        return plotting.plot_moment_field(self, algorithm, which)

    @property
    def scas(self):
        """SCAs (chip numbers) with stars, sorted."""
        return sorted({int(c) for c in self.table["sca"]})

    def psf_of(self, sca):
        """The PSF of one SCA: its own PSF for a ``SingleChip`` run, else the joint PSF."""
        if isinstance(self.psf, piff.SingleChipPSF):
            return self.psf.psf_by_chip[sca]
        return self.psf

    def stars_of(self, sca=None, which="fit"):
        """Stars of one SCA (or all, ``sca=None``) and their table rows.

        Parameters
        ----------
        sca : int, optional
            SCA (chip number). Default all.
        which : {'fit', 'reserve', 'all'}
            Unflagged fit stars (default), unflagged reserve stars, or every star.
        """
        if which not in ("fit", "reserve", "all"):
            raise ValueError("which must be 'fit', 'reserve' or 'all'")
        keep = np.ones(len(self.stars), dtype=bool)
        if sca is not None:
            keep &= np.asarray(self.table["sca"]) == int(sca)
        if which != "all":
            keep &= ~np.asarray(self.table["flagged"], dtype=bool)
            keep &= np.asarray(self.table["reserve"], dtype=bool) == (which == "reserve")
        return [s for s, k in zip(self.stars, keep) if k], self.table[keep]

    def save(self, path):
        """Save to a folder: ``psf.piff`` (Piff's file), ``piff.yaml`` (the config),
        ``stars.fits``, ``sca_summary.fits`` and ``run.yaml`` (run information).
        Reload with ``load_piff_run(path / 'psf.piff', path / 'piff.yaml')``."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.psf.write(str(path / "psf.piff"))
        write_yaml(path / "piff.yaml", self.config)
        self.table.write(path / "stars.fits", overwrite=True)
        self.sca_summary.write(path / "sca_summary.fits", overwrite=True)
        write_yaml(path / "run.yaml", {"seconds": self.seconds,
                                       "initialized_only": self.initialized_only,
                                       "output_file": self.output_file})


def load_piff_run(piff_file, config):
    """A `PiffRunResult` from a ``.piff`` file and the Piff config that made it.

    The stars' stamps are not stored in ``.piff`` files; they are re-read from the images
    through the config's input, as Piff's ``plotify`` does (``Input.load_images``: image,
    weight and sky as at input, without the S/N cap of ``max_snr_weight`` or the model
    Poisson term added during the fit).

    Parameters
    ----------
    piff_file : str or Path
        The PSF file written by Piff (``piffify``, `PiffRun.run` or `PiffRunResult.save`).
    config : dict, str or Path
        The Piff config dict or YAML file of the run (its input files must still exist).

    Returns
    -------
    PiffRunResult
        ``objects`` and ``seconds`` are None.
    """
    if not isinstance(config, dict):
        config = read_yaml(config)
    config = copy.deepcopy(config)
    logger = piff.setup_logger(verbose=0)
    if "modules" in config:
        galsim.config.ImportModules(config)
    psf = piff.read(str(piff_file))
    inp = config["input"]
    handler = piff.Input.valid_input_types[inp.get("type", "Files")](inp, config, logger)
    stars = handler.load_images(psf.stars, logger=logger)
    return PiffRunResult(psf, config, stars, output_file=piff_file)


def star_table(stars):
    """One row per star: ``sca`` (chip number), ``x``, ``y`` (image position, native
    pixels), ``u``, ``v`` (field position, arcsec), ``flux``, ``center_u``, ``center_v``
    (fitted offset, arcsec), ``chisq``, ``dof``, ``reserve``, ``flagged``."""
    rows = {k: [] for k in ("sca", "x", "y", "u", "v", "flux", "center_u", "center_v",
                            "chisq", "dof", "reserve", "flagged")}
    for s in stars:
        rows["sca"].append(int(s["chipnum"]))
        rows["x"].append(s.image_pos.x)
        rows["y"].append(s.image_pos.y)
        rows["u"].append(s.field_pos.x)
        rows["v"].append(s.field_pos.y)
        rows["flux"].append(s.fit.flux)
        rows["center_u"].append(s.fit.center[0])
        rows["center_v"].append(s.fit.center[1])
        rows["chisq"].append(np.nan if s.fit.chisq is None else s.fit.chisq)
        rows["dof"].append(-1 if s.fit.dof is None else s.fit.dof)
        rows["reserve"].append(bool(s.is_reserve))
        rows["flagged"].append(bool(s.is_flagged))
    return Table(rows, dtype=[int, float, float, float, float, float, float, float, float,
                              int, bool, bool])


def sca_summary(psf, table):
    """One row per SCA: star counts, Piff's χ² and dof (unflagged fit stars), and the
    iterations of that SCA's fit (``niter``, ``max_iter``; ``hit_max_iter`` True when Piff
    used every allowed iteration, i.e. it may not have converged; joint fits share one)."""
    rows = []
    for sca in sorted({int(c) for c in table["sca"]}):
        t = table[np.asarray(table["sca"]) == sca]
        fit = ~np.asarray(t["reserve"]) & ~np.asarray(t["flagged"])
        chisq, dof = float(np.sum(t["chisq"][fit])), int(np.sum(t["dof"][fit]))
        p = psf.psf_by_chip[sca] if isinstance(psf, piff.SingleChipPSF) else psf
        niter, max_iter = int(getattr(p, "niter", 0)), int(getattr(p, "max_iter", 0))
        rows.append({"sca": sca, "n_fit": int(np.sum(fit)),
                     "n_reserve": int(np.sum(np.asarray(t["reserve"]) & ~np.asarray(t["flagged"]))),
                     "n_flagged": int(np.sum(t["flagged"])),
                     "chisq": chisq, "dof": dof,
                     "chisq_dof": chisq / dof if dof > 0 else np.nan,
                     "niter": niter, "max_iter": max_iter,
                     "hit_max_iter": niter >= max_iter > 0})
    names = ["sca", "n_fit", "n_reserve", "n_flagged", "chisq", "dof", "chisq_dof", "niter",
             "max_iter", "hit_max_iter"]
    if not rows:
        return Table(names=names)
    return Table(rows=[[r[n] for n in names] for r in rows], names=names)
