"""Piff configurations for Roman L2 exposures (`l2_input`, `piff_config`).

Both return plain Piff config dicts: what they build is exactly what a hand-written YAML file
for ``piffify`` would contain (see ``examples/piff/`` in the repository).

Two kinds of input:

- ``'PIT-L2'``: an HLIS PIT "ffov" FITS file, one image HDU per SCA (HDU number = SCA).
  Piff's ``Files`` input with ``image_ext`` = the SCAs, noise and gain from each HDU header
  (``BKGNDVAR``, ``EQVGAIN``), ``sky: median``, zero pixels masked.
- ``'SOC-L2'``: SOC L2 ASDF files, one per SCA. Piff's ``RomanFiles`` input (image, noise,
  gain and DQ mask from the file), ``ramp_fit: uniform`` (data + dumo), ``sky: sep``.

In both, the chip number of each image is its SCA: Piff's RomanOptics uses it to choose the
SCA (one set of aberrations per SCA), and a ``SingleChip`` PSF (``joint=False``) uses it to
fit each SCA separately. By default all SCAs are fitted together (``joint=True``).

Example
-------
>>> from psf_fomo.piff_simfit import PiffFitConfig
>>> inp = l2_input("PIT-L2", "ffov_664.fits", "stars_664.fits", "H158", scas=[3, 11])
>>> model = PiffFitConfig(); model.set_optics("free", max_zernike=12)
>>> model.add_pixelgrid(size=5, order=2)
>>> config = piff_config(inp, model, select={"min_snr": 50}, output="ffov_664.piff")
"""
import copy
import glob
from pathlib import Path

from ..moments.measure import DEFAULT_WMOM_FWHM
from ..piff_datafit.l2 import galsim_filter_name
from ..piff_simfit.config import SHAPE_METHODS, PiffFitConfig

DATA_TYPES = ("PIT-L2", "SOC-L2")
ALL_SCAS = tuple(range(1, 19))
PIT_NOISE_KEY = "BKGNDVAR"
PIT_GAIN_KEY = "EQVGAIN"
SOC_DETECTOR_PATH = "roman.meta.instrument.detector"

# Chip number of a SOC image = its SCA, read from the file ('WFI01' ... 'WFI18'). The file
# name is typed (str), so GalSim picks this image's entry of the image_file_name list.
SOC_CHIPNUM = {"type": "Eval", "str": "int(detector[3:])",
               "sdetector": {"type": "ASDFValue", "file_name": "@input.image_file_name",
                             "path": SOC_DETECTOR_PATH}}


def l2_input(data_type, files, catalog, filter_name, scas=None, stamp_size=25, **options):
    """Piff's ``input`` field for one Roman L2 exposure.

    Parameters
    ----------
    data_type : {'PIT-L2', 'SOC-L2'}
        ``'PIT-L2'``: ``files`` is one ffov FITS file (image HDU number = SCA).
        ``'SOC-L2'``: ``files`` is a list of ASDF files (one per SCA) or a glob pattern;
        patterns are expanded here (sorted), because Piff reads the SCA of each image from
        an explicit list only.
    files : str, Path or sequence of them
        The exposure's file(s).
    catalog : str or Path
        Star catalog (FITS) of the whole exposure with ``ra`` and ``dec`` columns in degrees.
        Piff keeps, for each SCA, the rows that fall on it.
    filter_name : str
        Roman filter, F name (``'F158'``) or GalSim name (``'H158'``). Set explicitly (not
        read from the files).
    scas : sequence of int, optional
        SCAs to use. Default: all 18 for PIT-L2, every given file for SOC-L2 (a subset is
        chosen by reading each file's detector).
    stamp_size : int
        Stamp side in native pixels. Default 25.
    **options
        Any other Piff input option, added last (so it overrides the defaults above), e.g.
        ``flag_col='psf_flag'``, ``sky='median'``, ``ramp_fit='optimal'``,
        ``good_dq_bits=4``, ``noise=...``, ``nproc=4``.

    Returns
    -------
    dict
        The ``input`` field.
    """
    if data_type == "PIT-L2":
        inp = pit_input(files, scas)
    elif data_type == "SOC-L2":
        inp = soc_input(files, scas)
    else:
        raise ValueError(f"data_type must be one of {DATA_TYPES}")
    if stamp_size < 5:
        raise ValueError("stamp_size must be ≥ 5")
    inp.update(cat_file_name=str(catalog), ra_col="ra", dec_col="dec",
               bandpass={"type": "RomanBandpass", "name": galsim_filter_name(filter_name)},
               stamp_size=int(stamp_size))
    inp.update(copy.deepcopy(options))
    return inp


def pit_input(file_name, scas=None):
    """Image part of the ``input`` field for a PIT ffov file (see `l2_input`)."""
    if not isinstance(file_name, (str, Path)):
        raise TypeError("PIT-L2 takes one ffov file (all SCAs of the exposure are in it)")
    scas = check_scas(ALL_SCAS if scas is None else scas)
    return {"image_file_name": str(file_name),
            "image_ext": scas,
            "chipnum": "@input.image_ext",
            "noise": {"type": "ImageHeaderValue", "key": PIT_NOISE_KEY},
            "gain": {"type": "ImageHeaderValue", "key": PIT_GAIN_KEY},
            "sky": "median",
            "badpix_zeros": True}


def soc_input(files, scas=None):
    """Image part of the ``input`` field for SOC ASDF files (see `l2_input`)."""
    files = expand_files(files)
    if scas is not None:
        scas = check_scas(scas)
        by_sca = {asdf_sca(f): f for f in files}
        missing = sorted(set(scas) - set(by_sca))
        if missing:
            raise ValueError(f"no file for SCA(s) {missing} among the given files")
        files = [by_sca[s] for s in scas]
    return {"type": "RomanFiles",
            "image_file_name": files,
            "ramp_fit": "uniform",
            "chipnum": copy.deepcopy(SOC_CHIPNUM),
            "sky": "sep"}


def expand_files(files):
    """A sorted, explicit list of file names from names and/or glob patterns."""
    if isinstance(files, (str, Path)):
        files = [files]
    out = []
    for f in files:
        f = str(f)
        if glob.has_magic(f):
            matches = sorted(glob.glob(f))
            if not matches:
                raise ValueError(f"no files match {f!r}")
            out.extend(matches)
        else:
            out.append(f)
    if not out:
        raise ValueError("no files given")
    return out


def asdf_sca(file_name):
    """SCA number of a SOC L2 ASDF file (``meta.instrument.detector``, e.g. 'WFI05' → 5)."""
    import asdf
    with asdf.open(file_name) as af:
        return int(str(af["roman"]["meta"]["instrument"]["detector"])[3:])


def check_scas(scas):
    """SCAs as a list of distinct ints in 1..18."""
    scas = [int(s) for s in scas]
    if not scas or len(set(scas)) != len(scas) or not all(1 <= s <= 18 for s in scas):
        raise ValueError("scas must be distinct SCA numbers in 1..18")
    return scas


def piff_config(input, psf, select=None, output=None, joint=True, nproc=1,
                shape_method="wmom", shape_weight_fwhm=DEFAULT_WMOM_FWHM, verbose=1):
    """A full Piff config: ``input``, ``select``, ``psf``, ``output``, shape method.

    Parameters
    ----------
    input : dict
        The ``input`` field (`l2_input`, or any hand-written one).
    psf : PiffFitConfig or dict
        The model: a `PiffFitConfig` (built for the input's filter) or a Piff ``psf`` dict.
    select : dict, optional
        Piff's ``select`` field, e.g. ``{'min_snr': 50, 'max_snr_weight': 500,
        'size_reject': 5, 'min_sep': 1.0, 'reserve_frac': 0.2, 'seed': 1}``. Default none
        (Piff's defaults: every catalog star).
    output : str, Path or dict, optional
        Piff's ``output`` field, or just its ``file_name``. Default none (then
        ``piffify`` cannot run the config; `PiffRun.run` can).
    joint : bool
        True (default): one PSF for all SCAs. RomanOptics still has one set of aberrations
        per SCA (``nproc`` given to it); other components (PixelGrid, kernels) are one model
        across the focal plane, interpolated in field coordinates. False: one independent
        PSF per SCA (Piff's ``SingleChip``, ``nproc`` SCAs in parallel).
    nproc : int
        Processes for the fit. Default 1.
    shape_method : {'wmom', 'gauss', 'hsm', 'am'}
        Piff's global shape method (selection cuts such as ``size_reject``, model
        initialization, shape statistics). Default ``'wmom'``.
    shape_weight_fwhm : float
        wmom weight FWHM in arcsec. Default 0.4. Ignored for other methods.
    verbose : int
        Piff's log level (0–3). Default 1.

    Returns
    -------
    dict
    """
    if shape_method not in SHAPE_METHODS:
        raise ValueError(f"shape_method must be one of {SHAPE_METHODS}")
    if nproc < 1:
        raise ValueError("nproc must be ≥ 1")
    if isinstance(psf, PiffFitConfig):
        psf = psf.piff_config(input["bandpass"]["name"])
    elif isinstance(psf, dict):
        psf = copy.deepcopy(psf)
    else:
        raise TypeError("psf must be a PiffFitConfig or a Piff psf dict")
    psf = joint_psf(psf, nproc) if joint else single_chip_psf(psf, nproc)

    config = {"input": copy.deepcopy(input), "psf": psf, "shape_method": shape_method,
              "verbose": int(verbose)}
    if shape_method == "wmom":
        config["shape_weight_fwhm"] = float(shape_weight_fwhm)
    if select is not None:
        config["select"] = copy.deepcopy(select)
    if output is not None:
        config["output"] = (copy.deepcopy(output) if isinstance(output, dict)
                            else {"file_name": str(output)})
    if uses_type(psf, "GaussianMoments"):
        config["modules"] = ["psf_fomo.models"]  # our own component (experimental)
    return config


def single_chip_psf(psf, nproc=1):
    """Wrap a Piff ``psf`` dict in ``SingleChip`` (unchanged if it already is one)."""
    if psf.get("type") == "SingleChip":
        return psf
    out = {"type": "SingleChip", "single_type": psf.get("type", "Simple"), "nproc": int(nproc)}
    out.update({k: v for k, v in psf.items() if k != "type"})
    return out


def joint_psf(psf, nproc=1):
    """A Piff ``psf`` dict for one joint fit; RomanOptics blocks get ``nproc`` unless set."""
    if psf.get("type") == "SingleChip":
        raise ValueError("a SingleChip psf is a per-SCA fit: use joint=False with it, or give "
                         "the model without SingleChip")
    for block in blocks_of_type(psf, "RomanOptics"):
        block.setdefault("nproc", int(nproc))
    return psf


def blocks_of_type(config, type_name):
    """Every dict with ``type == type_name`` inside a nested config."""
    found = []
    if isinstance(config, dict):
        if config.get("type") == type_name:
            found.append(config)
        for value in config.values():
            found.extend(blocks_of_type(value, type_name))
    elif isinstance(config, list):
        for value in config:
            found.extend(blocks_of_type(value, type_name))
    return found


def uses_type(config, type_name):
    """True if a nested config contains a block of this type."""
    return bool(blocks_of_type(config, type_name))
