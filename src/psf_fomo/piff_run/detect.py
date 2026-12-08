"""Star catalogs of a whole exposure for Piff: detection on every SCA, one joint catalog.

The images are read with Piff's own input (`read_images`), so detection runs on exactly the
pixels Piff fits: the same sky subtraction (``sky: median`` / ``sep``), mask and
background-only weights. Detection and photometry are `psf_fomo.utils.detect.measure_sources`
(SEP). The joint catalog has one row per detection with ``sca``, ``ra``, ``dec`` (degrees,
what Piff's input reads) and a ``psf_flag`` column (`flag_psf_stars`; 0 = PSF star
candidate) that Piff uses with ``flag_col: psf_flag``.

Example
-------
>>> inp = l2_input("PIT-L2", "ffov_664.fits", "stars_664.fits", "H158")
>>> cat = detect_stars(inp)                 # every detection on every SCA
>>> cat = flag_psf_stars(cat, min_snr=50)   # adds psf_flag
>>> write_catalog(cat, "stars_664.fits")    # the file named in the input
>>> inp["flag_col"] = "psf_flag"

Needs ``sep`` (``pip install ".[utils]"``).
"""
import copy
import tempfile
from pathlib import Path

import numpy as np
import piff
from astropy.io import fits
from astropy.table import Table, vstack

from ..utils.detect import DEFAULT_DETECTION_CONFIG, measure_sources

# Bits of psf_flag (0 = PSF star candidate).
FLAG_DEBLENDED = 1       # SEP: the object was deblended from a blend
FLAG_LOW_SNR = 2         # snr_auto_bkg < min_snr
FLAG_HIGH_SNR = 4        # snr_auto_bkg > max_snr (saturation guard)
FLAG_SIZE = 8            # r50 off the stellar locus of its SCA
FLAG_NEIGHBOR = 16       # another detection closer than min_sep
FLAG_MASKED = 32         # masked fraction of the photometry aperture > max_masked
FLAG_BAD_PHOT = 64       # no valid flux or r50
PSF_FLAG_BITS = {"deblended": FLAG_DEBLENDED, "low_snr": FLAG_LOW_SNR,
                 "high_snr": FLAG_HIGH_SNR, "size": FLAG_SIZE, "neighbor": FLAG_NEIGHBOR,
                 "masked": FLAG_MASKED, "bad_phot": FLAG_BAD_PHOT}


def read_images(input, logger=None):
    """Each image of a Piff ``input`` field as Piff reads it, before any catalog.

    Runs Piff's image steps of ``getRawImageData`` (image, weight, gain, mask, sky
    subtraction, WCS, final weight) without the catalog step, so no catalog is needed (a
    placeholder is given to Piff's input, which requires one).

    Parameters
    ----------
    input : dict
        A Piff ``input`` field (e.g. from `psf_fomo.piff_run.l2_input`).
    logger : logging.Logger, optional

    Yields
    ------
    (chipnum, piff.RawImageData)
        ``data.image`` (sky-subtracted, with its WCS), ``data.weight`` (inverse variance,
        0 = masked), ``data.mask``, ``data.sky``.
    """
    inp = copy.deepcopy(input)
    logger = logger or piff.setup_logger(verbose=0)
    with tempfile.TemporaryDirectory(prefix="psf_fomo_detect_") as folder:
        placeholder = Path(folder) / "placeholder.fits"
        Table({"ra": [0.0], "dec": [0.0], "x": [0.0], "y": [0.0]}).write(placeholder)
        inp["cat_file_name"] = str(placeholder)
        handler = piff.Input.valid_input_types[inp.get("type", "Files")](
            inp, {"input": inp}, logger)
        handler.readMetadata(logger)
        for image_num in range(handler.nimages):
            data = piff.RawImageData(image_num=image_num, config=handler.config,
                                     base=handler.base)
            for step in (handler.load_image, handler.load_weight, handler.load_gain,
                         handler.build_mask, handler.subtract_sky, handler.update_wcs,
                         handler.finalize_weight):
                step(data, logger)
            yield handler.chipnums[image_num], data


def detect_stars(input, detection_config=None, kron_factor=2.5, min_radius=1.75,
                 verbose=True):
    """SEP detection on every image of a Piff ``input`` field, as one joint catalog.

    Parameters
    ----------
    input : dict
        A Piff ``input`` field (`psf_fomo.piff_run.l2_input`); its catalog is not read.
    detection_config : dict, optional
        Overrides of `psf_fomo.utils.detect.DEFAULT_DETECTION_CONFIG` (``sep.extract``;
        ``thresh`` in units of the background σ). Default threshold 3σ, minimum area 3 pix.
    kron_factor, min_radius : float
        AUTO aperture: Kron-radius multiplier (default 2.5) and circular fallback radius
        in pixels (default 1.75).
    verbose : bool
        Print one line per SCA. Default True.

    Returns
    -------
    astropy.table.Table
        One row per detection: ``sca``, ``ra``, ``dec`` [deg], ``x``, ``y`` (image
        position, 1-based native pixels as in GalSim and Piff), ``flux_auto`` (image units),
        ``snr_auto_bkg`` (background and read noise only), ``r50`` [pix], ``clean`` and the
        other columns of `psf_fomo.utils.detect.measure_sources`.
    """
    detection_config = dict(DEFAULT_DETECTION_CONFIG, **(detection_config or {}))
    tables = []
    for chipnum, data in read_images(input):
        table = detect_image(data, detection_config, kron_factor, min_radius)
        table.add_column(np.full(len(table), int(chipnum)), name="sca", index=0)
        if verbose:
            print(f"SCA {chipnum}: {len(table):,} detections "
                  f"({int(np.sum(table['clean'])):,} clean)")
        tables.append(table)
    catalog = vstack(tables, metadata_conflicts="silent")
    catalog.meta = {"DETCFG": str(detection_config), "KRONFACT": kron_factor,
                    "MINRAD": min_radius,
                    "XYCONV": "x, y: 1-based image pixels (GalSim/Piff)",
                    "ERRTYPE": "background/read noise only"}
    return catalog


def detect_image(data, detection_config=None, kron_factor=2.5, min_radius=1.75):
    """SEP detection on one image read by Piff (`read_images`); see `detect_stars`."""
    image = np.array(data.image.array, dtype=np.float32, order="C", copy=True)
    weight = np.asarray(data.weight.array, dtype=float)
    mask = np.asarray(data.mask, dtype=bool) | ~np.isfinite(image) | ~(weight > 0)
    variance = np.ones_like(image)
    np.divide(1.0, weight, out=variance, where=~mask)
    image[mask] = 0.0
    sky = data.sky.array.mean() if hasattr(data.sky, "array") else data.sky
    exposure = dict(image=image, variance=variance, mask=np.ascontiguousarray(mask),
                    header=fits.Header(), name="", sky=float(sky or 0.0),
                    sky_recomputed=np.nan, background_config={})
    bounds, wcs = data.image.bounds, data.image.wcs

    def to_world(x, y):   # SEP's zero-based array indices → GalSim image positions
        return wcs.toWorld(np.asarray(x) + bounds.xmin, np.asarray(y) + bounds.ymin,
                           units="deg")

    table, _ = measure_sources(exposure, detection_config, kron_factor, min_radius,
                               to_world=to_world)
    table["x"] = np.asarray(table["x"], dtype=float) + bounds.xmin
    table["y"] = np.asarray(table["y"], dtype=float) + bounds.ymin
    table["ra"] = np.asarray(table["ra_deg"], dtype=float)
    table["dec"] = np.asarray(table["dec_deg"], dtype=float)
    table.meta = {}
    return table


def flag_psf_stars(catalog, min_snr=20.0, max_snr=None, min_sep=1.0, size_nsigma=3.0,
                   max_masked=None, reject_deblended=True):
    """Add ``psf_flag`` (0 = PSF star candidate) to a `detect_stars` catalog.

    Bits (`PSF_FLAG_BITS`): 1 deblended, 2 ``snr_auto_bkg`` < ``min_snr``, 4 > ``max_snr``,
    8 size off the stellar locus, 16 a neighbor closer than ``min_sep``, 32 masked aperture
    fraction > ``max_masked``, 64 no valid flux or r50.

    The stellar locus of each SCA is the most common ``r50`` among the detections that pass
    the other cuts (peak of a 0.05-pixel histogram); its width is the scaled MAD of the
    detections within 0.3 pixels of the peak. Detections more than ``size_nsigma`` widths
    from the peak get bit 8. This keeps compact objects of the typical star size; it is a
    first, simple selection, to be checked (e.g. with a size–magnitude plot).

    Parameters
    ----------
    catalog : astropy.table.Table
        `detect_stars` output.
    min_snr : float
        Lowest ``snr_auto_bkg``. Default 20.
    max_snr : float, optional
        Highest ``snr_auto_bkg`` (guard against saturated stars). Default none.
    min_sep : float or None
        Nearest-neighbor limit in arcsec (any detection counts). Default 1.0.
    size_nsigma : float or None
        Locus half-width in units of its scaled MAD. Default 3. None: no size cut.
    max_masked : float, optional
        Largest masked fraction of the photometry aperture. Default none (no cut).
    reject_deblended : bool
        Flag objects SEP deblended. Default True.

    Returns
    -------
    astropy.table.Table
        A copy with ``psf_flag`` (int) and ``r50_locus`` (the SCA's locus center, pix).
    """
    cat = catalog.copy()
    flag = np.zeros(len(cat), dtype=np.int32)
    snr = np.asarray(cat["snr_auto_bkg"], dtype=float)
    r50 = np.asarray(cat["r50"], dtype=float)
    flux = np.asarray(cat["flux_auto"], dtype=float)
    flag[~(np.isfinite(flux) & (flux > 0) & np.isfinite(r50) & (r50 > 0))] |= FLAG_BAD_PHOT
    if reject_deblended:
        flag[(np.asarray(cat["extract_flag"]) & 1) != 0] |= FLAG_DEBLENDED
    flag[~(snr >= min_snr)] |= FLAG_LOW_SNR
    if max_snr is not None:
        flag[snr > max_snr] |= FLAG_HIGH_SNR
    if max_masked is not None:
        flag[~(np.asarray(cat["auto_masked_fraction"], dtype=float) <= max_masked)] |= FLAG_MASKED
    if min_sep is not None:
        flag[nearest_separation(cat) < min_sep] |= FLAG_NEIGHBOR

    locus = np.full(len(cat), np.nan)
    sca = np.asarray(cat["sca"])
    for s in np.unique(sca):
        on_sca = sca == s
        center, width = stellar_locus(r50[on_sca & (flag == 0)])
        locus[on_sca] = center
        if size_nsigma is not None and np.isfinite(width):
            off = on_sca & ~(np.abs(r50 - center) <= size_nsigma * width)
            flag[off] |= FLAG_SIZE
    cat["psf_flag"] = flag
    cat["r50_locus"] = locus
    cat.meta.update(PSFFLAG=str(PSF_FLAG_BITS), MINSNR=min_snr,
                    MAXSNR=-1 if max_snr is None else max_snr,
                    MINSEP=-1 if min_sep is None else min_sep,
                    SIZENSIG=-1 if size_nsigma is None else size_nsigma)
    return cat


def stellar_locus(r50, bin_width=0.05, half_window=0.3):
    """Center (histogram peak) and width (scaled MAD near the peak) of the r50 locus, pix."""
    r50 = r50[np.isfinite(r50)]
    if len(r50) < 3:
        return np.nan, np.nan
    edges = np.arange(r50.min(), r50.max() + 2 * bin_width, bin_width)
    counts, edges = np.histogram(r50, bins=edges)
    peak = np.argmax(counts)
    center = 0.5 * (edges[peak] + edges[peak + 1])
    near = r50[np.abs(r50 - center) < half_window]
    center = float(np.median(near))
    width = float(1.4826 * np.median(np.abs(near - center)))
    return center, max(width, bin_width / 2)


def nearest_separation(catalog):
    """Distance to the nearest other detection, arcsec (inf when alone)."""
    from astropy.coordinates import SkyCoord
    if len(catalog) < 2:
        return np.full(len(catalog), np.inf)
    coords = SkyCoord(np.asarray(catalog["ra"]), np.asarray(catalog["dec"]), unit="deg")
    _, sep, _ = coords.match_to_catalog_sky(coords, nthneighbor=2)
    return sep.arcsec


def write_catalog(catalog, path):
    """Write a catalog as FITS (overwriting) and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    catalog.write(path, overwrite=True)
    return path
