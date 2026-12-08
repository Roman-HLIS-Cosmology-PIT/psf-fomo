"""Star catalogs of a whole exposure for Piff: detection on every SCA, one joint catalog.

The images are read with Piff's own input (`read_images`), so detection runs on exactly the
pixels Piff fits: the same sky subtraction (``sky: median`` / ``sep``), mask and
background-only weights. Detection and photometry are `psf_fomo.utils.detect.measure_sources`
(SEP). The joint catalog has one row per detection with ``sca``, ``ra``, ``dec`` (degrees,
what Piff's input reads) and a ``psf_flag`` column (`flag_psf_stars`; 0 = PSF star
candidate) that Piff uses with ``flag_col: psf_flag``.

Two ways to pick the PSF stars:

- quick: `flag_psf_stars` alone (S/N, neighbors, and a simple SEP ``r50`` locus per SCA);
- Gaia + locus: `match_gaia_stars` (only Gaia stars), `measure_stars` (moments on the
  stamps Piff cuts, e.g. wmom T), `select_psf_locus` (size–magnitude locus per SCA with
  saturation detection, `psf_fomo.piff_datafit.locus.select_locus`), then
  `flag_psf_stars` with ``size_nsigma=None`` for the remaining cuts.

Each step sets its own bits of ``psf_flag`` and keeps the others.

Example
-------
>>> inp = l2_input("PIT-L2", "ffov_664.fits", "stars_664.fits", "H158")
>>> cat = detect_stars(inp)                                   # every detection, every SCA
>>> cat = match_gaia_stars(cat, obs_time=observation_time(inp))
>>> cat = measure_stars(cat, inp)                             # T_wmom_0.4, ...
>>> cat, loci = select_psf_locus(cat, mag_max=None)
>>> cat = flag_psf_stars(cat, min_snr=20, size_nsigma=None)
>>> write_catalog(cat, "stars_664.fits")                      # the file named in the input
>>> inp["flag_col"] = "psf_flag"

Needs ``sep`` (``pip install ".[utils]"``); the Gaia query needs ``astroquery`` and network
access (or pass a Gaia table).
"""
import copy
import tempfile
import warnings
from pathlib import Path

import numpy as np
import piff
from astropy import units as u
from astropy.coordinates import CartesianRepresentation, SkyCoord
from astropy.io import fits
from astropy.table import Table, unique, vstack
from astropy.time import Time

from ..moments.measure import (ALGORITHMS, DEFAULT_WMOM_FWHM, SIZE_UNITS, algorithm_label,
                               measure_star)
from ..piff_datafit.locus import select_locus
from ..utils.detect import (DEFAULT_DETECTION_CONFIG, _gaia_cone_adql, _header_time,
                            _validate_gaia, match_gaia, measure_sources, read_gaia,
                            read_metadata)

# Bits of psf_flag (0 = PSF star candidate).
FLAG_DEBLENDED = 1       # SEP: the object was deblended from a blend
FLAG_LOW_SNR = 2         # snr_auto_bkg < min_snr
FLAG_HIGH_SNR = 4        # snr_auto_bkg > max_snr (saturation guard)
FLAG_SIZE = 8            # r50 off the simple r50 locus of its SCA (flag_psf_stars)
FLAG_NEIGHBOR = 16       # another detection closer than min_sep
FLAG_MASKED = 32         # masked fraction of the photometry aperture > max_masked
FLAG_BAD_PHOT = 64       # no valid flux or r50
FLAG_NO_GAIA = 128       # no Gaia match (match_gaia_stars)
FLAG_OFF_LOCUS = 256     # off the size–magnitude locus (select_psf_locus)
FLAG_SATURATED = 512     # brighter than the locus saturation turn (select_psf_locus)
FLAG_FAINT = 1024        # fainter than mag_max (select_psf_locus)
FLAG_BAD_SIZE = 2048     # moment measurement failed or no stamp (select_psf_locus)
PSF_FLAG_BITS = {"deblended": FLAG_DEBLENDED, "low_snr": FLAG_LOW_SNR,
                 "high_snr": FLAG_HIGH_SNR, "size": FLAG_SIZE, "neighbor": FLAG_NEIGHBOR,
                 "masked": FLAG_MASKED, "bad_phot": FLAG_BAD_PHOT, "no_gaia": FLAG_NO_GAIA,
                 "off_locus": FLAG_OFF_LOCUS, "saturated": FLAG_SATURATED,
                 "faint": FLAG_FAINT, "bad_size": FLAG_BAD_SIZE}
CUT_BITS = (FLAG_DEBLENDED | FLAG_LOW_SNR | FLAG_HIGH_SNR | FLAG_SIZE | FLAG_NEIGHBOR
            | FLAG_MASKED | FLAG_BAD_PHOT)                   # set by flag_psf_stars
LOCUS_BITS = FLAG_OFF_LOCUS | FLAG_SATURATED | FLAG_FAINT | FLAG_BAD_SIZE
LOCUS_REASON_BITS = {"off_locus": FLAG_OFF_LOCUS, "saturated": FLAG_SATURATED,
                     "faint": FLAG_FAINT, "flagged": FLAG_BAD_SIZE}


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
    8 size off the r50 locus, 16 a neighbor closer than ``min_sep``, 32 masked aperture
    fraction > ``max_masked``, 64 no valid flux or r50. These bits are recomputed; bits set
    by `match_gaia_stars` and `select_psf_locus` are kept.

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
    flag = _flags(cat) & ~CUT_BITS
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


def _flags(catalog):
    """The catalog's ``psf_flag`` as int32 (zeros when it has none)."""
    if "psf_flag" in catalog.colnames:
        return np.asarray(catalog["psf_flag"], dtype=np.int32).copy()
    return np.zeros(len(catalog), dtype=np.int32)


def observation_time(input):
    """Observation time of the exposure of a Piff ``input`` field, or None.

    SOC ASDF files: ``roman.meta.exposure.start_time`` of the first file. FITS files:
    ``DATE-OBS`` or ``MJD-OBS`` of the primary header, else of the first image HDU.

    Parameters
    ----------
    input : dict
        A Piff ``input`` field (`psf_fomo.piff_run.l2_input`).

    Returns
    -------
    astropy.time.Time or None
    """
    files = input["image_file_name"]
    first = str(files[0] if isinstance(files, (list, tuple)) else files)
    if first.endswith(".asdf"):
        return read_metadata(first)["time"]
    ext = input.get("image_ext", 0)
    ext = ext[0] if isinstance(ext, (list, tuple)) else ext
    with fits.open(first) as hdus:
        for hdu in (hdus[0], hdus[ext]):
            when = _header_time(hdu.header)
            if when is not None:
                return when
    return None


def query_gaia_catalog(catalog, margin_arcsec=10.0, table="gaiadr3.gaia_source"):
    """Gaia sources over the footprint of each SCA of a `detect_stars` catalog.

    One cone per SCA, centered on its detections, with radius = the farthest detection +
    ``margin_arcsec``; the sources of all cones, without duplicates. Needs ``astroquery``
    and network access.

    Parameters
    ----------
    catalog : astropy.table.Table
        `detect_stars` output (``sca``, ``ra``, ``dec`` in degrees).
    margin_arcsec : float
        Added to each cone radius, arcsec (room for proper motion). Default 10.
    table : str
        Gaia archive table. Default ``'gaiadr3.gaia_source'``.

    Returns
    -------
    astropy.table.Table
        Columns of `psf_fomo.utils.detect.GAIA_QUERY_COLUMNS`.
    """
    from astroquery.gaia import Gaia
    sca = np.asarray(catalog["sca"])
    ra, dec = np.asarray(catalog["ra"], dtype=float), np.asarray(catalog["dec"], dtype=float)
    tables = []
    for s in np.unique(sca):
        on = (sca == s) & np.isfinite(ra) & np.isfinite(dec)
        if not on.any():
            continue
        coords = SkyCoord(ra[on] * u.deg, dec[on] * u.deg)
        xyz = coords.cartesian.xyz.mean(axis=1)    # mean direction: safe across RA = 0
        center = SkyCoord(CartesianRepresentation(xyz))
        radius = coords.separation(center).max() + margin_arcsec * u.arcsec
        adql = _gaia_cone_adql(center, radius, table)
        tables.append(_validate_gaia(Gaia.launch_job_async(adql).get_results()))
    if not tables:
        raise ValueError("the catalog has no valid positions")
    return unique(vstack(tables, metadata_conflicts="silent"), keys="source_id")


def match_gaia_stars(catalog, gaia_catalog=None, obs_time=None, radius_arcsec=0.11,
                     margin_arcsec=10.0, verbose=True):
    """Match a `detect_stars` catalog to Gaia; detections without a match get bit 128.

    Matching is `psf_fomo.utils.detect.match_gaia` (mutual nearest neighbors within
    ``radius_arcsec``, Gaia positions moved with their proper motion to ``obs_time``).
    Unmatched detections stay in the catalog, flagged ``no_gaia``.

    Parameters
    ----------
    catalog : astropy.table.Table
        `detect_stars` output.
    gaia_catalog : str, pathlib.Path or astropy.table.Table, optional
        Gaia sources (``source_id``, ``ra``, ``dec``, optionally ``pmra``, ``pmdec``,
        ``ref_epoch``, ...). Default: queried from the Gaia archive per SCA
        (`query_gaia_catalog`).
    obs_time : astropy.time.Time or str, optional
        Observation time (UTC), e.g. `observation_time` of the input. Default None: matched
        at the Gaia epoch (a warning), which can lose fast-moving stars.
    radius_arcsec : float
        Largest detection–Gaia separation of a match, arcsec. Default 0.11.
    margin_arcsec : float
        Query cone margin, arcsec (only for the archive query). Default 10.
    verbose : bool
        Print the counts. Default True.

    Returns
    -------
    astropy.table.Table
        A copy with the `match_gaia` columns (``gaia_match``, ``gaia_sep_arcsec``,
        ``gaia_<column>``, ``clean_gaia_star``, ...) and ``psf_flag`` bit 128 set where
        ``gaia_match`` is False.
    """
    if gaia_catalog is None:
        gaia = query_gaia_catalog(catalog, margin_arcsec)
    else:
        gaia = read_gaia(gaia_catalog)
    if obs_time is None:
        warnings.warn("no observation time: Gaia positions are not moved with their proper "
                      "motion, so fast-moving stars may not match")
    elif not isinstance(obs_time, Time):
        obs_time = Time(obs_time, scale="utc")
    cat = match_gaia(catalog, gaia, obs_time, radius_arcsec)
    flag = _flags(cat)
    flag[~np.asarray(cat["gaia_match"], dtype=bool)] |= FLAG_NO_GAIA
    cat["psf_flag"] = flag
    if verbose:
        print(f"{len(cat):,} detections, {len(gaia):,} Gaia sources, "
              f"{int(np.sum(cat['gaia_match'])):,} matched")
    return cat


def measure_stars(catalog, input, algorithms=("wmom",), wmom_fwhm=(DEFAULT_WMOM_FWHM,),
                  zeropoint=0.0, verbose=0):
    """Moments of every detection on the stamp Piff cuts for it, before any fit.

    Piff's own input (same files, stamp size, sky subtraction, mask and weights) cuts a stamp
    around each catalog position; each stamp is measured with
    `psf_fomo.moments.measure.measure_star` (T = Mxx + Myy in arcsec², σ = det(M)^¼ in
    arcsec, distortion e in world axes, flux in image units).

    Parameters
    ----------
    catalog : astropy.table.Table
        `detect_stars` output (``ra``, ``dec`` in degrees, ``flux_auto``).
    input : dict
        The Piff ``input`` field of the run; its catalog and ``flag_col`` are not used.
    algorithms : sequence of str
        Any of ``'hsm'``, ``'am'``, ``'gauss'``, ``'wmom'``. Default ('wmom',).
    wmom_fwhm : float or sequence of float
        wmom weight FWHM(s), arcsec; each gives label ``wmom_<fwhm>``. Default (0.4,).
    zeropoint : float
        Magnitude zero point of ``mag_auto`` = ``zeropoint`` − 2.5 log10 ``flux_auto``.
        Default 0 (instrumental magnitudes).
    verbose : int
        Piff log level, 0 (errors only) … 3.

    Returns
    -------
    astropy.table.Table
        A copy with ``mag_auto`` and, per algorithm label ``<a>`` (e.g. ``wmom_0.4``):
        ``T_<a>`` [arcsec²], ``sigma_<a>`` [arcsec], ``e1_<a>``, ``e2_<a>``, ``flux_<a>``,
        ``flag_<a>`` (0 good; 1 failure, 2 negative flux, 4 centroid > 1″, 8 exception;
        −1 no stamp: off the image, fully masked, or on an SCA not in the input).

    Example
    -------
    >>> cat = measure_stars(cat, config["input"])
    >>> plot_size_mag(cat, size="T_wmom_0.4")
    """
    unknown = [a for a in algorithms if a not in ALGORITHMS]
    if unknown:
        raise ValueError(f"algorithms {unknown} not in {ALGORITHMS}")
    labels = [(a, f) for a in algorithms
              for f in ([float(w) for w in np.atleast_1d(wmom_fwhm)] if a == "wmom" else [None])]
    cat = catalog.copy()
    positions = Table({"ra": np.asarray(cat["ra"], dtype=float),
                       "dec": np.asarray(cat["dec"], dtype=float)})
    logger = piff.setup_logger(verbose=verbose)
    with tempfile.TemporaryDirectory(prefix="psf_fomo_measure_") as folder:
        path = Path(folder) / "positions.fits"
        positions.write(path)
        inp = copy.deepcopy(input)
        inp.pop("flag_col", None)
        inp["cat_file_name"] = str(path)
        objects, _, _, _ = piff.Input.process(inp, {"input": inp}, logger=logger)

    rows = _catalog_rows(cat, objects)
    for alg, fwhm in labels:
        label = algorithm_label(alg, fwhm)
        values = {key: np.full(len(cat), np.nan) for key in ("T", "sigma", "e1", "e2", "flux")}
        flag = np.full(len(cat), -1, dtype=int)
        for row, obj in zip(rows, objects):
            m = measure_star(obj, alg, fwhm)
            for key in values:
                values[key][row] = m[key]
            flag[row] = m["flag"]
        for key, column in values.items():
            cat[f"{key}_{label}"] = column
        cat[f"T_{label}"].unit = SIZE_UNITS["T"]
        cat[f"sigma_{label}"].unit = SIZE_UNITS["sigma"]
        cat[f"flag_{label}"] = flag
    flux = np.asarray(cat["flux_auto"], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        cat["mag_auto"] = np.where(flux > 0, zeropoint - 2.5 * np.log10(flux), np.nan)
    cat.meta.update(MAGZP=float(zeropoint), NMEASURE=len(objects))
    return cat


def _catalog_rows(catalog, objects, tolerance=0.05):
    """Catalog row of each Piff star, by SCA and image position (pixels).

    Matched by position, not through a Piff property column: with an ``ra``/``dec`` catalog,
    Piff keeps the rows on each image for the positions but reads ``property_cols`` from the
    uncut catalog, so those values do not follow the stars.
    """
    sca = np.asarray(catalog["sca"])
    x, y = np.asarray(catalog["x"], dtype=float), np.asarray(catalog["y"], dtype=float)
    rows = np.empty(len(objects), dtype=int)
    for i, obj in enumerate(objects):
        on = np.flatnonzero(sca == int(obj.data.properties["chipnum"]))
        pos = obj.data.image_pos
        dist = np.hypot(x[on] - pos.x, y[on] - pos.y)
        best = np.argmin(dist)
        if dist[best] > tolerance:
            raise RuntimeError(f"no catalog row at Piff star position ({pos.x:.2f}, "
                               f"{pos.y:.2f}) on SCA {obj.data.properties['chipnum']}")
        rows[i] = on[best]
    return rows


def select_psf_locus(catalog, size="T_wmom_0.4", mag="mag_auto", order=1, k=3.0,
                     mag_max=None, bright_limit=None, gaia_only=True, **settings):
    """Size–magnitude locus selection on each SCA; sets the locus bits of ``psf_flag``.

    Runs `psf_fomo.piff_datafit.locus.select_locus` per SCA (locus center a polynomial of
    the position, band ±``k`` robust σ, saturation turn found from the data; see its
    docstring). Each star gets the reason of that selection: ``off_locus`` (bit 256),
    ``saturated`` (512), ``faint`` (1024), ``flagged`` = size not measured (2048), or
    ``selected`` (no bit). When the locus of an SCA cannot be fitted (too few stars) a
    warning is given and all its stars get bit 256.

    Parameters
    ----------
    catalog : astropy.table.Table
        `measure_stars` output (``sca``, ``x``, ``y``, the size and magnitude columns).
    size : str
        Size column, e.g. ``'T_wmom_0.4'`` [arcsec²] (default) or ``'r50'`` [pix]; its
        ``flag_<a>`` column is used when present.
    mag : str
        Magnitude column. Default ``'mag_auto'``.
    order : {0, 1, 2}
        Polynomial order of the locus center across the SCA. Default 1.
    k : float
        Band half-width in robust σ. Default 3.
    mag_max : float, optional
        Faint limit, in the units of ``mag``. Default none.
    bright_limit : float, optional
        Saturation magnitude set by hand (the same for every SCA). Default: detected.
    gaia_only : bool
        Use only detections with a Gaia match (no bit 128) when the catalog has been
        matched. Default True.
    **settings
        Other `select_locus` settings (``mag_bin``, ``sat_sigma``, ``sat_bins``,
        ``min_bin_count``, ``min_shift``).

    Returns
    -------
    (astropy.table.Table, dict)
        A copy of the catalog with the locus bits of ``psf_flag`` recomputed and
        ``locus_reason`` (empty for detections not used), and the `LocusResult` of each SCA
        (``{sca: result}``; ``result.plot()`` shows the diagnostics).
    """
    cat = catalog.copy()
    flag = _flags(cat) & ~LOCUS_BITS
    use = np.ones(len(cat), dtype=bool)
    if gaia_only and "gaia_match" in cat.colnames:
        use = (flag & FLAG_NO_GAIA) == 0
    flag_col = next((f"flag_{size[len(p):]}" for p in ("T_", "sigma_") if size.startswith(p)),
                    None)
    reason = np.full(len(cat), "", dtype=object)
    sca = np.asarray(cat["sca"])
    loci = {}
    for s in np.unique(sca):
        rows = np.flatnonzero(use & (sca == s))
        table = Table({"id": rows, "x": np.asarray(cat["x"], dtype=float)[rows],
                       "y": np.asarray(cat["y"], dtype=float)[rows],
                       size: np.asarray(cat[size], dtype=float)[rows],
                       mag: np.asarray(cat[mag], dtype=float)[rows]})
        if flag_col in cat.colnames:
            table[flag_col] = np.asarray(cat[flag_col])[rows]
        try:
            result = select_locus(table, size=size, order=order, k=k, mag=mag,
                                  mag_max=mag_max, bright_limit=bright_limit, **settings)
        except ValueError as error:
            warnings.warn(f"SCA {s}: no locus ({error}); its {len(rows)} stars are flagged "
                          "off_locus")
            flag[rows] |= FLAG_OFF_LOCUS
            reason[rows] = "no_locus"
            continue
        why = np.asarray(result.table["reason"])
        reason[rows] = why
        for name, bit in LOCUS_REASON_BITS.items():
            flag[rows[why == name]] |= bit
        loci[int(s)] = result
    cat["psf_flag"] = flag
    cat["locus_reason"] = np.array(reason, dtype=str)
    cat.meta.update(LOCSIZE=size, LOCMAG=mag, LOCORDER=int(order), LOCK=float(k))
    return cat, loci
