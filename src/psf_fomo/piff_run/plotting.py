"""Plots of a `PiffRunResult`: model vs data, per SCA and across the focal plane.

Works for a fitted or an only initialized PSF (`PiffRun.initialize`): with the initial
model they show where the fit starts. Each function returns the matplotlib figure. Stars
flagged by Piff are left out; ``which`` selects ``'fit'``, ``'reserve'`` or ``'all'`` stars.
"""
import numpy as np
import matplotlib.pyplot as plt

from ..piff_simfit.plotting import mean_images

QUANTITIES = ("dT_T", "de1", "de2")
LABELS = {"dT_T": "dT/T", "de1": "de1", "de2": "de2"}
SET_COLORS = {"fit": "steelblue", "reserve": "darkorange"}


def _state(result):
    return "initial model" if result.initialized_only else "fitted model"


def plot_mean_stamps(result, which="fit"):
    """Mean data, model and residual (data − model) stamps of all SCAs together.

    Each stamp is divided by the star's flux before averaging; the residual panel states
    its largest |value| relative to the data peak.
    """
    stars, _ = result.stars_of(None, which)
    images = mean_images(result.psf, stars)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    peak = images["data"].max()
    for ax, key in zip(axes, ("data", "model", "resid")):
        if key == "resid":
            lim = np.abs(images[key]).max()
            im = ax.imshow(images[key], origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set_title(f"data − model (max |r| / peak = {lim / peak:.2e})")
        else:
            im = ax.imshow(images[key], origin="lower", cmap="viridis", vmax=peak)
            ax.set_title(f"mean {key}")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(f"{_state(result)}: {len(stars)} {which} stars, all SCAs")
    fig.tight_layout()
    return fig


def plot_sca_residuals(result, which="fit", ncols=6):
    """Mean residual stamp (data − model, divided by the mean data peak) for each SCA.

    One panel per SCA, all on the same color scale.
    """
    residuals = {}
    for sca in result.scas:
        stars, _ = result.stars_of(sca, which)
        if stars:
            images = mean_images(result.psf, stars)
            residuals[sca] = (images["resid"] / images["data"].max(), len(stars))
    if not residuals:
        raise ValueError(f"no {which} stars")
    lim = max(np.abs(r).max() for r, _ in residuals.values())
    ncols = min(ncols, len(residuals))
    nrows = int(np.ceil(len(residuals) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.4 * ncols, 2.5 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (sca, (resid, n)) in zip(axes.ravel(), residuals.items()):
        im = ax.imshow(resid, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_title(f"SCA {sca} ({n} stars)", fontsize=9)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="(data − model) / peak")
    fig.suptitle(f"{_state(result)}: mean residual per SCA ({which} stars)")
    return fig


def _moments(result, algorithm):
    if result.moments is None:
        raise ValueError("no moments: call compute_moments() first")
    m = result.moments
    algorithm = algorithm or m["algorithm"][0]
    return m[(m["algorithm"] == algorithm) & (m["flag"] == 0)], algorithm


def plot_moment_residuals(result, algorithm=None, bins=20):
    """Histograms of the model − data moment residuals dT/T, de1, de2 (fit and reserve).

    Parameters
    ----------
    algorithm : str, optional
        Algorithm label of ``result.moments`` (e.g. ``'wmom_0.4'``). Default the first.
    """
    m, algorithm = _moments(result, algorithm)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, q in zip(axes, QUANTITIES):
        values = np.asarray(m[q], dtype=float)
        finite = values[np.isfinite(values)]
        if not len(finite):
            continue
        edges = np.histogram_bin_edges(finite, bins=bins)
        for label, sel in (("fit", ~m["reserve"]), ("reserve", m["reserve"])):
            v = values[np.asarray(sel, dtype=bool)]
            if len(v):
                ax.hist(v, bins=edges, histtype="step", color=SET_COLORS[label], lw=1.5,
                        label=f"{label}: {np.nanmean(v):+.2e} ± {np.nanstd(v):.1e}")
        ax.axvline(0, color="gray", lw=0.8)
        ax.set_xlabel(f"{LABELS[q]} (model − data)")
        ax.legend(fontsize=8)
    fig.suptitle(f"{_state(result)}: moment residuals, {algorithm}")
    fig.tight_layout()
    return fig


def plot_moment_field(result, algorithm=None, which="all", quantities=QUANTITIES):
    """Model − data moment residuals at the star positions across the focal plane.

    Field coordinates (u, v) in degrees; one panel per quantity, symmetric color scale
    (98th percentile of |value|).
    """
    m, algorithm = _moments(result, algorithm)
    if which != "all":
        m = m[np.asarray(m["reserve"], dtype=bool) == (which == "reserve")]
    fig, axes = plt.subplots(1, len(quantities), figsize=(5.2 * len(quantities), 4.6),
                             squeeze=False)
    for ax, q in zip(axes[0], quantities):
        values = np.asarray(m[q], dtype=float)
        lim = np.nanpercentile(np.abs(values), 98) if np.any(np.isfinite(values)) else 1.0
        sc = ax.scatter(np.asarray(m["u"]) / 3600, np.asarray(m["v"]) / 3600, c=values,
                        s=8, cmap="RdBu_r", vmin=-lim, vmax=lim)
        fig.colorbar(sc, ax=ax, shrink=0.85, label=f"{LABELS[q]} (model − data)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("u [deg]")
        ax.set_ylabel("v [deg]")
        ax.set_title(LABELS[q])
    fig.suptitle(f"{_state(result)}: {algorithm}, {which} stars")
    fig.tight_layout()
    return fig


def compare_runs(results, labels=None, algorithm=None):
    """Per-SCA table comparing runs of the same stars (e.g. initial and fitted model).

    For each SCA and run: Piff's χ²/dof and the mean model − data moment residuals of the
    unflagged fit stars (``compute_moments`` is called if needed).

    Parameters
    ----------
    results : sequence of PiffRunResult
    labels : sequence of str, optional
        Default ``'initial'`` / ``'fitted'`` from each result's state.
    algorithm : str, optional
        Moment algorithm label (default the first of each result).

    Returns
    -------
    astropy.table.Table
        ``sca`` and, per label, ``chisq_dof_<label>``, ``dT_T_<label>``, ``de1_<label>``,
        ``de2_<label>``.
    """
    from astropy.table import Table
    labels = labels or [("initial" if r.initialized_only else "fitted") for r in results]
    columns = {"sca": sorted(set().union(*(r.scas for r in results)))}
    for result, label in zip(results, labels):
        if result.moments is None:
            result.compute_moments()
        m, _ = _moments(result, algorithm)
        m = m[~np.asarray(m["reserve"], dtype=bool)]
        summary = {int(r["sca"]): r["chisq_dof"] for r in result.sca_summary}
        columns[f"chisq_dof_{label}"] = [summary.get(s, np.nan) for s in columns["sca"]]
        for q in QUANTITIES:
            columns[f"{q}_{label}"] = [np.nanmean(np.asarray(m[q][m["sca"] == s], dtype=float))
                                       if np.any(m["sca"] == s) else np.nan
                                       for s in columns["sca"]]
    return Table(columns)


def plot_compare(results, labels=None, algorithm=None, which="fit", bins=20):
    """Histograms of model − data dT/T, de1, de2 of several runs on one figure."""
    labels = labels or [("initial" if r.initialized_only else "fitted") for r in results]
    colors = ["gray", "steelblue", "darkorange", "seagreen", "crimson"]
    data = []
    for result in results:
        if result.moments is None:
            result.compute_moments()
        m, alg = _moments(result, algorithm)
        if which != "all":
            m = m[np.asarray(m["reserve"], dtype=bool) == (which == "reserve")]
        data.append(m)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, q in zip(axes, QUANTITIES):
        values = [np.asarray(m[q], dtype=float) for m in data]
        finite = np.concatenate([v[np.isfinite(v)] for v in values])
        if not len(finite):
            continue
        edges = np.histogram_bin_edges(finite, bins=bins)
        for v, label, color in zip(values, labels, colors):
            ax.hist(v, bins=edges, histtype="step", lw=1.5, color=color,
                    label=f"{label}: {np.nanmean(v):+.2e} ± {np.nanstd(v):.1e}")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel(f"{LABELS[q]} (model − data)")
        ax.legend(fontsize=8)
    fig.suptitle(f"moment residuals, {alg}, {which} stars")
    fig.tight_layout()
    return fig


def plot_size_mag(catalog, size="r50", mag=None, sca=None, ax=None):
    """Size vs magnitude of a `detect_stars` catalog: all detections, the Gaia matches
    (when matched) and the PSF star candidates (``psf_flag == 0``, when flagged).

    Parameters
    ----------
    catalog : astropy.table.Table
        `detect_stars` output, possibly with `match_gaia_stars`, `measure_stars`,
        `select_psf_locus` and `flag_psf_stars` columns.
    size : str
        Size column: ``'r50'`` [pix] (default) or a `measure_stars` column such as
        ``'T_wmom_0.4'`` [arcsec²]; measurements with ``flag_<a>`` ≠ 0 are left out.
    mag : str, optional
        Magnitude column. Default ``'mag_auto'`` when present, else −2.5 log10 ``flux_auto``.
    sca : int, optional
        Plot only this SCA. Default all.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    if sca is not None:
        catalog = catalog[np.asarray(catalog["sca"]) == sca]
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4.5))
    if mag is None and "mag_auto" not in catalog.colnames:
        flux = np.asarray(catalog["flux_auto"], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            m = np.where(flux > 0, -2.5 * np.log10(flux), np.nan)
        xlabel = "−2.5 log10(flux_auto)"
    else:
        xlabel = mag or "mag_auto"
        m = np.asarray(catalog[xlabel], dtype=float)
    s = np.asarray(catalog[size], dtype=float)
    good = np.isfinite(m) & np.isfinite(s) & (s > 0)
    for prefix in ("T_", "sigma_"):
        if size.startswith(prefix) and f"flag_{size[len(prefix):]}" in catalog.colnames:
            good &= np.asarray(catalog[f"flag_{size[len(prefix):]}"]) == 0
    ax.scatter(m[good], s[good], s=3, color="gray", alpha=0.5,
               label=f"detections ({int(good.sum())})")
    if "gaia_match" in catalog.colnames:
        sel = good & np.asarray(catalog["gaia_match"], dtype=bool)
        ax.scatter(m[sel], s[sel], s=5, color="steelblue",
                   label=f"Gaia matches ({int(sel.sum())})")
    if "psf_flag" in catalog.colnames:
        sel = good & (np.asarray(catalog["psf_flag"]) == 0)
        ax.scatter(m[sel], s[sel], s=6, color="crimson",
                   label=f"PSF star candidates ({int(sel.sum())})")
    unit = getattr(catalog[size], "unit", None)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"{size} [{unit or 'pix'}]" if size == "r50" or unit else size)
    if np.any(good):
        ax.set_ylim(0, 1.2 * np.nanpercentile(s[good], 99))
    ax.set_title("all SCAs" if sca is None else f"SCA {sca}")
    ax.legend(fontsize=8)
    return ax.figure
