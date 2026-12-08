"""Small synthetic Roman L2 exposures for the `psf_fomo.piff_run` tests.

- `write_ffov`: an HLIS PIT-style ffov FITS file (one image HDU per SCA, HDU = SCA) with
  ``BKGNDVAR`` and ``EQVGAIN`` headers, and a joint ra/dec star catalog.
- `write_soc_files`: SOC-style L2 ASDF files (one per SCA: data, dumo, err, var_poisson, dq,
  a gwcs TAN WCS, detector name, read pattern) and a joint catalog. Needs ``gwcs``.

Images cover only the lower-left ``size`` × ``size`` pixels of each SCA (positions and WCS
as on the full SCA) to keep the tests fast. Stars are Gaussians (``fwhm`` arcsec, a little
different per SCA) on a grid.
"""
import numpy as np
import galsim
import galsim.roman
from astropy.io import fits
from astropy.table import Table

POINTING = galsim.CelestialCoord(90 * galsim.degrees, -66 * galsim.degrees)


def roman_wcs(scas):
    """GalSim Roman WCS of each SCA at a fixed, observable pointing."""
    return galsim.roman.getWCS(POINTING, telescope_PA=0 * galsim.degrees, SCAs=list(scas))


def star_image(wcs, sca, size, n_side, flux, fwhm, sky, noise_sigma, rng):
    """A ``size`` × ``size`` image with an ``n_side`` × ``n_side`` grid of stars, and their
    (ra, dec) in degrees."""
    image = galsim.ImageF(size, size, wcs=wcs)
    margin = 20
    coords = []
    for x in np.linspace(margin, size - margin, n_side):
        for y in np.linspace(margin, size - margin, n_side):
            pos = galsim.PositionD(x + rng.uniform(-0.5, 0.5), y + rng.uniform(-0.5, 0.5))
            psf = galsim.Gaussian(fwhm=fwhm * (1 + 0.01 * sca), flux=flux)
            psf.drawImage(image, center=pos, add_to_image=True)
            c = wcs.toWorld(pos)
            coords.append((c.ra.deg, c.dec.deg))
    image.array[:] += sky + rng.normal(0.0, noise_sigma, image.array.shape)
    return image, coords


def write_catalog(path, coords):
    Table({"ra": [c[0] for c in coords], "dec": [c[1] for c in coords]}).write(
        path, overwrite=True)
    return path


def write_ffov(folder, scas=(3, 11, 16), size=160, n_side=4, flux=2e4, fwhm=0.25, sky=10.0,
               noise_sigma=1.0, seed=1):
    """An ffov file with all 18 image HDUs (stars on ``scas``, noise only elsewhere) and the
    joint catalog. Returns (ffov path, catalog path)."""
    rng = np.random.default_rng(seed)
    wcs = roman_wcs(range(1, 19))
    hdus = [fits.PrimaryHDU()]
    coords = []
    for sca in range(1, 19):
        n = n_side if sca in scas else 0
        image, c = star_image(wcs[sca], sca, size, n, flux, fwhm, sky, noise_sigma, rng)
        coords += c
        header = fits.Header()
        image.wcs.writeToFitsHeader(header, image.bounds)
        header["BKGNDVAR"] = noise_sigma**2
        header["EQVGAIN"] = 1.0
        hdus.append(fits.ImageHDU(image.array, header=header, name=f"SCA{sca:02d}"))
    ffov = folder / "ffov_1.fits"
    fits.HDUList(hdus).writeto(ffov, overwrite=True)
    return ffov, write_catalog(folder / "stars_1.fits", coords)


def tan_gwcs(wcs, size):
    """A gwcs TAN approximation of a GalSim WCS around the image center."""
    from astropy import units
    from astropy.coordinates import ICRS
    from astropy.modeling import models
    import gwcs
    from gwcs.coordinate_frames import CelestialFrame, Frame2D

    center = galsim.PositionD((size - 1) / 2, (size - 1) / 2)   # 0-based gwcs pixels
    world = wcs.toWorld(center + galsim.PositionD(1, 1))
    jac = wcs.jacobian(center + galsim.PositionD(1, 1))
    # GalSim's Jacobian maps pixels to (u, v) with u = −ΔRA cos(dec) (east to the left).
    matrix = np.array([[-jac.dudx, -jac.dudy], [jac.dvdx, jac.dvdy]]) / 3600.0
    transform = ((models.Shift(-center.x) & models.Shift(-center.y))
                 | models.AffineTransformation2D(matrix=matrix)
                 | models.Pix2Sky_TAN()
                 | models.RotateNative2Celestial(world.ra.deg, world.dec.deg, 180))
    return gwcs.WCS(transform,
                    input_frame=Frame2D(name="detector", unit=(units.pix, units.pix)),
                    output_frame=CelestialFrame(reference_frame=ICRS(), name="world",
                                                unit=(units.deg, units.deg)))


def write_soc_files(folder, scas=(3, 11), size=160, n_side=4, flux=2e4, fwhm=0.25, sky=20.0,
                    gain=2.0, read_sigma=1.0, seed=2):
    """SOC-style ASDF files (one per SCA) and the joint catalog.

    Returns (list of ASDF paths, catalog path)."""
    import asdf
    rng = np.random.default_rng(seed)
    wcs = roman_wcs(scas)
    files, coords = [], []
    for sca in scas:
        image, c = star_image(wcs[sca], sca, size, n_side, flux, fwhm, sky, read_sigma, rng)
        coords += c
        data = np.maximum(image.array, 1.0).astype(np.float32)
        var_poisson = (data / gain).astype(np.float32)
        tree = {"roman": {
            "data": data,
            "dumo": np.zeros_like(data),
            "var_poisson": var_poisson,
            "err": np.sqrt(var_poisson + read_sigma**2).astype(np.float32),
            "dq": np.zeros(data.shape, dtype=np.uint32),
            "meta": {"wcs": tan_gwcs(wcs[sca], size),
                     "instrument": {"detector": f"WFI{sca:02d}"},
                     "exposure": {"frame_time": 3.0,
                                  "read_pattern": [[1], [2, 3], [4, 5, 6], [7, 8], [9, 10]]}},
        }}
        path = folder / f"exp1_wfi{sca:02d}_f158_cal.asdf"
        asdf.AsdfFile(tree).write_to(path)
        files.append(path)
    return files, write_catalog(folder / "stars_exp1.fits", coords)
