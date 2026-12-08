"""psf-fomo: Roman WFI PSF modeling test bench.

- ``psf_fomo.sim``: simulated Roman star images with known truth and controlled PSF errors.
- ``psf_fomo.moments``: PSF size/shape measurements on native and oversampled images.
- ``psf_fomo.piff_simfit``: Piff fits of the simulations and their diagnostics.
- ``psf_fomo.reference``: the joint χ² optimum of the model Piff fits.
- ``psf_fomo.piff_datafit``: Piff fits of real Roman L2 images (one SCA, converted FITS).
- ``psf_fomo.piff_run``: Piff runs on Roman L2 exposures (HLIS PIT ffov files, SOC L2 ASDF
  files), equivalent to ``piffify``.
- ``psf_fomo.models``: extra Piff models (``GaussianMoments``), registered on import.

Units and definitions: ``docs/conventions.md``.
"""
from importlib.metadata import version as _version

__version__ = _version("psf-fomo")
