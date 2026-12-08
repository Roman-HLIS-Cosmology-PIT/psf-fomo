# Running Piff on Roman L2 images

Plain Piff runs, without psf-fomo: a Piff configuration file and `piffify`. Two kinds of
input are covered.

| Input | Files | Config | Batch script |
|---|---|---|---|
| HLIS PIT L2 | one FITS "ffov" file per exposure, one image HDU per SCA (HDU = SCA) | `pit_l2.yaml` | `run_piff_pit_array.sh` |
| SOC L2 | one ASDF file per SCA | `soc_l2.yaml` | `run_piff_soc.sh` |

Both fit all SCAs of an exposure together with the same model: the Roman optics
(RomanOptics, aberrations fitted per SCA) convolved with the detector's charge diffusion (a
fixed sum of three Gaussians), plus a small PixelGrid. The chip number of each image is its
SCA. The file names in the configs are examples: edit them, or
override them on the command line.

## Requirements

- Piff and GalSim versions with Roman Cycle 10 support (`RomanFiles`, `ImageHeaderValue`,
  `ASDFValue`, `*_ext` keys), and GalSim's Roman data (`galsim_download_roman`).
- For SOC L2: the `asdf`, `gwcs` and `sep` packages (`sky: sep`).
- `shape_method: wmom` needs `ngmix`.

## Star catalogs

One FITS catalog per exposure with `ra` and `dec` columns in degrees, covering all SCAs.
For each SCA, Piff keeps the catalog stars that fall on that SCA. Other columns are
ignored unless named in the config. To fit only stars chosen in advance, add an integer
column (e.g. `psf_flag`, 0 = use) and set `flag_col: psf_flag` in the input section.

## One exposure

```bash
piffify pit_l2.yaml
piffify pit_l2.yaml input.image_file_name=ffov_files/ffov_664.fits \
    input.cat_file_name=star_cats/stars_664.fits output.file_name=ffov_664.piff
```

Any config value can be overridden as `key.subkey=value`, e.g. `input.bandpass.name=F184`,
`"input.image_ext=[3, 11]"` (a subset of SCAs), or
`psf.components.0.components.0.nproc=4` (processes for RomanOptics).

For SOC files, `image_file_name` must be an explicit list, not a glob pattern, because the
SCA of each image is read from its file (`meta.instrument.detector`):

```bash
piffify soc_l2.yaml \
    "input.image_file_name=[soc_l2/exp_wfi01_f158_cal.asdf, soc_l2/exp_wfi02_f158_cal.asdf]" \
    input.cat_file_name=star_cats/stars_exp.fits output.file_name=exp.piff
```

## Many exposures (SLURM)

```bash
mkdir -p logs
sbatch run_piff_pit_array.sh    # one array task per ffov file
sbatch run_piff_soc.sh          # one array task per SOC exposure
```

Edit the variables at the top of each script (folders, filter, `--account`, `--array`
range). A task whose `.piff` output already exists is skipped, so a script can be
resubmitted after failures.

## Joint and per-SCA fits

In the configs, `psf: type: Sum` is one fit of all SCAs: RomanOptics has one set of
aberrations per SCA, and the PixelGrid is one model across the focal plane (a polynomial in
field coordinates). The charge diffusion is fixed.

For one independent PSF per SCA, replace `type: Sum` by

```yaml
psf:
    type: SingleChip
    single_type: Sum
    nproc: 18
```

and remove `nproc` from the RomanOptics component (in the batch scripts, override
`psf.nproc` instead of `psf.components.0.components.0.nproc`).

## Reading the output

```python
import piff

psf = piff.read("output/ffov_664.piff")
image = psf.draw(x=2044.5, y=2044.5, chipnum=11, stamp_size=25)
```

`chipnum` is the SCA. The shape catalog (`output.stats`) holds the measured sizes and shapes
of the data and the model for every fitted star.
