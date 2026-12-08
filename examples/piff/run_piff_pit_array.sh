#!/bin/bash
# Run piffify on many HLIS PIT ffov files as a SLURM job array: one array task per
# exposure, all SCAs of the exposure in one task.
#
# Submit from this folder (the log folder must exist first):
#     mkdir -p logs
#     sbatch run_piff_pit_array.sh
# Set --array to 0-(number of ffov files - 1); %10 = at most 10 tasks at once.

#SBATCH --job-name=piff_pit
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=32gb
#SBATCH --time=72:00:00
#SBATCH --output=logs/piff_%A_%a.log
#SBATCH --error=logs/piff_%A_%a.err
#SBATCH --array=0-59%10

set -euo pipefail

CONFIG=pit_l2.yaml
IMAGE_DIR=ffov_files      # ffov_<ID>.fits
CAT_DIR=star_cats         # stars_<ID>.fits
OUT_DIR=output
FILTER=H158
SKIP_IDS=""               # exposures to leave out, e.g. "664 667"

# Load conda and the environment with Piff (on some clusters: module load miniconda3).
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate psf_fomo

mapfile -t FILES < <(ls "${IMAGE_DIR}"/ffov_*.fits | sort)
if (( SLURM_ARRAY_TASK_ID >= ${#FILES[@]} )); then
    echo "Task ${SLURM_ARRAY_TASK_ID}: only ${#FILES[@]} files, nothing to do"
    exit 0
fi
FILE=${FILES[$SLURM_ARRAY_TASK_ID]}
ID=$(basename "${FILE}" .fits)
ID=${ID#ffov_}

for skip in ${SKIP_IDS}; do
    if [[ "${ID}" == "${skip}" ]]; then
        echo "Skipping exposure ${ID}"
        exit 0
    fi
done

if [[ -e "${OUT_DIR}/ffov_${ID}.piff" ]]; then
    echo "${OUT_DIR}/ffov_${ID}.piff exists, skipping"
    exit 0
fi

echo "Exposure ${ID}: ${FILE}"
piffify "${CONFIG}" \
    input.image_file_name="${FILE}" \
    input.cat_file_name="${CAT_DIR}/stars_${ID}.fits" \
    input.bandpass.name="${FILTER}" \
    psf.components.0.components.0.nproc="${SLURM_CPUS_PER_TASK}" \
    output.dir="${OUT_DIR}" \
    output.file_name="ffov_${ID}.piff" \
    output.stats.0.file_name="shapes_${ID}.fits"
