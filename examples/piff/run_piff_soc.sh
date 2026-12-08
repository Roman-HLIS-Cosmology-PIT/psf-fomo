#!/bin/bash
# Run piffify on Roman SOC L2 ASDF files as a SLURM job array: one array task per
# exposure, using every SCA file of that exposure.
#
# Exposures are found from the file names <exposure>_wfiNN_<filter>_cal.asdf.
# Submit from this folder (the log folder must exist first):
#     mkdir -p logs
#     sbatch run_piff_soc.sh
# Set --array to 0-(number of exposures - 1).

#SBATCH --job-name=piff_soc
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=64gb
#SBATCH --time=24:00:00
#SBATCH --output=logs/piff_%A_%a.log
#SBATCH --error=logs/piff_%A_%a.err
#SBATCH --array=0-9%5

set -euo pipefail

CONFIG=soc_l2.yaml
L2_DIR=soc_l2
CAT_DIR=star_cats         # stars_<exposure>.fits
OUT_DIR=output
FILTER=H158

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate psf_fomo

mapfile -t EXPOSURES < <(ls "${L2_DIR}"/*_wfi[0-9][0-9]_*_cal.asdf \
                         | xargs -n 1 basename | sed 's/_wfi[0-9][0-9]_.*//' | sort -u)
if (( SLURM_ARRAY_TASK_ID >= ${#EXPOSURES[@]} )); then
    echo "Task ${SLURM_ARRAY_TASK_ID}: only ${#EXPOSURES[@]} exposures, nothing to do"
    exit 0
fi
EXP=${EXPOSURES[$SLURM_ARRAY_TASK_ID]}

if [[ -e "${OUT_DIR}/${EXP}.piff" ]]; then
    echo "${OUT_DIR}/${EXP}.piff exists, skipping"
    exit 0
fi

# Piff needs the files of one exposure as an explicit list: [file1, file2, ...]
FILE_LIST="[$(ls "${L2_DIR}/${EXP}"_wfi[0-9][0-9]_*_cal.asdf | sort | paste -sd, -)]"

echo "Exposure ${EXP}: ${FILE_LIST}"
piffify "${CONFIG}" \
    input.image_file_name="${FILE_LIST}" \
    input.cat_file_name="${CAT_DIR}/stars_${EXP}.fits" \
    input.bandpass.name="${FILTER}" \
    psf.components.0.components.0.nproc="${SLURM_CPUS_PER_TASK}" \
    output.dir="${OUT_DIR}" \
    output.file_name="${EXP}.piff" \
    output.stats.0.file_name="shapes_${EXP}.fits"
