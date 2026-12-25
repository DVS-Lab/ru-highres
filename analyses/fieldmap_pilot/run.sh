#!/usr/bin/env bash
# Run one staged pilot, without exposing the archive or other participants.
set -euo pipefail
umask 077
cd "${1:?path to private pilot workspace}"
base=$PWD
label=${2:?participant label without sub-}
[[ "$label" =~ ^[a-zA-Z0-9]+$ ]]
image=${FMRIPREP_IMAGE:?set FMRIPREP_IMAGE}
license=${FS_LICENSE:?set FS_LICENSE}
tf=${TEMPLATEFLOW_HOME:?set TEMPLATEFLOW_HOME}
[[ -s "$image" && -s "$license" && -d "$tf" ]]
input="$base/pilot/input"
participants=("$input"/sub-*)
[[ ${#participants[@]} == 1 && "${participants[0]}" == "$input/sub-$label" ]]
mkdir -p logs tmp
# An optional third worker can finish preprocessing ahead of the QC queue.
# Lock both entry points, and only reuse a successful, explicitly marked run.
if [[ -n ${PADDED_BET:-} && -f "$base/../../logs/enable-prefetch" ]]; then
  exec 9>"logs/preprocess.lock"
  flock -x 9
  if [[ ${RU_PREFETCH:-0} == 1 ]]; then
    [[ $(jq -r .step status.json) == queued ]] || exit 0
  elif [[ -f logs/prefetched ]]; then
    [[ $(cat logs/pilot.exit) == 0 && $(cat logs/prefetched) == "$label" ]]
    sha256sum -c logs/extraction.sha256
    [[ -d derivatives/sub-$label && -d work/padding-audit ]]
    exit 0
  fi
fi
[[ ! -e logs/pilot.log && ! -e derivatives && ! -e work ]]
exec >logs/pilot.log 2>&1
trap 'echo "$?" > logs/pilot.exit' EXIT
date -u
bids-validator "$input" --format json --max-rows -1 > logs/validator.json
jq -e '[.issues.issues[] | select(.severity=="error")] | length == 0' logs/validator.json
mkdir derivatives work
export APPTAINER_TMPDIR="$base/tmp"
extra=()
reuse=()
spatial=()
if [[ -f "$base/spatial-only.json" ]]; then
  # Incomplete series: no interpolation across missing TRs. Never use the
  # compact-index confounds or outputs as a regularly sampled time series.
  jq -e '.spatial_only == true and (.indices | length == 2)' "$base/spatial-only.json"
  spatial+=(--ignore slicetiming --dummy-scans 0)
fi
if [[ -d "$base/anatomy" ]]; then
  [[ -d "$base/anatomy/sub-$label/anat" && -s "$base/anatomy/dataset_description.json" ]]
  extra+=(--bind "$base/anatomy:/anatomy:ro")
  reuse+=(--derivatives smriprep=/anatomy)
fi
if [[ -n ${PADDED_BET:-} ]]; then
  [[ "$PADDED_BET" = /* && -x "$PADDED_BET" ]]
  extra+=(--bind "$PADDED_BET:/opt/ru-padding/bet:ro" --env PREPEND_PATH=/opt/ru-padding)
  sha256sum "$PADDED_BET" > logs/extraction.sha256
fi
apptainer run --cleanenv --containall \
  "${extra[@]}" \
  --bind "$input:/data:ro" --bind "$base/derivatives:/out" --bind "$base/work:/work" \
  --bind "$tf:/templateflow" --bind "$license:/opt/fs_license.txt:ro" \
  --env TEMPLATEFLOW_HOME=/templateflow --env OMP_NUM_THREADS=8 \
  --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
  --pwd /work "$image" /data /out participant \
  "${reuse[@]}" "${spatial[@]}" --participant-label "$label" --notrack --fs-no-reconall --fs-license-file /opt/fs_license.txt \
  --output-spaces func T1w --nprocs "${RU_NPROCS:-16}" --omp-nthreads 8 --mem "${RU_MEM_MB:-40000}" \
  --random-seed 20261221 --stop-on-first-crash -w /work
date -u
if [[ ${RU_PREFETCH:-0} == 1 ]]; then
  printf '%s\n' "$label" > logs/prefetched
fi
