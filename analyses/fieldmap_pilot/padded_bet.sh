#!/usr/bin/env bash
# Mounted as /opt/ru-padding/bet in the study fMRIPrep 26 container only.
set -euo pipefail
real=/app/.pixi/envs/fmriprep/bin/bet
case "$PWD" in
  /work/fmriprep_26_0_wf/sub_*_wf/bold_fit_task_*_wf/skullstrip_bold_wf/skullstrip_first_pass) ;;
  *) exec "$real" "$@" ;;
esac

# Fail closed if Nipype's corrected-reference command or slab geometry changes.
[[ $# == 5 && "$3" == -f && "$4" == 0.20 && "$5" == -m ]]
[[ "$1" =~ ^sub-[[:alnum:]]+_task-(affective|informative|card)_run-0[12]_space-run_boldref\.nii\.gz$ ]]
stem=${1%.nii.gz}
[[ "$2" == "${stem}_brain.nii.gz" && "$FSLOUTPUTTYPE" == NIFTI_GZ ]]
[[ $(fslval "$1" dim3) -eq 30 && $(fslval "$1" pixdim3) == 1.800* ]]
[[ $(fslval "$1" dim4) -eq 1 ]]
mkdir -p /work/padding-audit
temp=$(mktemp -d "$PWD/padding.XXXXXXXX")
fslroi "$1" "$temp/low" 0 -1 0 -1 0 1
fslroi "$1" "$temp/high" 0 -1 0 -1 29 1
a=() b=()
for i in {1..13}; do a+=("$temp/low"); b+=("$temp/high"); done
fslmerge -z "$temp/extended" "${a[@]}" "$1" "${b[@]}"
"$real" "$temp/extended" "$temp/strip" -m -f 0.20
for suffix in '' _mask; do
  dst="${stem}_brain${suffix}.nii.gz"
  fslroi "$temp/strip$suffix" "$dst" 0 -1 0 -1 13 30
  fslcpgeom "$1" "$dst"
done
# Keep extension and outputs for independent checks, even if Nipype prunes files.
mv "$temp" "/work/padding-audit/$stem"
