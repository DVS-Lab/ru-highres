#!/usr/bin/env bash
# Isolated BET sensitivity checks. Do not replace fMRIPrep outputs.
set -euo pipefail
umask 077
image=${FMRIPREP_IMAGE:?set the original container path}
work=${1:?fMRIPrep work directory}
sub=${2:?sub-label}
out=${3:?fresh private directory}
[[ $sub =~ ^sub-[[:alnum:]]+$ && $out = /* && $work = /* ]]
flow="$work/fmriprep_26_0_wf/${sub/-/_}_wf"
mkdir -m 700 "$out"
for task in affective informative; do
    for run in 01 02; do
        key="task-${task}_run-${run}"
        fit="$flow/bold_fit_${key//-/_}_wf"
        before=("$fit"/enhance_and_skullstrip_bold_wf/n4_correct/*.nii.gz)
        after=("$fit"/unwarp_boldref/*.nii.gz)
        [[ ${#before[@]} == 1 && ${#after[@]} == 1 && -f ${before[0]} && -f ${after[0]} ]]
        dest="$out/$key"
        mkdir "$dest"
        apptainer exec --cleanenv --containall --pwd /qc \
          --bind "${before[0]}:/before.nii.gz:ro" --bind "${after[0]}:/after.nii.gz:ro" \
          --bind "$dest:/qc" --env FSLOUTPUTTYPE=NIFTI_GZ "$image" bash -ec '
            bet /after.nii.gz replay -m -f 0.20
            bet /before.nii.gz before -m -f 0.20
            bet /after.nii.gz lower -m -f 0.15
            # BET -Z uses dc, absent in this container. Its 100 mm rule gives
            # 13 replicas of each end slice for this 30 x 1.8 mm acquisition.
            [[ $(fslval /after.nii.gz dim3) -eq 30 ]]
            [[ $(fslval /after.nii.gz pixdim3) == 1.800* ]]
            fslroi /after.nii.gz low 0 -1 0 -1 0 1
            fslroi /after.nii.gz high 0 -1 0 -1 29 1
            a=() b=()
            for i in {1..13}; do a+=(low); b+=(high); done
            fslmerge -z extended "${a[@]}" /after.nii.gz "${b[@]}"
            bet extended strip -m -f 0.20
            fslroi strip padded 0 -1 0 -1 13 30
            fslcpgeom /after.nii.gz padded.nii.gz
            for mode in replay lower padded; do
                3dAutomask -apply_prefix "${mode}_masked.nii.gz" -dilate 1 \
                  -prefix "${mode}_afni.nii.gz" "${mode}.nii.gz"
            done
          ' > "$dest/bet.log" 2>&1
    done
done
