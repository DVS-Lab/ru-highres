# Archived source: FEAT and preprocessing

Historical study code, not an executable workflow. See [provenance and redactions](../README.md).

## L1_task-feedback_model-01.sh

```bash
#!/usr/bin/env bash

maindir=<PROJECT>

sub=$1
run=$2
TASK=$3

#if [[ ${TASK} == "aff" ]]; then
#	task_full=affective
#elif [[ ${TASK} == "inf" ]]; then
#	task_full=informative
#else
#	echo "bad task name. exiting..."
#	exit
#fi

if [[ "$TASK" == "aff" ]]; then
	task_full=affective
elif [[ "$TASK" == "inf" ]]; then
	task_full=informative
else
	echo "bad task name. exiting..."
	exit
fi


# set input and output and adjust for ppi
MAINOUTPUT=${maindir}/derivatives/fsl/sub-${sub}
#ar1out=${maindir}/derivatives/SrikarKatta/ar1
#mkdir -p $ar1out

mkdir -p $MAINOUTPUT
DATA=${maindir}/bids/sub-${sub}/func/sub-${sub}_task-${task_full}_run-0${run}_bold.nii.gz
CONFOUNDEVS=${maindir}/derivatives/fsl/confounds/sub-${sub}/sub-${sub}_task-${task_full}_run-${run}_desc-fslConfounds.tsv
EVDIR=${maindir}/EVfiles/sub-${sub}/run_${run}

TYPE=act
OUTPUT=${MAINOUTPUT}/L1_task-${TASK}_model-03_run-0${run}_subj


# check for output and skip existing
if [ -e ${OUTPUT}.feat/cluster_mask_zstat1.nii.gz ]; then
	echo "exiting because output exists"
	exit
else
   echo "missing: $OUTPUT " >> ${maindir}/re-runL1.log
	# Destructive cleanup omitted
fi


MISSED_TRIAL=${EVDIR}_missed_trial.txt
if [ -e $MISSED_TRIAL ]; then
	EV_SHAPE=3
else
	EV_SHAPE=10
fi

ITEMPLATE=${maindir}/Templates/L1_task_${TASK}_model-01.fsf
OTEMPLATE=${MAINOUTPUT}/L1_sub-${sub}_task-${TASK}_model-03_run-0${run}_subj.fsf
sed -e 's@OUTPUT@'$OUTPUT'@g' \
-e 's@DATA@'$DATA'@g' \
-e 's@EVDIR@'$EVDIR'@g' \
-e 's@MISSED_TRIAL@'$MISSED_TRIAL'@g' \
-e 's@EV_SHAPE@'$EV_SHAPE'@g' \
-e 's@CONFOUNDEVS@'$CONFOUNDEVS'@g' \
<$ITEMPLATE> $OTEMPLATE

# runs feat on output template
feat $OTEMPLATE

# fix registration as per NeuroStars post:
# https://neurostars.org/t/paerforming-full-glm-analysis-with-fsl-on-the-bold-images-preprocessed-by-fmriprep-without-re-registering-the-data-to-the-mni-space/784/3
mkdir -p ${OUTPUT}.feat/reg
ln -s $FSLDIR/etc/flirtsch/ident.mat ${OUTPUT}.feat/reg/example_func2standard.mat
ln -s $FSLDIR/etc/flirtsch/ident.mat ${OUTPUT}.feat/reg/standard2example_func.mat
ln -s ${OUTPUT}.feat/mean_func.nii.gz ${OUTPUT}.feat/reg/standard.nii.gz

# delete unused files
# Destructive cleanup omitted
# Destructive cleanup omitted
# Destructive cleanup omitted
# Destructive cleanup omitted
```

## L1_task-feedback_model-02.sh

```bash
#!/usr/bin/env bash

maindir=<PROJECT>

sub=$1
run=$2
trial=$3
TASK=$4


# set input and output and adjust for ppi
MAINOUTPUT=${maindir}/derivatives/fsl/sub-${sub}
#ar1out=${maindir}/derivatives/SrikarKatta/ar1
#mkdir -p $ar1out

if [[ "$TASK" == "aff" ]]; then
	task_full=affective
elif [[ "$TASK" == "inf" ]]; then
	task_full=informative
else
	echo "bad task name. exiting..."
	exit
fi


mkdir -p $MAINOUTPUT
DATA=${maindir}/bids/sub-${sub}/func/sub-${sub}_task-${task_full}_run-0${run}_bold.nii.gz
EVDIR=${maindir}/EVfiles/sub-${sub}/SingleTrial/${TASK}/run0${run}
TRIAL_EV=${maindir}/EVfiles/sub-${sub}/SingleTrial/${TASK}/run0${run}_Trial${trial}
CONFOUNDEVS=${maindir}/derivatives/fsl/confounds/sub-${sub}/sub-${sub}_task-${task_full}_run-${run}_desc-fslConfounds.tsv

if [ ! -e ${TRIAL_EV}_feedback_trial.txt ]; then
	echo "cannot find EV"
	exit
	fi


TYPE=act
trialn_pad=`zeropad ${trial} 2`

OUTPUT=${MAINOUTPUT}/L1_task-${TASK}_model-02_run-0${run}_trial-${trialn_pad}


# check for output and skip existing
if [ -e ${OUTPUT}.feat/cluster_mask_zstat1.nii.gz ]; then
#fslmaths ${OUTPUT}.feat/stats/res4d.nii.gz -Tar1 $ar1out/sub-${sub}_task-${TASK}_run-${run}_ar1
	exit
else
   echo "missing: $OUTPUT " >> ${maindir}/re-runL1.log
	# Destructive cleanup omitted
fi


MISSED_TRIAL=${EVDIR}_missed_trial.txt
if [ -s $MISSED_TRIAL ]; then
	EV_SHAPE=3
else
	EV_SHAPE=10
fi

ITEMPLATE=${maindir}/Templates/L1_task_inf_model-02.fsf
OTEMPLATE=${MAINOUTPUT}/L1_sub-${sub}_task-${TASK}_model-02_run-0${run}_trial-${trialn_pad}.fsf
sed -e 's@OUTPUT@'$OUTPUT'@g' \
-e 's@DATA@'$DATA'@g' \
-e 's@EVDIR@'$EVDIR'@g' \
-e 's@TRIAL_EV@'$TRIAL_EV'@g' \
-e 's@MISSED_TRIAL@'$MISSED_TRIAL'@g' \
-e 's@EV_SHAPE@'$EV_SHAPE'@g' \
-e 's@CONFOUNDEVS@'$CONFOUNDEVS'@g' \
<$ITEMPLATE> $OTEMPLATE

# runs feat on output template
feat $OTEMPLATE

# fix registration as per NeuroStars post:
# https://neurostars.org/t/paerforming-full-glm-analysis-with-fsl-on-the-bold-images-preprocessed-by-fmriprep-without-re-registering-the-data-to-the-mni-space/784/3
mkdir -p ${OUTPUT}.feat/reg
ln -s $FSLDIR/etc/flirtsch/ident.mat ${OUTPUT}.feat/reg/example_func2standard.mat
ln -s $FSLDIR/etc/flirtsch/ident.mat ${OUTPUT}.feat/reg/standard2example_func.mat
ln -s ${OUTPUT}.feat/mean_func.nii.gz ${OUTPUT}.feat/reg/standard.nii.gz

# delete unused files
# Destructive cleanup omitted
# Destructive cleanup omitted
# Destructive cleanup omitted
# Destructive cleanup omitted
```

## L2_task-feedback_model-01.sh

```bash
#!/usr/bin/env bash

maindir=<PROJECT>

sub=$1
TASK=$2


# set input and output and adjust for ppi
MAINOUTPUT=${maindir}/derivatives/fsl/sub-${sub}
#ar1out=${maindir}/derivatives/SrikarKatta/ar1
#mkdir -p $ar1out

mkdir -p $MAINOUTPUT
INPUT1=${maindir}/derivatives/fsl/sub-${sub}/L1_task-${TASK}_model-03_run-01_subj.feat
INPUT2=${maindir}/derivatives/fsl/sub-${sub}/L1_task-${TASK}_model-03_run-02_subj.feat

TYPE=act
OUTPUT=${MAINOUTPUT}/L2_task-${TASK}_model-03_subj


# check for output and skip existing
if [ -e ${OUTPUT}.gfeat/cope7.feat/cluster_mask_zstat1.nii.gz ]; then
	echo "exiting because output exists"
	exit
else
   echo "missing: $OUTPUT " >> ${maindir}/re-runL2.log
	# Destructive cleanup omitted
fi


ITEMPLATE=${maindir}/Templates/L2_task_feedback_model-01.fsf
OTEMPLATE=${MAINOUTPUT}/L2_sub-${sub}_task-${TASK}_model-03_subj.fsf
sed -e 's@OUTPUT@'$OUTPUT'@g' \
-e 's@INPUT1@'$INPUT1'@g' \
-e 's@INPUT2@'$INPUT2'@g' \
<$ITEMPLATE> $OTEMPLATE

# runs feat on output template
feat $OTEMPLATE

# delete unused files
# Destructive cleanup omitted
# Destructive cleanup omitted
# Destructive cleanup omitted
# Destructive cleanup omitted
```

## fmriprep.sh

```bash
# example code for FMRIPREP
# runs FMRIPREP on input subject
# usage: bash fmriprep.sh sub
# example: bash fmriprep.sh <label>

sub=$1

# ensure paths are correct irrespective from where user runs the script
scriptdir="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
maindir="$(dirname "$scriptdir")"

# base bids directory (from Bart: https://github.com/klabhub/ds.tacsCardGame)
inputdir=<PROJECT>

# make derivatives and scratch folders if they do not exist.
outputdir=${maindir}/derivatives
if [ ! -d ${outputdir} ]; then
	mkdir -p ${outputdir}
fi
scratchdir=<SCRATCH>
if [ ! -d $scratchdir ]; then
	mkdir -p $scratchdir
fi

# run fmriprep through singularity
# note: singularity doesn't seem to read the bids directory correctly unless it has a parent directory in the container
singularity run --cleanenv -B ${inputdir}:/input -B $outputdir:/output -B <TOOLS>/licenses:/opts -B $scratchdir:/scratch \
<TOOLS>/fmriprep-20.1.0.simg \
/input/bids /output \
participant --participant_label $sub \
-t affective \
--use-aroma --error-on-aroma-warnings --stop-on-first-crash \
--fs-no-reconall --fs-license-file /opts/fs_license.txt \
-w /scratch
```

## gen3colfiles.sh

```bash
#!/usr/bin/env bash

# this script will convert your BIDS *events.tsv files into the 3-col format for FSL
# it relies on Tom Nichols' converter, which we store locally under <TOOLS>
# https://github.com/bids-standard/bidsutils


maindir=<PROJECT>
baseout=${maindir}/EVfiles
if [ ! -d ${baseout} ]; then
  mkdir -p $baseout
fi

for sub in <PRIVATE_LIST>; do
	for run in `seq 2`; do
	  input=${maindir}/EVfiles/sub-${sub}/quartile_subj_run${run}.tsv
	  output=${baseout}/sub-${sub}
	  mkdir -p $output
      if [ -e $input ]; then
        bash <TOOLS>/bidsutils/BIDSto3col/BIDSto3col.sh $input ${output}/run_${run}_subj
	  else
	    echo "PATH ERROR: cannot locate ${input}."
	    exit
      fi
	done
done
```

## loop_runfmriprep.sh

```bash
#!/bin/bash

#for sub in <PRIVATE_LIST>; do
for sub in <PRIVATE_LIST>; do
#Manages the number of jobs and cores
	SCRIPTNAME=<PROJECT>/Code/fmriprep.sh
	NCORES=5
	while [ $(ps -ef | grep -v grep | grep $SCRIPTNAME | wc -l) -ge $NCORES ]; do
		sleep 1s
	done
	bash $SCRIPTNAME $sub &

	sleep 5s
done
```

## run_fmriprep.sh

```bash
#!/bin/bash

for subrun in <PRIVATE_RUNS>; do
#for subrun in <PRIVATE_RUNS>; do
	set -- $subrun
	sub=$1
	nruns=$2

      script=code/fmriprep.sh
      NCORES=8
      while [ $(ps -ef | grep -v grep | grep $script | wc -l) -ge $NCORES ]; do
         sleep 1s
      done
      bash $script $sub &
      sleep 5s
done
```

## runall_L1stats_model-01.sh

```bash
#!/bin/bash


for sub in <PRIVATE_LIST>; do
#for sub in <PRIVATE_LIST>; do
	for run in `seq 2`; do
		for TASK in inf; do
		 #Manages the number of jobs and cores
		 SCRIPTNAME=L1_task-feedback_model-01.sh
		 NCORES=10
		 while [ $(ps -ef | grep -v grep | grep $SCRIPTNAME | wc -l) -ge $NCORES ]; do
                  sleep 1s
		 done
		 bash $SCRIPTNAME $sub $run $TASK &
		 sleep 1s
		 done


	done
done
```

## runall_L1stats_model-02.sh

```bash
#!/bin/bash



for sub in <PRIVATE_LIST>; do
	for run in `seq 2`; do
		 for trial in `seq 40`; do
             for TASK in aff inf; do
			 #Manages the number of jobs and cores
			 SCRIPTNAME=L1_task-feedback_model-02.sh
			 NCORES=10
			 while [ $(ps -ef | grep -v grep | grep $SCRIPTNAME | wc -l) -ge $NCORES ]; do
                      sleep 1s
			 done
			 bash $SCRIPTNAME $sub $run $trial $TASK &
			 sleep 1s
			 done
			done


	done
done
```

## runall_L2stats_model-01.sh

```bash
#!/bin/bash


for sub in <PRIVATE_LIST>; do
#for sub in <PRIVATE_LIST>; do
		for TASK in inf; do
		 #Manages the number of jobs and cores
		 SCRIPTNAME=L2_task-feedback_model-01.sh
		 NCORES=8
		 while [ $(ps -ef | grep -v grep | grep $SCRIPTNAME | wc -l) -ge $NCORES ]; do
                  sleep 1s
		 done
		 bash $SCRIPTNAME $sub $TASK &
		 sleep 1s
		 done


done
```
