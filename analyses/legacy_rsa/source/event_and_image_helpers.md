# Archived source: event and image helpers

Historical study code, not an executable workflow. See [provenance and redactions](../README.md).

## 3col.py

```python
import pandas as pd
import numpy as np
import os
import glob

dirname = os.path.dirname("<PROJECT>/EVfiles/")
for sub in private_list:

    #define paths
    inpath = os.path.join(dirname,"sub-"+str(sub), 'func')
    outpath = os.path.join(dirname,"sub-"+str(sub), 'model-01/aff')
    os.chdir(inpath)
    files = glob.glob('*aff*.tsv')
    for f in files:
        runnum = f[-13:-11]
        if runnum == '01':
            run = '01'
        else:
            run = '02'
        df = pd.read_csv(f, sep="\t")
        choices = df[df['trial_type'].str.contains(r'choice(?!$)')].reset_index()
        # all choices
        trials_df = choices.drop(['trial_type','response_time','index'], axis=1)
        trials_df['height'] = 1
        out_data = os.path.join(outpath, "run-"+str(run)+"_choices.txt")
        trials_df.to_csv(out_data, header=None, index=None, sep=' ', mode='a')
```

## 3col_aff.py

```python
import pandas as pd
import numpy as np
import os
import glob
dirname = os.path.dirname("<PROJECT>/EVfiles/")
for sub in private_list:
#sub = private_example
    #define paths
    inpath = os.path.join(dirname,"sub-"+str(sub), 'func')
    outpath = os.path.join(dirname,"sub-"+str(sub), 'SingleTrial/aff')
    os.chdir(inpath)
    files = glob.glob('*aff*.tsv')
    for f in files:
        runnum = f[-13:-11]
        if runnum == '01':
            run = '01'
        else:
            run = '02'
        df = pd.read_csv(f, sep="\t")
        choices = df[df['trial_type'].str.contains(r'choice(?!$)')].reset_index()
        feedback = df[df['trial_type'].str.contains(r'feedback(?!$)')].reset_index()
        miss = df[df['trial_type'].str.contains(r'missed(?!$)')].reset_index()
        # all choices
        trials_df = choices.drop(['trial_type','response_time','index'], axis=1)
        trials_df['height'] = 1
        out_data = os.path.join(outpath, "run"+str(run)+"_choices.txt")
        trials_df.to_csv(out_data, header=None, index=None, sep=' ', mode='a')
        # misses
        miss_df = miss.drop(['trial_type','response_time','index'], axis=1)
        miss_df['height'] = 1
        out_data = os.path.join(outpath, "run"+str(run)+"_missed_trial.txt")
        miss_df.to_csv(out_data, header=None, index=None, sep=' ', mode='a')
        # feedback
        for i in range(feedback.shape[0]):
            feedback_onset = feedback.loc[i,'onset']
            feedback_duration = feedback.loc[i,'duration']
            feedback_height = 1
            feedback_df = [feedback_onset, feedback_duration, feedback_height]
            feedback_df = pd.DataFrame(feedback_df).T
            out_data = os.path.join(outpath, "run"+str(run)+"_Trial"+str(i+1)+"_feedback_trial.txt")
            feedback_df.to_csv(out_data, header=None, index=None, sep=' ', mode='a')
            Rest_feedback_df = feedback.drop(['trial_type','response_time','index'], axis=1)
            Rest_feedback_df = Rest_feedback_df.drop(i, axis=0)
            Rest_feedback_df['height'] = 1
            out_data = os.path.join(outpath, "run"+str(run)+"_Trial"+str(i+1)+"_feedback_AllOtherTrial.txt")
            Rest_feedback_df.to_csv(out_data, header=None, index=None, sep=' ', mode='a')
```

## MakeConfounds.py

```python

# coding: utf-8

# E.G. use
# Local example omitted

# TO DO:
# 1. write to subject folders, create if it doesn't exist
# 2. simplify input argument to project name. all paths should be standardized within a project folder
# 3. check for existence of output before overwiting older output. helps with version control on datalad.
# 4. give option to overwrite existing output


import numpy as np
import pandas as pd
import argparse
import os
import re

parser = argparse.ArgumentParser(description='Give me a path to your fmriprep output')
group = parser.add_mutually_exclusive_group(required=True)

group.add_argument('--fmriprepDir',default=None, type=str,help="This is the full path to your fmriprep dir")
args = parser.parse_args()

fmriprep_path = args.fmriprepDir

print("finding confound files located in %s"%(fmriprep_path))
#make list of confound tsvs
cons=[]
for root, dirs, files in os.walk(fmriprep_path):
    for f in files:
        if f.endswith('-confounds_regressors.tsv'):
            cons.append(os.path.join(root, f))


for f in cons:
    sub=re.search('/func/(.*)_task', f).group(1)
    run=re.search('_run-(.*)_desc', f).group(1)
    task=re.search('_task-(.*)_run',f).group(1)
    derivitive_path=re.search('(.*)fmriprep/sub',f).group(1)


    outfile="%s_task-%s_run-%s_desc-fslConfounds.tsv"%(sub,task,run)


    #read in the confounds, aroma mixing, and aroma confound indexes
    con_regs=pd.read_csv(f,sep='\t')

    other=['csf','white_matter']
    cosine = [col for col in con_regs if col.startswith('cosine')]
    NSS = [col for col in con_regs if col.startswith('non_steady_state')]
    #motion_out=[col for col in con_regs if col.startswith('motion_outlier')]
    aroma_motion=[col for col in con_regs if col.startswith('aroma')]

    filter_col=np.concatenate([cosine,NSS,aroma_motion,other])#here we combine all NSS AROMA motion & the rest

    #This Dataframe will be the full filter matrix
    df_all=con_regs[filter_col]
    outdir=derivitive_path+"fsl/confounds_ICA-AROMA/%s/" %(sub)

    if not os.path.exists(outdir):
        os.makedirs(outdir)
    output=outdir+outfile
    print(sub,run,task)

    df_all.to_csv(output,index=False,sep='\t',header=False)
```

## MakeConfounds_noAROMA.py

```python
# Extracts confound regressors for use in feat
# E.G. use
# Local example omitted
#
# originally written by Jeff Dennison
# latest version here: https://github.com/DVS-Lab/general/blob/master/MakeConfounds.py


import numpy as np
import pandas as pd
import argparse
import os
import re

# check arg (input path)
parser = argparse.ArgumentParser(description='Give me a path to your fmriprep output')
group = parser.add_mutually_exclusive_group(required=True)
group.add_argument('--fmriprepDir',default=None, type=str,help="This is the full path to your fmriprep dir")
args = parser.parse_args()
fmriprep_path = args.fmriprepDir

#make list of confound tsvs
cons=[]
for root, dirs, files in os.walk(fmriprep_path):
    for f in files:
        if f.endswith('-confounds_regressors.tsv'): # note: newer versions of fmriprep end with -confounds_timeseries.tsv
            cons.append(os.path.join(root, f))

# loop through files
for f in cons:

    # parse key-value pairs and build variables
    sub=re.search('/func/(.*)_task', f).group(1)
    run=re.search('_run-(.*)_desc', f).group(1)
    task=re.search('_task-(.*)_run',f).group(1)
    derivatives_path=re.search('(.*)fmriprep/sub',f).group(1)

    #read in confound file and build matrix
    con_regs=pd.read_csv(f,sep='\t')
    # other=['csf','white_matter'] # use aCompCor instead
    aCompCor =['a_comp_cor_00','a_comp_cor_01','a_comp_cor_02','a_comp_cor_03','a_comp_cor_04','a_comp_cor_05'] # use aCompCor instead
    cosine = [col for col in con_regs if col.startswith('cosine')]
    NSS = [col for col in con_regs if col.startswith('non_steady_state')]
    # aroma_motion=[col for col in con_regs if col.startswith('aroma_motion_')] # skipping aroma due to reproducibility issues
    motion = ['trans_x','trans_y','trans_z','rot_x','rot_y','rot_z']
    fd = ['framewise_displacement']
    filter_col=np.concatenate([cosine,NSS,motion,aCompCor,fd])
    df_all=con_regs[filter_col]

    # replace n/a values with 0 so that FSL doesn't ignore the whole column
    #DataFrame.fillna(value=None, method=None, axis=None, inplace=False, limit=None, downcast=None)
    df_all.fillna(0, inplace=True)

    # generate output files
    outfile="%s_task-%s_run-%s_desc-fslConfounds.tsv"%(sub,task,run)
    outdir=derivatives_path+"fsl/confounds/%s/" %(sub)
    if not os.path.exists(outdir):
        os.makedirs(outdir)
    output=outdir+outfile
    print(sub,run,task)
    df_all.to_csv(output,index=False,sep='\t',header=False)
```

## heuristics_even.py

```python
import os
import numpy as np

def create_key(template, outtype=('nii.gz',), annotation_classes=None):
    if template is None or not template:
        raise ValueError('Template must be a valid format string')

    return template, outtype, annotation_classes

#0005: fmap/sub-<label>[_ses-<session_label>][_acq-<label>][_run-<run_index>]_magnitude1.nii[.gz]
#0006: fmap/sub-<label>[_ses-<session_label>][_acq-<label>][_run-<run_index>]_phasediff.nii[.gz]

def infotodict(seqinfo):

    t1w = create_key('sub-{subject}/anat/sub-{subject}_T1w')
    mag = create_key('sub-{subject}/fmap/sub-{subject}_magnitude')
    phase = create_key('sub-{subject}/fmap/sub-{subject}_phasediff')
    aff = create_key('sub-{subject}/func/sub-{subject}_task-affective_run-{item:02d}_bold')
    inform = create_key('sub-{subject}/func/sub-{subject}_task-informative_run-{item:02d}_bold')
    card=create_key('sub-{subject}/func/sub-{subject}_task-card_run-{item:02d}_bold')

    info = {t1w: [], mag: [], phase: [], aff: [], inform: [], card: []}


    for s in seqinfo:
        if ('_mpr_' in s.series_id):
            info[t1w]=[s.series_id]

        if (s.TE == 5.19) and ('gre_field' in s.protocol_name):
            info[mag] = [s.series_id]
        if (s.TE == 7.65) and ('gre_field' in s.protocol_name):
            info[phase] = [s.series_id]

        if (s.dim4 == 326) and ('_8' in s.dcm_dir_name):
            info[aff].append({'item': s.series_id})
        if (s.dim4 == 326) and ('_10' in s.dcm_dir_name):
            info[aff].append({'item': s.series_id})

        if (s.dim4 == 326) and ('_7' in s.dcm_dir_name):
            info[inform].append({'item': s.series_id})
        if (s.dim4 == 326) and ('_9' in s.dcm_dir_name):
            info[inform].append({'item': s.series_id})

        if ('CARD_TASK' in s.protocol_name):
            info[card].append({'item': s.series_id})


    return info
```

## zstat_data_organization.py

```python
import shutil
import os

task = ['aff','inf']
run = ['1','2']

# dirname = os.path.dirname('<PROJECT>/derivatives/fsl/')
# for sub in private_list:
#     if not os.path.exists(os.path.join(dirname,'zstats/sub-'+str(sub))):
#         os.makedirs(os.path.join(dirname,'zstats/sub-'+str(sub)))
#         for t in task:
#             for r in run:
#                 for trial in range(0,41):
#                     if trial < 10:
#                         trial = '0'+str(trial)
#                         file = os.path.join(dirname,"sub-"+str(sub), '/L1_task-', t, 'model-02_run-0', str(r),'_trial-', str(trial), '.feat/stats/zstat1.nii.gz')
#                         new_file = os.path.join(dirname,"sub-"+str(sub), '/L1_task-', t, 'model-02_run-0', str(r),'_trial-', str(trial), '_zstat1.nii.gz')
#                         newPath = shutil.copy(file, new_file)


dirname = os.path.dirname('<PROJECT>/derivatives/fsl/')

sub = private_example
if not os.path.exists(os.path.join(dirname,'zstats/sub-'+str(sub))):
    os.makedirs(os.path.join(dirname,'zstats/sub-'+str(sub)))
    for t in task:
        for r in run:
            input = os.path.join(r'data\projects\ru-highres\EVfiles','sub-'+str(sub),'func\sub-'+str(sub)+'_task-'+t+'_run-0'+str(r)+'_events.tsv')
            f = pd.read_csv(input, sep = '\t')
            trial_type = f[f['trial_type'].str.contains("feedback")]
            trial_type = trial_type['trial_type']
            trial_type = pd.DataFrame(trial_type)
            ntrial = 1
            if ntrial < 10:
                trial = '0'+str(ntrial)
            type = trial_type.iloc[ntrial-1]['trial_type']
            file = os.path.join(dirname,"sub-"+str(sub), 'L1_task-'+ t +'_model-02_run-0'+ str(r) + '_trial-'+ str(trial) + '.feat\stats\zstat1.nii.gz')
            new_file = os.path.join(dirname,"zstats\sub-"+str(sub), 'sub'+str(sub)+'_task-'+t+'_run-0'+str(r)+'_trial-'+str(trial)+'_'+str(type)+'_zstat1.nii.gz')
            newPath = shutil.copy(file, new_file)
```
