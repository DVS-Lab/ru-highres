# Archived source: zstat organization

Historical study code, not an executable workflow. See [provenance and redactions](../README.md).

## zstat_organization.ipynb

### Code block 1

```python
#single trial estimates
import shutil
import os
import pandas as pd

task = ['aff','inf']
run = ['1','2']
#subject = private_list

dirname = os.path.dirname('<PROJECT>/derivatives/fsl/')

for sub in subject:
    if not os.path.exists(os.path.join(dirname,'zstats_new/sub-'+str(sub))):
        os.makedirs(os.path.join(dirname,'zstats_new/sub-'+str(sub)))
    for t in task:
        for r in run:
            input = os.path.join('<PROJECT>/EVfiles','sub-'+str(sub),'func/sub-'+str(sub)+'_task-'+t+'_run-0'+str(r)+'_events.tsv')
            f = pd.read_csv(input, sep = '\t')
            trial_type = f[f['trial_type'].str.contains("feedback")]
            trial_type = trial_type['trial_type']

            choice = f[f['trial_type'].str.contains("choice")]
            choice = choice['trial_type']

            trial_type = pd.DataFrame(trial_type)
            choice = pd.DataFrame(choice)

            for ntrial in range(1,len(trial_type)+1):
                if ntrial < 10:
                    trial = '0'+str(ntrial)
                else:
                    trial = str(ntrial)
                type = trial_type.iloc[ntrial-1]['trial_type']
                choice_type = choice.iloc[ntrial-1]['trial_type']
                file = os.path.join(dirname,"sub-"+str(sub), 'L1_task-'+ t +'_model-02_run-0'+ str(r) + '_trial-'+ str(trial) + '.feat/stats/zstat1.nii.gz')
                new_file = os.path.join(dirname,"zstats_new/sub-"+str(sub), 'sub'+str(sub)+'_task-'+t+'_run-0'+str(r)+'_trial-'+str(trial)+'_'+str(choice_type)+'_'+str(type)+'_zstat1.nii.gz')
                newPath = shutil.copy(file, new_file)
```

### Code block 2

```python
# model1
import shutil
import os
import pandas as pd

task = ['aff','inf']
run = ['1','2']
feedback = [1,2,3,4]
subject = private_list
#subject = private_list
dirname = os.path.dirname('<PROJECT>/derivatives/fsl/')

for sub in subject:
    if not os.path.exists(os.path.join(dirname,'zstats_model1/sub-'+str(sub))):
        os.makedirs(os.path.join(dirname,'zstats_model1/sub-'+str(sub)))
    for t in task:
        for r in run:
            for fb in feedback:
                file = os.path.join(dirname,"sub-"+str(sub), 'L1_task-'+ t +'_model-01_run-0'+ str(r) + '.feat/stats/zstat'+ str(fb)+'.nii.gz')
                new_file = os.path.join(dirname,"zstats_model1/sub-"+str(sub), 'sub'+str(sub)+'_task-'+t+'_run-0'+str(r)+'_zstat'+ str(fb)+'.nii.gz')
                newPath = shutil.copy(file, new_file)
```

### Code block 3

```python
# model1 -beta images
import shutil
import os
import pandas as pd

task = ['aff','inf']
run = ['1','2']
feedback = [1,2,3,4]
subject = private_list
#subject = private_list
dirname = os.path.dirname('<PROJECT>/derivatives/fsl/')

for sub in subject:
    if not os.path.exists(os.path.join(dirname,'varcope_model1/sub-'+str(sub))):
        os.makedirs(os.path.join(dirname,'varcope_model1/sub-'+str(sub)))
    for t in task:
        for r in run:
            for fb in feedback:
                file = os.path.join(dirname,"sub-"+str(sub), 'L1_task-'+ t +'_model-01_run-0'+ str(r) + '.feat/stats/varcope'+ str(fb)+'.nii.gz')
                new_file = os.path.join(dirname,"varcope_model1/sub-"+str(sub), 'sub'+str(sub)+'_task-'+t+'_run-0'+str(r)+'_varcope'+ str(fb)+'.nii.gz')
                newPath = shutil.copy(file, new_file)
```
