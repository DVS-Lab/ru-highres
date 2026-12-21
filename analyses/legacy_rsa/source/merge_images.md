# Archived source: merge images

Historical study code, not an executable workflow. See [provenance and redactions](../README.md).

## merge_images.ipynb

### Code block 1

```python
%matplotlib inline
import os
import glob
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import nibabel as nib
from nilearn.image import concat_imgs,mean_img
from nilearn.plotting import plot_glass_brain
from nltools.data import Brain_Data, Adjacency
```

### Code block 2

```python
datapath = '<PROJECT>/derivatives/fsl/zstats_new/'
#subjects = private_list
subjects = private_list
condition = ["feedback_1","feedback_2","feedback_3","feedback_4","feedback_D","feedback_K","feedback_X","feedback_Z"]
for sub in subjects:
    for con in condition:
        out = str(sub) + "_" + con + "_mean"
        event = glob.glob(datapath+'sub-'+str(sub)+'/*'+con+'*')
        event_img = concat_imgs(event)
        mean_event_img = mean_img(event_img)
        nib.save(mean_event_img, os.path.join(datapath,"sub-"+str(sub),"sub-"+out+".nii.gz"))
```

### Code block 3

```python
datapath = '<PROJECT>/derivatives/fsl/zstats/'
subjects = private_list
condition = ["feedback_1","feedback_2","feedback_3","feedback_4","feedback_D","feedback_K","feedback_X","feedback_Z"]
for sub in subjects:
    for con in condition:
        list_early = []
        list_late = []
        event = glob.glob(datapath+'sub-'+str(sub)+'/*'+con+"_zstat1"+'*')
        for e in event:
            trial = e.split("_")[3]
            trial_number = trial.split("-")[1]
            if int(trial_number) < 21:
                list_early.append(e)
            else:
                list_late.append(e)
        out_early = str(sub) + "_" + con + "_early_mean"
        event_img_early = concat_imgs(list_early)
        mean_event_img_early = mean_img(event_img_early)
        nib.save(mean_event_img_early, os.path.join(datapath,"sub-"+str(sub),"sub-"+out_early+".nii.gz"))

        out_late = str(sub) + "_" + con + "_late_mean"
        event_img_late = concat_imgs(list_late)
        mean_event_img_late = mean_img(event_img_late)
        nib.save(mean_event_img_late, os.path.join(datapath,"sub-"+str(sub),"sub-"+out_late+".nii.gz"))
```

### Code block 4

```python
datapath = '<PROJECT>/derivatives/fsl/zstats_new/'
subjects = private_list
condition = ["feedback_1","feedback_2","feedback_3","feedback_4"]
for sub in subjects:
    for con in condition:
        list_early = []
        list_late = []
        event = glob.glob(datapath+'sub-'+str(sub)+'/*'+con+"_zstat1"+'*')
        for e in event:
            trial = e.split("_")[4]
            trial_number = trial.split("-")[1]
            if int(trial_number) < 21:
                list_early.append(e)
            else:
                list_late.append(e)
        out_early = str(sub) + "_" + con + "_early_mean"
        event_img_early = concat_imgs(list_early)
        mean_event_img_early = mean_img(event_img_early)
        nib.save(mean_event_img_early, os.path.join(datapath,"sub-"+str(sub),"sub-"+out_early+".nii.gz"))

        out_late = str(sub) + "_" + con + "_late_mean"
        event_img_late = concat_imgs(list_late)
        mean_event_img_late = mean_img(event_img_late)
        nib.save(mean_event_img_late, os.path.join(datapath,"sub-"+str(sub),"sub-"+out_late+".nii.gz"))
```

### Code block 5

```python
datapath = '<PROJECT>/derivatives/fsl/zstats_new/'
subjects = private_list
#subjects = private_list
for sub in subjects:
    event = glob.glob(datapath+'sub-'+str(sub)+'/*'+"_zstat1"+'*')
    feedback_40 = []
    feedback_30 = []
    feedback_20 = []
    feedback_10 = []

    for e in event:
        trial = e.split("_")[4]
        trial_number = trial.split("-")[1]
        choice = e.split("_")[7]
        feedback = e.split("_")[9]

        #Deck 1: D (40%), K (30%), X (20%), Z (10%).
        #Deck 2: D (30%), K (20%), X (10%), Z (40%).
        #Deck 3: D (20%), K (10%), X (40%), Z (30%).

        if choice == '1' and feedback == "D":
            feedback_40.append(e)
        elif choice == '1' and feedback == "K":
            feedback_30.append(e)
        elif choice == '1' and feedback == "X":
            feedback_20.append(e)
        elif choice == '1' and feedback == "Z":
            feedback_10.append(e)
        elif choice == '2' and feedback == "D":
            feedback_30.append(e)
        elif choice == '2' and feedback == "K":
            feedback_20.append(e)
        elif choice == '2' and feedback == "X":
            feedback_10.append(e)
        elif choice == '2' and feedback == "Z":
            feedback_40.append(e)
        elif choice == '3' and feedback == "D":
            feedback_20.append(e)
        elif choice == '3' and feedback == "K":
            feedback_10.append(e)
        elif choice == '3' and feedback == "X":
            feedback_40.append(e)
        elif choice == '3' and feedback == "Z":
            feedback_30.append(e)

    feedback_inf = [feedback_10,feedback_20,feedback_30,feedback_40]
    con_inf = ["feedback_10","feedback_20","feedback_30","feedback_40"]
    i = 0
    for fb in feedback_inf:
            out_inf = str(sub) + "_" + con_inf[i] + "_mean"
            event_img_inf = concat_imgs(fb)
            mean_event_img_inf = mean_img(event_img_inf)
            nib.save(mean_event_img_inf, os.path.join(datapath,"sub-"+str(sub),"sub-"+out_inf+".nii.gz"))
            i = i + 1
```

### Code block 6

```python
datapath = '<PROJECT>/derivatives/fsl/zstats_new/'
subjects = private_list
#subjects = private_list
for sub in subjects:
    event = glob.glob(datapath+'sub-'+str(sub)+'/*'+"_zstat1"+'*')
    feedback_40_early = []
    feedback_30_early = []
    feedback_20_early = []
    feedback_10_early = []
    feedback_40_late = []
    feedback_30_late = []
    feedback_20_late = []
    feedback_10_late = []

    for e in event:
        trial = e.split("_")[4]
        trial_number = trial.split("-")[1]
        choice = e.split("_")[7]
        feedback = e.split("_")[9]

        #Deck 1: D (40%), K (30%), X (20%), Z (10%).
        #Deck 2: D (30%), K (20%), X (10%), Z (40%).
        #Deck 3: D (20%), K (10%), X (40%), Z (30%).

        if choice == '1' and feedback == "D" and int(trial_number) <= 20:
            feedback_40_early.append(e)
        elif choice == '1' and feedback == "K" and int(trial_number) <= 20:
            feedback_30_early.append(e)
        elif choice == '1' and feedback == "X" and int(trial_number) <= 20:
            feedback_20_early.append(e)
        elif choice == '1' and feedback == "Z" and int(trial_number) <= 20:
            feedback_10_early.append(e)
        elif choice == '2' and feedback == "D" and int(trial_number) <= 20:
            feedback_30_early.append(e)
        elif choice == '2' and feedback == "K" and int(trial_number) <= 20:
            feedback_20_early.append(e)
        elif choice == '2' and feedback == "X" and int(trial_number) <= 20:
            feedback_10_early.append(e)
        elif choice == '2' and feedback == "Z" and int(trial_number) <= 20:
            feedback_40_early.append(e)
        elif choice == '3' and feedback == "D" and int(trial_number) <= 20:
            feedback_20_early.append(e)
        elif choice == '3' and feedback == "K" and int(trial_number) <= 20:
            feedback_10_early.append(e)
        elif choice == '3' and feedback == "X" and int(trial_number) <= 20:
            feedback_40_early.append(e)
        elif choice == '3' and feedback == "Z" and int(trial_number) <= 20:
            feedback_30_early.append(e)
        if choice == '1' and feedback == "D" and int(trial_number) > 20:
            feedback_40_late.append(e)
        elif choice == '1' and feedback == "K" and int(trial_number) > 20:
            feedback_30_late.append(e)
        elif choice == '1' and feedback == "X" and int(trial_number) > 20:
            feedback_20_late.append(e)
        elif choice == '1' and feedback == "Z" and int(trial_number) > 20:
            feedback_10_late.append(e)
        elif choice == '2' and feedback == "D" and int(trial_number) > 20:
            feedback_30_late.append(e)
        elif choice == '2' and feedback == "K" and int(trial_number) > 20:
            feedback_20_late.append(e)
        elif choice == '2' and feedback == "X" and int(trial_number) > 20:
            feedback_10_late.append(e)
        elif choice == '2' and feedback == "Z" and int(trial_number) > 20:
            feedback_40_late.append(e)
        elif choice == '3' and feedback == "D" and int(trial_number) > 20:
            feedback_20_late.append(e)
        elif choice == '3' and feedback == "K" and int(trial_number) > 20:
            feedback_10_late.append(e)
        elif choice == '3' and feedback == "X" and int(trial_number) > 20:
            feedback_40_late.append(e)
        elif choice == '3' and feedback == "Z" and int(trial_number) > 20:
            feedback_30_late.append(e)

    feedback_inf_early = [feedback_10_early,feedback_20_early,feedback_30_early,feedback_40_early]
    feedback_inf_late = [feedback_10_late,feedback_20_late,feedback_30_late,feedback_40_late]
    con_inf = ["feedback_10","feedback_20","feedback_30","feedback_40"]
    i1 = 0
    i2 = 0
    for fb1 in feedback_inf_early:
            out_inf_early = str(sub) + "_" + con_inf[i1] + "_early_mean"
            event_img_inf_early = concat_imgs(fb1)
            mean_event_img_inf_early = mean_img(event_img_inf_early)
            nib.save(mean_event_img_inf_early, os.path.join(datapath,"sub-"+str(sub),"sub-"+out_inf_early+".nii.gz"))
            i1 = i1 + 1
    for fb2 in feedback_inf_late:
            out_inf_late = str(sub) + "_" + con_inf[i2] + "_late_mean"
            event_img_inf_late = concat_imgs(fb2)
            mean_event_img_inf_late = mean_img(event_img_inf_late)
            nib.save(mean_event_img_inf_late, os.path.join(datapath,"sub-"+str(sub),"sub-"+out_inf_late+".nii.gz"))
            i2 = i2 + 1
```

### Code block 7

```python
datapath = '<PROJECT>/derivatives/fsl/zstats_new/'
subjects = private_list
#subjects = private_list
condition = ["feedback_1","feedback_2","feedback_3","feedback_4","feedback_D","feedback_K","feedback_X","feedback_Z"]
for sub in subjects:
    for con in condition:
        list_run1 = []
        list_run2 = []
        event = glob.glob(datapath+'sub-'+str(sub)+'/*'+con+"_zstat1"+'*')
        for e in event:
            run = e.split("_")[3]
            run_number = run.split("-")[1]
            if run_number == "01":
                list_run1.append(e)
            else:
                list_run2.append(e)

        out_run1 = str(sub) + "_" + con + "_run1_mean"
        event_img_run1 = concat_imgs(list_run1)
        mean_event_img_run1 = mean_img(event_img_run1)
        nib.save(mean_event_img_run1, os.path.join(datapath,"sub-"+str(sub),"sub-"+out_run1+".nii.gz"))

        out_run2 = str(sub) + "_" + con + "_run2_mean"
        event_img_run2 = concat_imgs(list_run2)
        mean_event_img_run2 = mean_img(event_img_run2)
        nib.save(mean_event_img_run2, os.path.join(datapath,"sub-"+str(sub),"sub-"+out_run2+".nii.gz"))
```
