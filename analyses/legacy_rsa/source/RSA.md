# Archived source: RSA

Historical study code, not an executable workflow. See [provenance and redactions](../README.md).

## RSA.ipynb

### Code block 1

```python
%matplotlib inline
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from nltools.data import Brain_Data, Adjacency
from nltools.mask import expand_mask, roi_to_brain
from nltools.stats import fdr, threshold, fisher_r_to_z, one_sample_permutation
from sklearn.metrics import pairwise_distances
from nilearn.plotting import plot_glass_brain, plot_stat_map, view_img_on_surf, view_img
from nilearn.image import concat_imgs
from nilearn.image import load_img
from nilearn.image import resample_to_img
```

### Code block 2

```python
#datapath = '<PROJECT>/derivatives/fsl/_model1/'
#datapath = '<PROJECT>/derivatives/fsl/beta_model1/'
subjects = private_list
#condition = ["feedback_1","feedback_2","feedback_3","feedback_4","feedback_D","feedback_K","feedback_X","feedback_Z"]
```

### Code block 3

```python
# M1
condition = ["feedback_1","feedback_2","feedback_3","feedback_4","feedback_D","feedback_K","feedback_X","feedback_Z"]
M1 = np.zeros((len(condition),len(condition)))
M1[np.diag_indices(len(condition))] = 1
M1[0,1] = 1
M1[0,2] = 1
M1[0,3] = 1
M1[1,2] = 1
M1[1,3] = 1
M1[2,3] = 1
M1 = Adjacency(M1, matrix_type = 'distance', labels = condition)
M1.plot()
```

### Code block 4

```python
# M2
M2 = np.zeros((len(condition),len(condition)))
M2[np.diag_indices(len(condition))] = 1
M2[4,5] = 1
M2[4,6] = 1
M2[4,7] = 1
M2[5,6] = 1
M2[5,7] = 1
M2[6,7] = 1
M2 = Adjacency(M2, matrix_type = 'distance', labels = condition)
M2.plot()
```

### Code block 5

```python
# M3
M3 = np.zeros((len(condition),len(condition)))
M3[np.diag_indices(len(condition))] = 1
M3[4,5] = 1
M3[4,6] = 1
M3[4,7] = 1
M3[5,6] = 1
M3[5,7] = 1
M3[6,7] = 1
M3[0,1] = 1
M3[0,2] = 1
M3[0,3] = 1
M3[1,2] = 1
M3[1,3] = 1
M3[2,3] = 1
M3 = Adjacency(M3, matrix_type = 'distance', labels = condition)
M3.plot()
```

### Code block 6

```python
mask_path1 = '<PROJECT>/masks/a_hpc.nii.gz'
template = load_img('<PROJECT>/masks/bg_image.nii')
resampled_roi1 = resample_to_img(mask_path1,template)
print(resampled_roi1.shape)
mask1 = Brain_Data(resampled_roi1)
mask1 = mask1.threshold(upper = 0.95, binarize=True, coerce_nan=True)
mask1.plot()
plot_glass_brain(mask1.to_nifti())
```

### Code block 7

```python
mask_path2 = '<PROJECT>/masks/p_hpc.nii.gz'
template = load_img('<PROJECT>/masks/bg_image.nii')
resampled_roi2 = resample_to_img(mask_path2,template)
mask2 = Brain_Data(resampled_roi2)
mask2 = mask2.threshold(upper = 0.95, binarize=True, coerce_nan=True)
mask2.plot()
plot_glass_brain(mask2.to_nifti())
```

### Code block 8

```python
mask_path3 = '<PROJECT>/masks/executive_7sub.nii.gz'
template = load_img('<PROJECT>/masks/bg_image.nii')
resampled_roi3 = resample_to_img(mask_path3,template)
mask3 = Brain_Data(resampled_roi3)
mask3 = mask3.threshold(upper = 0.95, binarize=True, coerce_nan=True)
mask3.plot()
plot_glass_brain(mask3.to_nifti())
```

### Code block 9

```python
mask_path4 = '<PROJECT>/masks/limbic_7sub.nii.gz'
template = load_img('<PROJECT>/masks/bg_image.nii')
resampled_roi4 = resample_to_img(mask_path4,template)
mask4 = Brain_Data(resampled_roi4)
mask4 = mask4.threshold(upper = 0.95, binarize=True, coerce_nan=True)
mask4.plot()
plot_glass_brain(mask4.to_nifti())
```

### Code block 10

```python
mask_path5 = '<PROJECT>/masks/intraCalcarine.nii.gz'
template = load_img('<PROJECT>/masks/bg_image.nii')
resampled_roi5 = resample_to_img(mask_path5,template)
mask5 = Brain_Data(resampled_roi5)
mask5 = mask5.threshold(upper = 0.95, binarize=True, coerce_nan=True)
mask5.plot()
plot_glass_brain(mask5.to_nifti())
```

### Code block 11

```python
mask_path6 = '<PROJECT>/masks/mask.nii.gz'
template = load_img('<PROJECT>/masks/bg_image.nii')
resampled_roi6 = resample_to_img(mask_path6,template)
mask6 = Brain_Data(resampled_roi6)
mask6 = mask6.threshold(upper = 0.95, binarize=True, coerce_nan=True)
mask6.plot()
plot_glass_brain(mask6.to_nifti())
```

### Code block 12

```python
mask = Brain_Data('http://neurovault.org/media/images/2099/Neurosynth%20Parcellation_0.nii.gz')
mask_x = expand_mask(mask)
mask.plot()
```

### Code block 13

```python
#parcellation
subjects = private_list
datapath = '<PROJECT>/derivatives/fsl/zstats_new/'

all_sub_similarity = {}; all_sub_motor_rsa = {};
for sub in subjects:
    file_list = [os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_1_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_2_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_3_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_4_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_D_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_K_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_X_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_Z_mean.nii.gz")]
    condition = ["feedback_1","feedback_2","feedback_3","feedback_4","feedback_D","feedback_K","feedback_X","feedback_Z"]
    beta = Brain_Data(file_list)

    sub_pattern = []; motor_sim_r = [];
    for m in mask_x:
        sub_pattern_similarity = 1 - beta.apply_mask(m).distance(metric='correlation')
        sub_pattern_similarity.labels = condition
        s = sub_pattern_similarity.similarity(H1Striatum, metric='spearman', n_permute=0)
        sub_pattern.append(sub_pattern_similarity)
        motor_sim_r.append(s['correlation'])

    all_sub_similarity[sub] = sub_pattern
    all_sub_motor_rsa[sub] = motor_sim_r
all_sub_motor_rsa = pd.DataFrame(all_sub_motor_rsa).T
```

### Code block 14

```python
rsa_stats = []
for i in all_sub_motor_rsa:
    rsa_stats.append(one_sample_permutation(fisher_r_to_z(all_sub_motor_rsa[i])))
```

### Code block 15

```python
fdr_p = fdr(np.array([x['p'] for x in rsa_stats]), q=0.05)
print(fdr_p)

rsa_motor_r = Brain_Data([x*y['mean'] for x,y in zip(mask_x, rsa_stats)]).sum()
rsa_motor_p = Brain_Data([x*y['p'] for x,y in zip(mask_x, rsa_stats)]).sum()

thresholded = threshold(rsa_motor_r, rsa_motor_p, thr=fdr_p)

plot_glass_brain(thresholded.to_nifti(), cmap='coolwarm')
```

### Code block 16

```python
view_img(thresholded.to_nifti())
```

### Code block 17

```python
# single trial estimates zstat1
# early vs. late
datapath = '<PROJECT>/derivatives/fsl/zstats_new/'
for m in [mask1,mask2,mask3,mask4,mask5]:
    feedback_pattern = []
    for sub in subjects:
        # create a list of beta maps per condition
        #file_list = glob.glob(os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback*"))
        file_list1 = [os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_1_early_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_2_early_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_3_early_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_4_early_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_10_early_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_20_early_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_30_early_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_40_early_mean.nii.gz"),
                      os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_1_late_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_2_late_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_3_late_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_4_late_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_10_late_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_20_late_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_30_late_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_40_late_mean.nii.gz")]
        #file_list = [x for x in file_list]
        #file_list.sort()
        # put all the beta maps into a Brain_Data object
        beta = Brain_Data(file_list1)

        # compute pairwise correlation between each betamap's masked area
        sub_pattern_similarity = 1- beta.apply_mask(m).distance(metric = 'correlation')
        sub_pattern_similarity.labels = ["feedback_1_early","feedback_2_early","feedback_3_early","feedback_4_early","feedback_10%_early","feedback_20%_early","feedback_30%_early","feedback_40%_early","feedback_1_late","feedback_2_late","feedback_3_late","feedback_4_late","feedback_10%_late","feedback_20%_late","feedback_30%_late","feedback_40%_late"]
        #sub_pattern_similarity.plot()
        feedback_pattern.append(sub_pattern_similarity)

    feedback_avg = Adjacency(feedback_pattern).mean(axis = 0)
    feedback_avg.labels = ["feedback_1_early","feedback_2_early","feedback_3_early","feedback_4_early","feedback_10%_early","feedback_20%_early","feedback_30%_early","feedback_40%_early","feedback_1_late","feedback_2_late","feedback_3_late","feedback_4_late","feedback_10%_late","feedback_20%_late","feedback_30%_late","feedback_40%_late"]
    #print(feedback_avg.squareform())
    feedback_avg.plot()

    #correlate two matrices
    # cross_task = feedback_avg.similarity(H1Striatum, metric = 'spearman', n_permute = 0)
    # cross_task_r = cross_task['correlation']
    # print(cross_task_r)
```

### Code block 18

```python
# datapath = '<PROJECT>/derivatives/fsl/zstats_new/'
# for m in [mask1,mask2,mask3,mask4,mask5]:
#     feedback_pattern = []
#     for sub in subjects:
#         # create a list of beta maps per condition
#         #file_list = glob.glob(os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback*"))
#         file_list2 = [os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_1_early_mean.nii.gz"),
#                      os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_2_early_mean.nii.gz"),
#                      os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_3_early_mean.nii.gz"),
#                      os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_4_early_mean.nii.gz"),
#                      os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_10_early_mean.nii.gz"),
#                      os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_20_early_mean.nii.gz"),
#                      os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_30_early_mean.nii.gz"),
#                      os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_40_early_mean.nii.gz")]
#         #file_list = [x for x in file_list]
#         #file_list.sort()
#         # put all the beta maps into a Brain_Data object
#         beta = Brain_Data(file_list2)

#         # compute pairwise correlation between each betamap's masked area
#         sub_pattern_similarity = 1- beta.apply_mask(m).distance(metric = 'correlation')
#         sub_pattern_similarity.labels = ["feedback_1_early","feedback_2_early","feedback_3_early","feedback_4_early","feedback_10%_early","feedback_20%_early","feedback_30%_early","feedback_40%_early"]
#         #sub_pattern_similarity.plot()
#         feedback_pattern.append(sub_pattern_similarity)

#     feedback_avg = Adjacency(feedback_pattern).mean(axis = 0)
#     feedback_avg.labels = ["feedback_1_early","feedback_2_early","feedback_3_early","feedback_4_early","feedback_10%_early","feedback_20%_early","feedback_30%_early","feedback_40%_early"]
#     #print(feedback_avg.squareform())
#     feedback_avg.plot()

#     #correlate two matrices
#     # cross_task = feedback_avg.similarity(H1Striatum, metric = 'spearman', n_permute = 0)
#     # cross_task_r = cross_task['correlation']
#     # print(cross_task_r)
```

### Code block 19

```python
# single trial estimates zstats
# 1,2,3,4,D,K,X,Z
datapath = '<PROJECT>/derivatives/fsl/zstats_new/'
for m in [mask1,mask2,mask3,mask4,mask5]:
    feedback_pattern = []
    for sub in subjects:
        # create a list of beta maps per condition
        #file_list = glob.glob(os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback*"))
        file_list3 = [os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_1_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_2_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_3_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_4_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_D_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_K_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_X_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_Z_mean.nii.gz")]
        #file_list = [x for x in file_list]
        #file_list.sort()
        # put all the beta maps into a Brain_Data object
        beta = Brain_Data(file_list3)

        # compute pairwise correlation between each betamap's masked area
        sub_pattern_similarity = 1- beta.apply_mask(m).distance(metric = 'correlation')
        sub_pattern_similarity.labels = ["feedback_1","feedback_2","feedback_3","feedback_4","feedback_D","feedback_K","feedback_X","feedback_Z"]
        #sub_pattern_similarity.plot()
        feedback_pattern.append(sub_pattern_similarity)

    feedback_avg = Adjacency(feedback_pattern).mean(axis = 0)
    feedback_avg.labels = condition
    #print(feedback_avg.squareform())
    feedback_avg.plot()

    #correlate two matrices
    # cross_task = feedback_avg.similarity(H1Striatum, metric = 'spearman', n_permute = 0)
    # cross_task_r = cross_task['correlation']
    # print(cross_task_r)
```

### Code block 20

```python
# single trial estimates zstat1
# 1,2,3,4,D,K,X,Z split by runs
datapath = '<PROJECT>/derivatives/fsl/zstats_new/'
for m in [mask1,mask2,mask3,mask4,mask5]:
    feedback_pattern = []
    for sub in subjects:
        # create a list of beta maps per condition
        #file_list = glob.glob(os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback*"))
        file_list4 = [os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_1_run1_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_2_run1_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_3_run1_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_4_run1_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_D_run1_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_K_run1_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_X_run1_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_Z_run1_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_1_run2_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_2_run2_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_3_run2_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_4_run2_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_D_run2_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_K_run2_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_X_run2_mean.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback_Z_run2_mean.nii.gz")]

        # put all the beta maps into a Brain_Data object
        beta = Brain_Data(file_list4)

        # compute pairwise correlation between each betamap's masked area
        sub_pattern_similarity = 1- beta.apply_mask(m).distance(metric = 'correlation')
        sub_pattern_similarity.labels = ["feedback_1_run1","feedback_2_run1","feedback_3_run1","feedback_4_run1","feedback_D_run1","feedback_K_run1","feedback_X_run1","feedback_Z_run1","feedback_1_run2","feedback_2_run2","feedback_3_run2","feedback_4_run2","feedback_D_run2","feedback_K_run2","feedback_X_run2","feedback_Z_run2"]
        #sub_pattern_similarity.plot()
        feedback_pattern.append(sub_pattern_similarity)


    feedback_avg = Adjacency(feedback_pattern).mean(axis = 0)
    feedback_avg.labels = ["feedback_1_run1","feedback_2_run1","feedback_3_run1","feedback_4_run1","feedback_D_run1","feedback_K_run1","feedback_X_run1","feedback_Z_run1","feedback_1_run2","feedback_2_run2","feedback_3_run2","feedback_4_run2","feedback_D_run2","feedback_K_run2","feedback_X_run2","feedback_Z_run2"]
    #print(feedback_avg.squareform())
    feedback_avg.plot()

    #correlate two matrices
    # cross_task = feedback_avg.similarity(H1Striatum, metric = 'spearman', n_permute = 0)
    # cross_task_r = cross_task['correlation']
    # print(cross_task_r)
```

### Code block 21

```python
# model1 zstat1
# 1,2,3,4,D,K,X,Z split by runs
datapath = '<PROJECT>/derivatives/fsl/zstats_model1/'
# Using model1 data
for m in [mask1,mask2,mask3,mask4,mask5,mask6]:
    feedback_pattern = []
    for sub in subjects:
        # create a list of beta maps per condition
        #file_list = glob.glob(os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback*"))
        file_list5 = glob.glob(datapath+'sub-'+str(sub)+'/*')
        file_list5 = [x for x in file_list5]
        file_list5.sort()

        # put all the beta maps into a Brain_Data object
        beta = Brain_Data(file_list5)

        # compute pairwise correlation between each betamap's masked area
        sub_pattern_similarity = 1- beta.apply_mask(m).distance(metric = 'correlation')
        sub_pattern_similarity.labels = ["feedback_1_run1","feedback_2_run1","feedback_3_run1","feedback_4_run1","feedback_1_run2","feedback_2_run2","feedback_3_run2","feedback_4_run2","feedback_D_run1","feedback_K_run1","feedback_X_run1","feedback_Z_run1","feedback_D_run2","feedback_K_run2","feedback_X_run2","feedback_Z_run2"]
        #sub_pattern_similarity.plot()
        feedback_pattern.append(sub_pattern_similarity)


    feedback_avg = Adjacency(feedback_pattern).mean(axis = 0)
    feedback_avg.labels =["feedback_1_run1","feedback_2_run1","feedback_3_run1","feedback_4_run1","feedback_1_run2","feedback_2_run2","feedback_3_run2","feedback_4_run2","feedback_D_run1","feedback_K_run1","feedback_X_run1","feedback_Z_run1","feedback_D_run2","feedback_K_run2","feedback_X_run2","feedback_Z_run2"]
    #print(feedback_avg.squareform())
    feedback_avg.plot()

    #correlate two matrices
    # cross_task = feedback_avg.similarity(H1Striatum, metric = 'spearman', n_permute = 0)
    # cross_task_r = cross_task['correlation']
    # print(cross_task_r)
```

### Code block 22

```python
# model1 - cope1
# 1,2,3,4,D,K,X,Z split by runs
datapath = '<PROJECT>/derivatives/fsl/beta_model1/'
for m in [mask1,mask2,mask3,mask4,mask5,mask6]:
    feedback_pattern = []
    for sub in subjects:
        # create a list of beta maps per condition
        file_list7 = glob.glob(datapath+'sub-'+str(sub)+'/*')
        file_list7 = [x for x in file_list7]
        file_list7.sort()

        # put all the beta maps into a Brain_Data object
        beta = Brain_Data(file_list7)

        # compute pairwise correlation between each betamap's masked area
        sub_pattern_similarity = 1- beta.apply_mask(m).distance(metric = 'correlation')
        sub_pattern_similarity.labels = ["feedback_1_run1","feedback_2_run1","feedback_3_run1","feedback_4_run1","feedback_1_run2","feedback_2_run2","feedback_3_run2","feedback_4_run2","feedback_D_run1","feedback_K_run1","feedback_X_run1","feedback_Z_run1","feedback_D_run2","feedback_K_run2","feedback_X_run2","feedback_Z_run2"]
        #sub_pattern_similarity.plot()
        feedback_pattern.append(sub_pattern_similarity)


    feedback_avg = Adjacency(feedback_pattern).mean(axis = 0)
    feedback_avg.labels =["feedback_1_run1","feedback_2_run1","feedback_3_run1","feedback_4_run1","feedback_1_run2","feedback_2_run2","feedback_3_run2","feedback_4_run2","feedback_D_run1","feedback_K_run1","feedback_X_run1","feedback_Z_run1","feedback_D_run2","feedback_K_run2","feedback_X_run2","feedback_Z_run2"]
    #print(feedback_avg.squareform())
    feedback_avg.plot()

    #correlate two matrices
    # cross_task = feedback_avg.similarity(H1Striatum, metric = 'spearman', n_permute = 0)
    # cross_task_r = cross_task['correlation']
    # print(cross_task_r)
```

### Code block 23

```python
# model1 - varcope1
# 1,2,3,4,D,K,X,Z split by runs
datapath = '<PROJECT>/derivatives/fsl/varcope_model1/'
for m in [mask1,mask2,mask3,mask4,mask5,mask6]:
    feedback_pattern = []
    for sub in subjects:
        # create a list of beta maps per condition
        file_list8 = glob.glob(datapath+'sub-'+str(sub)+'/*')
        file_list8 = [x for x in file_list8]
        file_list8.sort()

        # put all the beta maps into a Brain_Data object
        beta = Brain_Data(file_list8)

        # compute pairwise correlation between each betamap's masked area
        sub_pattern_similarity = 1- beta.apply_mask(m).distance(metric = 'correlation')
        sub_pattern_similarity.labels = ["feedback_1_run1","feedback_2_run1","feedback_3_run1","feedback_4_run1","feedback_1_run2","feedback_2_run2","feedback_3_run2","feedback_4_run2","feedback_D_run1","feedback_K_run1","feedback_X_run1","feedback_Z_run1","feedback_D_run2","feedback_K_run2","feedback_X_run2","feedback_Z_run2"]
        #sub_pattern_similarity.plot()
        feedback_pattern.append(sub_pattern_similarity)


    feedback_avg = Adjacency(feedback_pattern).mean(axis = 0)
    feedback_avg.labels =["feedback_1_run1","feedback_2_run1","feedback_3_run1","feedback_4_run1","feedback_1_run2","feedback_2_run2","feedback_3_run2","feedback_4_run2","feedback_D_run1","feedback_K_run1","feedback_X_run1","feedback_Z_run1","feedback_D_run2","feedback_K_run2","feedback_X_run2","feedback_Z_run2"]
    #print(feedback_avg.squareform())
    feedback_avg.plot()

    #correlate two matrices
    # cross_task = feedback_avg.similarity(H1Striatum, metric = 'spearman', n_permute = 0)
    # cross_task_r = cross_task['correlation']
    # print(cross_task_r)
```

### Code block 24

```python
# look at only trial1 for the 8 feedback types
for m in [mask1,mask2,mask3,mask4,mask5]:
    sub_test = private_example

    # create a list of beta maps per condition
    #file_list = glob.glob(os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback*"))
    file_list = glob.glob(os.path.join(datapath,"sub-"+str(sub_test),"*trial-01*"))
    file_list = [x for x in file_list]
    file_list.sort()
    # put all the beta maps into a Brain_Data object
    beta = Brain_Data(file_list)

    # compute pairwise correlation between each betamap's masked area
    sub_pattern_similarity1 = 1- beta.apply_mask(m,resample_mask_to_brain = True).distance(metric = 'correlation')
    #print(sub_pattern_similarity3.squareform())
    sub_pattern_similarity1.labels = ['run-01_aff','run-02_aff','run-01_inf','run-02_inf']
    sub_pattern_similarity1.plot()
```

### Code block 25

```python
with open('<PROJECT>/derivatives/fsl/zstats/sub-<label>/run-01-aff_corrs.txt', 'r') as f:
    data = f.readlines()
```

### Code block 26

```python
a = np.zeros((39,39))
```

### Code block 27

```python
for row in data:
    i, j, d = row.split()
    a[int(i)-1, int(j)-1] = float(d)
```

### Code block 28

```python
plt.figure(figsize=(10,8))
sns.heatmap(a)
plt.show()
```

### Code block 29

```python
# objective probability
datapath = '<PROJECT>/derivatives/fsl/'
# Using model1 data
for m in [mask1,mask2,mask3,mask4,mask5,mask6]:
    feedback_pattern = []
    for sub in subjects:
        # create a list of beta maps per condition
        #file_list = glob.glob(os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback*"))
        file_list9 = [os.path.join(datapath,"sub-"+str(sub),"L2_task-aff_model-01.gfeat","cope1.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-aff_model-01.gfeat","cope2.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-aff_model-01.gfeat","cope3.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-aff_model-01.gfeat","cope4.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03.gfeat","cope1.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03.gfeat","cope2.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03.gfeat","cope3.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03.gfeat","cope4.feat","stats","zstat1.nii.gz")]


        # put all the beta maps into a Brain_Data object
        beta = Brain_Data(file_list9)

        # compute pairwise correlation between each betamap's masked area
        sub_pattern_similarity = 1- beta.apply_mask(m).distance(metric = 'correlation')
        sub_pattern_similarity.labels = ["aff_1","aff_2","aff_3","aff_4","inf_1","inf_2","inf_3","inf_4"]
        #sub_pattern_similarity.plot()
        feedback_pattern.append(sub_pattern_similarity)


    feedback_avg = Adjacency(feedback_pattern).mean(axis = 0)
    feedback_avg.labels =["aff_1","aff_2","aff_3","aff_4","inf_1","inf_2","inf_3","inf_4"]
#     print(feedback_avg.squareform())
#     feedback_avg.plot()

    #correlate two matrices
    cross_task = feedback_avg.similarity(M1, metric = 'spearman', n_permute = 0)
    cross_task_r = cross_task['correlation']
    print(cross_task_r)

    cross_task = feedback_avg.similarity(M2, metric = 'spearman', n_permute = 0)
    cross_task_r = cross_task['correlation']
    print(cross_task_r)

    cross_task = feedback_avg.similarity(M3, metric = 'spearman', n_permute = 0)
    cross_task_r = cross_task['correlation']
    print(cross_task_r)
```

### Code block 30

```python
# subjective probability
datapath = '<PROJECT>/derivatives/fsl/'

for m in [mask1,mask2,mask3,mask4]:
    print(m)
    feedback_pattern = []
    for sub in subjects:
        # create a list of beta maps per condition
        #file_list = glob.glob(os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback*"))
        file_list9 = [os.path.join(datapath,"sub-"+str(sub),"L2_task-aff_model-01.gfeat","cope1.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-aff_model-01.gfeat","cope2.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-aff_model-01.gfeat","cope3.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-aff_model-01.gfeat","cope4.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03_subj.gfeat","cope1.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03_subj.gfeat","cope2.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03_subj.gfeat","cope3.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03_subj.gfeat","cope4.feat","stats","zstat1.nii.gz")]


        # put all the beta maps into a Brain_Data object
        beta = Brain_Data(file_list9)

        # compute pairwise correlation between each betamap's masked area
        sub_pattern_similarity = 1- beta.apply_mask(m).distance(metric = 'correlation')
        sub_pattern_similarity.labels = ["aff_1","aff_2","aff_3","aff_4","inf_1","inf_2","inf_3","inf_4"]
        #sub_pattern_similarity.plot()
        feedback_pattern.append(sub_pattern_similarity)



    feedback_avg = Adjacency(feedback_pattern).mean(axis = 0)
    feedback_avg.labels =["aff_1","aff_2","aff_3","aff_4","inf_1","inf_2","inf_3","inf_4"]
    #print(feedback_avg.squareform())
#     feedback_avg.plot()
    p1 = feedback_pattern[2].plot()


    #correlate two matrices
    cross_task1 = feedback_avg.similarity(M1, metric = 'spearman', n_permute = 0,ignore_diagonal=True)
    cross_task_r1 = cross_task1['correlation']
    print(cross_task_r1)

    cross_task2 = feedback_avg.similarity(M2, metric = 'spearman', n_permute = 0, ignore_diagonal=True)
    cross_task_r2 = cross_task2['correlation']
    print(cross_task_r2)

    cross_task3 = feedback_avg.similarity(M3, metric = 'spearman', n_permute = 0, ignore_diagonal=True)
    cross_task_r3 = cross_task3['correlation']
    print(cross_task_r3)
```

### Code block 31

```python
# objective probability vs. subjective probability
datapath = '<PROJECT>/derivatives/fsl/'
# Using model1 data
for m in [mask1,mask2,mask3,mask4,mask5,mask6]:
    feedback_pattern = []
    for sub in subjects:
        # create a list of beta maps per condition
        #file_list = glob.glob(os.path.join(datapath,"sub-"+str(sub),"sub-"+str(sub)+"_feedback*"))
        file_list9 = [os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03_subj.gfeat","cope1.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03_subj.gfeat","cope2.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03_subj.gfeat","cope3.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03_subj.gfeat","cope4.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03.gfeat","cope1.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03.gfeat","cope2.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03.gfeat","cope3.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03.gfeat","cope4.feat","stats","zstat1.nii.gz")]


        # put all the beta maps into a Brain_Data object
        beta = Brain_Data(file_list9)

        # compute pairwise correlation between each betamap's masked area
        sub_pattern_similarity = 1- beta.apply_mask(m).distance(metric = 'correlation')
        sub_pattern_similarity.labels = ["inf_1_subj","inf_2_subj","inf_3_subj","inf_4_subj","inf_1_obj","inf_2_obj","inf_3_obj","inf_4_obj"]
        #sub_pattern_similarity.plot()
        feedback_pattern.append(sub_pattern_similarity)


    feedback_avg = Adjacency(feedback_pattern).mean(axis = 0)
    feedback_avg.labels =["inf_1_subj","inf_2_subj","inf_3_subj","inf_4_subj","inf_1_obj","inf_2_obj","inf_3_obj","inf_4_obj"]
    #print(feedback_avg.squareform())
    feedback_avg.plot()

    #correlate two matrices
    # cross_task = feedback_avg.similarity(H1Striatum, metric = 'spearman', n_permute = 0)
    # cross_task_r = cross_task['correlation']
    # print(cross_task_r)
```
