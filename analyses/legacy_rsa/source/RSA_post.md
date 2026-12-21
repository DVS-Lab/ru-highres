# Archived source: RSA post

Historical study code, not an executable workflow. See [provenance and redactions](../README.md).

## RSA_post.ipynb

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
subjects = private_list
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
from nltools.stats import one_sample_permutation

datapath = '<PROJECT>/derivatives/fsl/'

all_sub_similarity = {}; rsa_subject_correlations1 = {}; rsa_subject_correlations2 = {}; rsa_subject_correlations3 = {}
for i,m in enumerate([mask4]):

    sub_pattern = {}; subject_mask_correlations1 = {}; subject_mask_correlations2 = {};subject_mask_correlations3 = {};
    for sub in subjects:
        # create a list of beta maps per condition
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
        sub_pattern[sub] = sub_pattern_similarity

        #correlate two matrices - Use M3 based on cells defined above.
        subject_mask_correlations1[sub] = sub_pattern_similarity.similarity(M1, metric = 'spearman', n_permute = 0,ignore_diagonal=True)['correlation']
        subject_mask_correlations2[sub] = sub_pattern_similarity.similarity(M2, metric = 'spearman', n_permute = 0,ignore_diagonal=True)['correlation']
        subject_mask_correlations3[sub] = sub_pattern_similarity.similarity(M3, metric = 'spearman', n_permute = 0,ignore_diagonal=True)['correlation']

    all_sub_similarity = sub_pattern
    rsa_subject_correlations1 = subject_mask_correlations1
    rsa_subject_correlations2 = subject_mask_correlations2
    rsa_subject_correlations3 = subject_mask_correlations3

    rsa_subject_correlations1 = pd.DataFrame([rsa_subject_correlations1]).T
    rsa_subject_correlations2 = pd.DataFrame([rsa_subject_correlations2]).T
    rsa_subject_correlations3 = pd.DataFrame([rsa_subject_correlations3]).T
```

### Code block 11

```python
rsa_stats = []
rsa_stats.append(one_sample_permutation(rsa_subject_correlations1))
rsa_stats.append(one_sample_permutation(rsa_subject_correlations2))
rsa_stats.append(one_sample_permutation(rsa_subject_correlations3))
rsa_stats
```

### Code block 12

```python
rsa_df = pd.DataFrame(np.column_stack((rsa_subject_correlations1, rsa_subject_correlations2,
                       rsa_subject_correlations3)), columns=['model1', 'model2', 'model3'])
rsa_df_melt = rsa_df.melt(var_name='models', value_name='corr')

sns.violinplot(x='models', y='corr', data=rsa_df_melt)
```

### Code block 13

```python
all_sub_similarity_adj = []
for sub in all_sub_similarity.keys():
    all_sub_similarity_adj.append(all_sub_similarity[sub].data)

all_sub_similarity_adj = np.asarray(all_sub_similarity_adj)
all_sub_similarity_adj
```

### Code block 14

```python
all_sub_similarity_mean = np.mean(all_sub_similarity_adj, axis=0)
all_sub_similarity_mean
```

### Code block 15

```python
# all_sub_similarity_mean_adj.data = all_sub_similarity_mean
# all_sub_similarity_mean_adj.plot()
```

### Code block 16

```python
# similarity for aff task
aff = all_sub_similarity_mean[[0,1,2,7,8,13]]
aff_mean = aff.mean()
aff_std = np.std(aff)
```

### Code block 17

```python
# similarity for inf task
inf = all_sub_similarity_mean[[22,23,24,25,26,27]]
inf_mean = inf.mean()
inf_std = np.std(inf)
```

### Code block 18

```python
# plots
tasks = ['aff', 'inf']
x_pos = np.arange(len(tasks))
CTEs = [aff_mean, inf_mean]
error = [aff_std, inf_std]

# Build the plot
fig, ax = plt.subplots()
ax.bar(x_pos, CTEs, yerr=error, align='center', alpha=0.5, ecolor='black', capsize=10)
ax.set_ylabel('similarity')
ax.set_xticks(x_pos)
ax.set_xticklabels(tasks)

# # Save the figure and show
# plt.tight_layout()
# plt.savefig('bar_plot_with_error_bars.png')
# plt.show()
```
