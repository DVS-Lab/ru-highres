# Archived source: RSA new

Historical study code, not an executable workflow. See [provenance and redactions](../README.md).

## RSA_new.ipynb

### Code block 1

```python
#%matplotlib inline
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from nltools.data import Brain_Data, Adjacency
from nltools.mask import expand_mask, roi_to_brain
from nltools.stats import fdr, threshold, fisher_r_to_z, one_sample_permutation,correlation, matrix_permutation, correlation_permutation
from sklearn.metrics import pairwise_distances
from nilearn.plotting import plot_glass_brain, plot_stat_map, view_img_on_surf, view_img
from nilearn.image import concat_imgs
from nilearn.image import load_img
from nilearn.image import resample_to_img
from scipy import stats
import pingouin as pg
from statsmodels.formula.api import ols
import statsmodels.api as sm
from statsmodels.stats.anova import AnovaRM
import random
```

### Code block 2

```python
subjects = private_list
```

### Code block 3

```python
#ahpc
mask_path1 = '<PROJECT>/masks/a_hpc.nii.gz'
template = load_img('<PROJECT>/masks/bg_image.nii')
resampled_roi1 = resample_to_img(mask_path1,template)
print(resampled_roi1.shape)
mask1 = Brain_Data(resampled_roi1)
mask1 = mask1.threshold(upper = 0.95, binarize=True, coerce_nan=True)
mask1.plot()
plot_glass_brain(mask1.to_nifti())
```

### Code block 4

```python
#phpc
mask_path2 = '<PROJECT>/masks/p_hpc.nii.gz'
template = load_img('<PROJECT>/masks/bg_image.nii')
resampled_roi2 = resample_to_img(mask_path2,template)
mask2 = Brain_Data(resampled_roi2)
mask2 = mask2.threshold(upper = 0.95, binarize=True, coerce_nan=True)
mask2.plot()
plot_glass_brain(mask2.to_nifti())
```

### Code block 5

```python
# dorsal striatum
mask_path3 = '<PROJECT>/masks/executive_7sub.nii.gz'
template = load_img('<PROJECT>/masks/bg_image.nii')
resampled_roi3 = resample_to_img(mask_path3,template)
mask3 = Brain_Data(resampled_roi3)
mask3 = mask3.threshold(upper = 0.95, binarize=True, coerce_nan=True)
mask3.plot()
plot_glass_brain(mask3.to_nifti())
```

### Code block 6

```python
# ventral striatum
mask_path4 = '<PROJECT>/masks/limbic_7sub.nii.gz'
template = load_img('<PROJECT>/masks/bg_image.nii')
resampled_roi4 = resample_to_img(mask_path4,template)
mask4 = Brain_Data(resampled_roi4)
mask4 = mask4.threshold(upper = 0.95, binarize=True, coerce_nan=True)
mask4.plot()
plot_glass_brain(mask4.to_nifti())
```

### Code block 7

```python
# VTA
mask_path5 = '<PROJECT>/masks/mean_fullMB.nii.gz'
template = load_img('<PROJECT>/masks/bg_image.nii')
resampled_roi5 = resample_to_img(mask_path5,template)
mask5 = Brain_Data(resampled_roi5)
mask5 = mask5.threshold(upper = 0.95, binarize=True, coerce_nan=True)
mask5.plot()
plot_glass_brain(mask5.to_nifti())
```

### Code block 8

```python
from nltools.stats import one_sample_permutation

datapath = '<PROJECT>/derivatives/fsl/'

all_sub_similarity = {}; rsa_subject_correlations1 = {}; rsa_subject_correlations2 = {}; rsa_subject_correlations3 = {}
for i,m in enumerate([mask1, mask2, mask3, mask4, mask5]):

    sub_pattern = {}; subject_mask_correlations1 = {}; subject_mask_correlations2 = {};subject_mask_correlations3 = {};
    for sub in subjects:
        # create a list of beta maps per condition
        file_list = [os.path.join(datapath,"sub-"+str(sub),"L2_task-aff_model-01.gfeat","cope1.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-aff_model-01.gfeat","cope2.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-aff_model-01.gfeat","cope3.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-aff_model-01.gfeat","cope4.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03.gfeat","cope1.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03.gfeat","cope2.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03.gfeat","cope3.feat","stats","zstat1.nii.gz"),
                     os.path.join(datapath,"sub-"+str(sub),"L2_task-inf_model-03.gfeat","cope4.feat","stats","zstat1.nii.gz")]


        # put all the beta maps into a Brain_Data object
        beta = Brain_Data(file_list)

        # compute pairwise correlation between each betamap's masked area
        sub_pattern_similarity = 1- beta.apply_mask(m).distance(metric = 'correlation')
        sub_pattern_similarity.labels = ["aff_1","aff_2","aff_3","aff_4","inf_1","inf_2","inf_3","inf_4"]
        sub_pattern[sub] = sub_pattern_similarity

#         #correlate two matrices - Use M3 based on cells defined above.
#         subject_mask_correlations1[sub] = sub_pattern_similarity.similarity(M1, metric = 'spearman', n_permute = 0,ignore_diagonal=True)['correlation']
#         subject_mask_correlations2[sub] = sub_pattern_similarity.similarity(M2, metric = 'spearman', n_permute = 0,ignore_diagonal=True)['correlation']
#         subject_mask_correlations3[sub] = sub_pattern_similarity.similarity(M3, metric = 'spearman', n_permute = 0,ignore_diagonal=True)['correlation']

    all_sub_similarity[m] = sub_pattern
#     rsa_subject_correlations1 = subject_mask_correlations1
#     rsa_subject_correlations2 = subject_mask_correlations2
#     rsa_subject_correlations3 = subject_mask_correlations3

#     rsa_subject_correlations1 = pd.DataFrame([rsa_subject_correlations1]).T
#     rsa_subject_correlations2 = pd.DataFrame([rsa_subject_correlations2]).T
#     rsa_subject_correlations3 = pd.DataFrame([rsa_subject_correlations3]).T
```

### Code block 9

```python
all_sub_similarity
```

### Code block 10

```python
aff_mean_roi = {}; inf_mean_roi = {}; diff_mean_roi = {}; aff_diff_roi = {}; inf_diff_roi = {}

z = 1
for roi, sub_info in all_sub_similarity.items():
    #aff_mean - avg similarity within the aff task
    #inf_mean - avg similarity within the inf task
    #diff_mean - avg similarity across the aff and inf tasks
    #aff_diff - aff_mean minus diff_mean
    #inf_diff - inf_mean minus diff_mean
    aff_mean = [] ; inf_mean = []; diff_mean = []; aff_diff = []; inf_diff = []

    for key in sub_info:
        sub_similarity_adj=sub_info[key].data
        sub_similarity_adj = np.asarray(sub_similarity_adj)

        # similarity for aff task
        aff = sub_similarity_adj[[0,1,2,7,8,13]]
        a = sum(aff)/len(aff)
        aff_mean.append(a)

        # similarity for inf task
        inf = sub_similarity_adj[[22,23,24,25,26,27]]
        b = sum(inf)/len(inf)
        inf_mean.append(b)

        # similarity for aff-inf task
        diff = sub_similarity_adj[[3,4,5,6,9,10,11,12,14,15,16,17,18,19,20,21]]
        c = sum(diff)/len(diff)
        diff_mean.append(c)

        #a-c
        aff_diff.append(a-c)

        #b-c
        inf_diff.append(b-c)


    res_ttest = stats.ttest_ind(aff_diff,inf_diff)
    print(res_ttest)

    aff_mean_roi[z] = aff_mean
    inf_mean_roi[z] = inf_mean
    diff_mean_roi[z] = diff_mean
    aff_diff_roi[z] = aff_diff
    inf_diff_roi[z] = inf_diff
    z = z + 1

print(aff_mean_roi)
print(inf_diff_roi)

df_aff_mean_roi = pd.DataFrame(aff_mean_roi)
df_inf_mean_roi = pd.DataFrame(inf_mean_roi)
df_diff_mean_roi = pd.DataFrame(diff_mean_roi)
df_aff_diff_roi = pd.DataFrame(aff_diff_roi)
df_inf_diff_roi = pd.DataFrame(inf_diff_roi)
```

### Code block 11

```python
df_aff_diff2
df_anova_aff = df_aff_diff2[df_aff_diff2['index'].isin(['ds','vs'])]
```

### Code block 12

```python
df_anova_aff
```

### Code block 13

```python
df_inf_diff2
df_anova_inf = df_inf_diff2[df_inf_diff2['index'].isin(['ds','vs'])]
```

### Code block 14

```python
df_anova = pd.merge(df_anova_aff, df_anova_inf, on=['index','variable'])
df_anova = df_anova.rename(columns={'index': 'ROI', 'variable': 'sub', 'value_x': 'aff', 'value_y': 'inf'})
df_anova = pd.melt(df_anova, id_vars = ['ROI','sub'], value_vars = ['aff','inf'])
df_anova.columns = ['roi','sub','task','value']
```

### Code block 15

```python
df_anova
```

### Code block 16

```python
pg.rm_anova(dv='value', within=['roi', 'task'], subject='sub', data=df_anova)
```

### Code block 17

```python
df_aff_diff2 = df_aff_diff_roi.rename(columns={1: 'ahpc', 2: 'phpc', 3: 'ds', 4: 'vs', 5:'vta'})
# df_aff_diff_roi.rename(columns=lambda s: s*3, index=lambda s: str(s) + '_aff-diff')
df_aff_diff2 = df_aff_diff2.T
df_aff_diff2 = df_aff_diff2.reset_index()
df_aff_diff2 = pd.melt(df_aff_diff2, id_vars='index')
```

### Code block 18

```python
df_aff_diff2
```

### Code block 19

```python
df_aff_diff2 = df_aff_diff2.groupby(['index']).mean()
```

### Code block 20

```python
df_aff_diff2.reset_index(inplace = True)
df_aff_diff2
```

### Code block 21

```python
ax=df_aff_diff2.plot.bar(x = 'index', y = 'value')
```

### Code block 22

```python
model = ols('value ~ C(index)', data=df_aff_diff2).fit()
anova_table = sm.stats.anova_lm(model, typ=2)
anova_table
```

### Code block 23

```python
df_inf_diff2 = df_inf_diff_roi.rename(columns={1: 'ahpc', 2: 'phpc', 3: 'ds', 4: 'vs', 5:'vta'})
df_inf_diff2 = df_inf_diff2.T
df_inf_diff2 = df_inf_diff2.reset_index()
df_inf_diff2 = pd.melt(df_inf_diff2, id_vars='index')
```

### Code block 24

```python
df_inf_diff2 = df_inf_diff2.groupby(['index']).mean()
```

### Code block 25

```python
df_inf_diff2
```

### Code block 26

```python
df_inf_diff2.reset_index(inplace = True)
df_inf_diff2
```

### Code block 27

```python
ax=df_inf_diff2.plot.bar(x = 'index', y = 'value')
```

### Code block 28

```python
model = ols('value ~ C(index)', data=df_inf_diff2).fit()
anova_table = sm.stats.anova_lm(model, typ=2)
anova_table
```

### Code block 29

```python
df_anova = pd.merge(df_aff_diff2, df_inf_diff2, on=['index','variable'])
df_anova = df_anova.rename(columns={'index': 'ROI', 'variable': 'sub', 'value_x': 'aff', 'value_y': 'inf'})
df_anova = pd.melt(df_anova, id_vars = ['ROI','sub'], value_vars = ['aff','inf'])
df_anova.columns = ['roi','sub','task','value']
```

### Code block 30

```python
df_anova
```

### Code block 31

```python
pg.rm_anova(dv='value', within=['roi', 'task'], subject='sub', data=df_anova)
```

### Code block 32

```python
condition = ["feedback_1","feedback_2","feedback_3","feedback_4"]
M1 = np.empty((4,4))
M1[:] = np.NaN
M1[np.diag_indices(4)] = 1
M1 = Adjacency(M1, matrix_type = 'directed', labels = condition)
M1.plot()
```

### Code block 33

```python
condition = ["aff_1","aff_2","aff_3","aff_4"]
M2 = np.empty((4,4))
M2[:] = np.NaN
M2[0,0] = 1
M2[1,1] = 2
M2[2,2] = 3
M2[3,3] = 4
M2 = Adjacency(M2, matrix_type = 'directed', labels = condition)
M2.plot()
```

### Code block 34

```python
condition = ["aff_1","aff_2","aff_3","aff_4"]
M3 = np.empty((4,4))
M3[:] = 0
M3[0,0] = 1
M3[1,1] = 2
M3[2,2] = 3
M3[3,3] = 4
M3 = Adjacency(M3, matrix_type = 'directed', labels = condition)
M3.plot()
```

### Code block 35

```python
condition =["aff_1","aff_2","aff_3","aff_4"]
M4 = np.empty((4,4))
M4[:] = 0
M4[0,0] = 1
M4[1,1] = 1
M4[2,2] = 1
M4[3,3] = 1
M4 = Adjacency(M4, matrix_type = 'directed', labels = condition)
M4.plot()
```

### Code block 36

```python
height, width = 4, 4
num = [0, 1, 2, 3, 1, 0, 1, 2, 2, 1, 0, 1, 3, 2, 1, 0]
random.shuffle(num)
M5 = np.array(num).reshape((height, width))
M5 = Adjacency(M5, labels = condition)
M5.plot()
```

### Code block 37

```python
from nltools.stats import one_sample_permutation

datapath = '<PROJECT>/derivatives/fsl/'

all_sub_similarity = {}; rsa_subject_correlations1 = {}; rsa_subject_correlations2 = {}; rsa_subject_correlations3 = {}
perm = 0
perm_list = []
for i,m in enumerate([mask1]):
    for perm in range(5000):
        height, width = 4, 4
        num = [0, 1, 2, 3, 1, 0, 1, 2, 2, 1, 0, 1, 3, 2, 1, 0]
        random.shuffle(num)
        M5 = np.array(num).reshape((height, width))
        M5 = Adjacency(M5, labels = condition)

        sub_pattern = {}; subject_mask_correlations1 = {}; subject_mask_correlations2 = {}; subject_mask_correlations3 = {}
        for sub in subjects:
            file_list_inf_run1 = [datapath+'sub-'+str(sub)+'/L1_task-aff_model-01_run-01.feat/stats/zstat1.nii.gz',
                                datapath+'sub-'+str(sub)+'/L1_task-aff_model-01_run-01.feat/stats/zstat2.nii.gz',
                                datapath+'sub-'+str(sub)+'/L1_task-aff_model-01_run-01.feat/stats/zstat3.nii.gz',
                                datapath+'sub-'+str(sub)+'/L1_task-aff_model-01_run-01.feat/stats/zstat4.nii.gz']

    #         # create a list of beta maps per condition
    #         file_list_aff_run1 = glob.glob(datapath+'sub-'+str(sub)+'/*aff_run-01*')
    #         file_list_aff_run1 = [x for x in file_list_aff_run1]
    #         file_list_aff_run1.sort()
            # put all the beta maps into a Brain_Data object
            beta_run1 = Brain_Data(file_list_inf_run1)

            file_list_inf_run2 = [datapath+'sub-'+str(sub)+'/L1_task-aff_model-01_run-02.feat/stats/zstat1.nii.gz',
                                datapath+'sub-'+str(sub)+'/L1_task-aff_model-01_run-02.feat/stats/zstat2.nii.gz',
                                datapath+'sub-'+str(sub)+'/L1_task-aff_model-01_run-02.feat/stats/zstat3.nii.gz',
                                datapath+'sub-'+str(sub)+'/L1_task-aff_model-01_run-02.feat/stats/zstat4.nii.gz']

    #         file_list_aff_run2 = glob.glob(datapath+'sub-'+str(sub)+'/*aff_run-02*')
    #         file_list_aff_run2 = [x for x in file_list_aff_run2]
    #         file_list_aff_run2.sort()
            # put all the beta maps into a Brain_Data object
            beta_run2 = Brain_Data(file_list_inf_run2)

            # compute pairwise correlation between each betamap's masked area
            sub_pattern_similarity = 1- Adjacency(pairwise_distances(beta_run1.apply_mask(m).data,beta_run2.apply_mask(m).data, metric='correlation'))
            sub_pattern_similarity.labels = ["inf_1","inf_2","inf_3","inf_4"]
            sub_pattern[sub] = sub_pattern_similarity

            #correlate two matrices
    #         subject_mask_correlations1[sub] = sub_pattern_similarity.similarity(M3, metric = 'spearman', n_permute = 0, perm_type = '1d')['correlation']
    #         subject_mask_correlations2[sub] = sub_pattern_similarity.similarity(M4, metric = 'spearman', n_permute = 0, perm_type = '1d')['correlation']
            subject_mask_correlations3[sub] = sub_pattern_similarity.similarity(M5, metric = 'spearman', n_permute = 0, perm_type = '1d')['correlation']

        all_sub_similarity = sub_pattern
    #     rsa_subject_correlations1 = subject_mask_correlations1
    #     rsa_subject_correlations2 = subject_mask_correlations2
        rsa_subject_correlations3 = subject_mask_correlations3

    #     rsa_subject_correlations1 = pd.DataFrame([rsa_subject_correlations1]).T
    #     rsa_subject_correlations2 = pd.DataFrame([rsa_subject_correlations2]).T
        rsa_subject_correlations3 = pd.DataFrame([rsa_subject_correlations3]).T
        perm_list.append(rsa_subject_correlations3[0].mean())
        perm = perm + 1
```

### Code block 38

```python
perm_list
```

### Code block 39

```python
from scipy import stats
stats.ttest_1samp(rvs, 5.0)
```

### Code block 40

```python
rsa_stats = []
rsa_stats.append(one_sample_permutation(fisher_r_to_z(rsa_subject_correlations1)))
rsa_stats.append(one_sample_permutation(fisher_r_to_z(rsa_subject_correlations2)))
rsa_stats.append(one_sample_permutation(fisher_r_to_z(rsa_subject_correlations3)))
rsa_stats
```

### Code block 41

```python
rsa_df = pd.DataFrame(np.column_stack((rsa_subject_correlations1, rsa_subject_correlations2,
                       rsa_subject_correlations3)), columns=['model1', 'model2', 'model3'])
rsa_df_melt = rsa_df.melt(var_name='models', value_name='corr')

sns.violinplot(x='models', y='corr', data=rsa_df_melt)
```

### Code block 42

```python
all_sub_similarity_adj = []
for sub in all_sub_similarity.keys():
    all_sub_similarity_adj.append(all_sub_similarity[sub].data)

all_sub_similarity_adj = np.asarray(all_sub_similarity_adj)
```

### Code block 43

```python
all_sub_similarity_mean = np.mean(all_sub_similarity_adj, axis=0)
all_sub_similarity_mean
```

### Code block 44

```python
inf_condition = ["inf_1","inf_2","inf_3","inf_4"]
height, width = 4, 4
all_sub_similarity_mean = np.array(all_sub_similarity_mean).reshape((height, width))
all_sub_similarity_mean_adj = Adjacency(all_sub_similarity_mean, matrix_type = 'directed', labels = inf_condition)
all_sub_similarity_mean_adj.plot()
```

### Code block 45

```python
from scipy import stats
# calculate pairwise correlation manually
for m in [mask3]:
    corr_M1_aff = []
    corr_M1_inf = []
    for sub in subjects:
        corr_aff_subj = []
        corr_inf_subj = []
        for v in [1,2,3,4]:
            file_aff_run1 = '<PROJECT>/derivatives/fsl/sub-'+str(sub)+'/L1_task-aff_model-01_run-01.feat/stats/zstat'+str(v)+'.nii.gz'
            beta_aff_run1 = Brain_Data(file_aff_run1)

            file_aff_run2 = '<PROJECT>/derivatives/fsl/sub-'+str(sub)+'/L1_task-aff_model-01_run-02.feat/stats/zstat'+str(v)+'.nii.gz'
            beta_aff_run2 = Brain_Data(file_aff_run2)

            # compute pairwise correlation between each betamap's masked area
            corr_aff= stats.pearsonr(beta_aff_run1.apply_mask(m).data,beta_aff_run2.apply_mask(m).data)
            corr_aff_subj.append(corr_aff[0])

            file_inf_run1 = '<PROJECT>/derivatives/fsl/sub-'+str(sub)+'/L1_task-inf_model-03_run-01.feat/stats/zstat'+str(v)+'.nii.gz'
            beta_inf_run1 = Brain_Data(file_inf_run1)

            file_inf_run2 = '<PROJECT>/derivatives/fsl/sub-'+str(sub)+'/L1_task-inf_model-03_run-02.feat/stats/zstat'+str(v)+'.nii.gz'
            beta_inf_run2 = Brain_Data(file_inf_run2)

            # compute pairwise correlation between each betamap's masked area
            corr_inf= stats.pearsonr(beta_inf_run1.apply_mask(m).data,beta_inf_run2.apply_mask(m).data)
            corr_inf_subj.append(corr_inf[0])
        corr_aff_array = np.array(corr_aff_subj)
        corr_inf_array = np.array(corr_inf_subj)
        M1 = np.array([1,2,3,4])
        corr_M1_aff_subj = np.corrcoef(corr_aff_array, M1)
        corr_M1_inf_subj = np.corrcoef(corr_inf_array, M1)
        corr_M1_aff.append(corr_M1_aff_subj[0,1])
        corr_M1_inf.append(corr_M1_inf_subj[0,1])
    print(corr_M1_aff)
    print(corr_M1_inf)
```

### Code block 46

```python
from scipy.stats import ttest_1samp
tscore, pvalue = ttest_1samp(corr_M1_aff, popmean=0)
print(pvalue)
tscore, pvalue = ttest_1samp(corr_M1_inf, popmean=0)
print(pvalue)
```

### Code block 47

```python
corr_M1_aff_mean = np.mean(corr_M1_aff)
corr_M1_inf_mean = np.mean(corr_M1_inf)
print(corr_M1_aff_mean)
print(corr_M1_inf_mean)

corr_M1_aff_std = np.std(corr_M1_aff)/np.sqrt(np.size(corr_M1_aff))
corr_M1_inf_std = np.std(corr_M1_inf)/np.sqrt(np.size(corr_M1_inf))

# Create lists for the plot
tasks = ['aff', 'inf']
x_pos = np.arange(len(tasks))
CTEs = [corr_M1_aff_mean, corr_M1_inf_mean]
error = [corr_M1_aff_std, corr_M1_inf_std]

# Build the plot
fig, ax = plt.subplots()
ax.bar(x_pos, CTEs, yerr=error, align='center', alpha=0.5, ecolor='black', capsize=10)
# ax.set_ylabel('')
ax.set_xticks(x_pos)
ax.set_xticklabels(tasks)
# ax.yaxis.grid(True)
```

### Code block 48

```python
res_ttest2 = stats.ttest_ind(corr_M1_aff,corr_M1_inf)
print(res_ttest2)
```

### Code block 49

```python
from scipy import stats
# calculate pairwise correlation manually
for m in [mask1]:
    for v in [1,2,3,4]:
        corr_aff = []
        for sub in subjects:
            file_aff_run1 = '<PROJECT>/derivatives/fsl/sub-'+str(sub)+'/L1_task-inf_model-03_run-01.feat/stats/zstat'+str(v)+'.nii.gz'
            beta_aff_run1 = Brain_Data(file_aff_run1)


            file_aff_run2 = '<PROJECT>/derivatives/fsl/sub-'+str(sub)+'/L1_task-inf_model-03_run-02.feat/stats/zstat'+str(v)+'.nii.gz'
            beta_aff_run2 = Brain_Data(file_aff_run2)

            # compute pairwise correlation between each betamap's masked area
            corr= stats.pearsonr(beta_aff_run1.apply_mask(m).data,beta_aff_run2.apply_mask(m).data)
            corr_aff.append(corr[0])

        corr_aff_avg = sum(corr_aff)/len(corr_aff)
        print(corr_aff_avg)
```

### Code block 50

```python
label = ['inf_1','inf_2','inf_3','inf_4']
corr_aff_array = np.empty((4,4))
corr_aff_array[:] = np.NaN
corr_aff_array[np.diag_indices(4)] = private_values
corr_aff_array = Adjacency(corr_aff_array, matrix_type = 'directed', labels = label)
corr_aff_array.plot()
```

### Code block 51

```python
corr_aff_array = np.array(private_values)
M1 = np.array([1,2,3,4])
```

### Code block 52

```python
np.corrcoef(corr_aff_array, M1)
```
