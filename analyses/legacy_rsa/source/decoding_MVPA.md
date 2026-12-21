# Earlier decoding archive: MVPA.ipynb

Source for inspection, not an executable workflow. See [provenance and redactions](../README.md).

### Code block 1

```python
# This is a set of scripts to explore a MVPA analysis with Smith and Wang
# Python 2
# First thing is importing the libraries
import nilearn
from nilearn import datasets,image,masking,signal,plotting,input_data
import numpy as np
import pandas as pd
import sklearn as skl
import os
import matplotlib.pyplot as plt
os.chdir('../')
```

### Code block 2

```python
#Second thing is getting the data
# Gonna download 2 sets of masks that we may use
sub_cort_HO=datasets.fetch_atlas_harvard_oxford(
    'sub-prob-2mm')
pauli=datasets.fetch_atlas_pauli_2017()
#List of z_images
func_list=[]
label_list=[]
#List of labels
sublist=os.listdir('data')
for sub in sublist:
    print sub
    func_list.append('data/%s/%s_func.nii.gz'%(sub,sub))
    label_list.append(
        pd.read_csv('data/%s/%s_labels.csv'%(sub,sub)
                   ,sep='\t',index_col=0,names=['trial','choice','feedback','idk','type','run']))

for df in label_list:
    df['high_low']=df.apply(lambda row: np.greater(row['feedback'],2.5),axis=1 )
    df['quantile']=pd.qcut(df['feedback'].astype(float),4,labels=False)
df['quantile']=df['quantile']+1
display(df)
```

### Code block 3

```python
#Let's check out our data and masks
#the behavioral is hopefully easiest to verify
print("Here we verify that everything is looking normal for one subject")
print(sublist[0])
#we can check manually if we want that
#this is correct. It is
print(func_list[0])
display(label_list[0].head())
print(" The areas in the pauli 2017 atlas are %s"%(pauli.labels))
func=image.load_img(func_list[0])
mean_img=image.image.mean_img(func)
plotting.plot_epi(mean_img)
small_mask=masking.compute_background_mask(
    image.resample_to_img(pauli.maps,mean_img,interpolation='linear'))

res_put=masking.compute_background_mask(
    image.resample_to_img(image.index_img(pauli.maps,0),mean_img,interpolation='linear'))

res_caud=masking.compute_background_mask(
    image.resample_to_img(image.index_img(pauli.maps,1),mean_img,interpolation='linear'))

res_Nac=masking.compute_background_mask(
    image.resample_to_img(image.index_img(pauli.maps,2),mean_img,interpolation='linear'))

plotting.plot_roi(small_mask,mean_img)
plotting.plot_roi(res_put,mean_img)
plotting.plot_roi(res_caud,mean_img)
plotting.plot_roi(res_Nac,mean_img)

#make a few different maskers for full subcortex of interest and sub areas
full_pauli_masker=input_data.NiftiMasker(mask_img=small_mask, standardize=False)
Put_masker=input_data.NiftiMasker(mask_img=res_put,standardize=False)

Caud_masker=input_data.NiftiMasker(mask_img=res_caud,standardize=False)

NAc_masker=input_data.NiftiMasker(mask_img=res_Nac,standardize=False)

maskers=[full_pauli_masker,Put_masker,Caud_masker,NAc_masker]

#look at all the masked images they make
masked_img=full_pauli_masker.fit_transform(image.index_img(func,1))
Put_masked_img=Put_masker.fit_transform(image.index_img(func,1))
Caud_masked_img=Caud_masker.fit_transform(image.index_img(func,1))
NAc_masked_img=NAc_masker.fit_transform(image.index_img(func,1))

plotting.plot_glass_brain(image.image.mean_img(
        full_pauli_masker.inverse_transform(masked_img)))
plotting.plot_glass_brain(image.image.mean_img(
        Put_masker.inverse_transform(Put_masked_img)))
plotting.plot_glass_brain(image.image.mean_img(
        Caud_masker.inverse_transform(Caud_masked_img)))
plotting.plot_glass_brain(image.image.mean_img(
        NAc_masker.inverse_transform(NAc_masked_img)))
plt.show()
```

### Code block 4

```python
import sklearn
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_score, LeaveOneOut
import seaborn as sns

loo=LeaveOneOut()
pca=PCA(n_components=3)
cols=['sub','AOI','train_desc','test_desc','acc','train_test','train_acc']
data=[]
masker=full_pauli_masker
svc=sklearn.svm.SVC(C=1.0,
                    kernel='linear',verbose=True)

for i,sub in enumerate(sublist):
    AOI="total_striatum"
    func=image.load_img(func_list[i])
    mean_img=image.image.mean_img(func)
    print sub,func_list[i]
    behavioral = pd.read_csv('data/%s/%s_labels.csv'%(sub,sub),sep='\t')
    func_filename = func_list[i]

    behavioral['high_low']=behavioral.apply(lambda row: np.greater(row[3],2.5),axis=1 )
    #display(behavioral.head())


    current_masker=masker
    X = current_masker.fit_transform(func_filename)
    X=sklearn.preprocessing.normalize(X)
    X=sklearn.preprocessing.normalize(X=X, axis=0)
    X=pca.fit_transform(X)
    #don't run now normed_Xtrain=preprocessing.normalize(X_train)
    #don't run now normed_Xtest=preprocessing.normalize(X_test)
    #Training on affective vs informative (run1 vs run2)
    # validating on affective vs informative (run3 vs run4)
    scores=cross_val_score(svc,X=X,y=behavioral.type,cv=loo)
    print np.mean(scores)
    data=pd.DataFrame({'PC1':X[:,0],'PC2':X[:,1],'PC3':X[:,2],'run':behavioral.run,'type':behavioral.type})
    display(data.groupby(by='run').type.unique())
    sns.pairplot(data=data,hue='run')
    plt.show()
```

### Code block 5

```python
df
```

### Code block 6

```python
df_list=[]
for i,sub in enumerate(sublist):
    current_df = pd.read_csv('data/%s/%s_labels.csv'%(sub,sub),sep='\t',index_col=0)
    current_df.columns=['trial','deck','feedback','miss','type','run']
    current_df['high_low']=current_df.apply(lambda row: np.greater(row['feedback'],2.5),axis=1 )
    current_df['sub']=sub
    current_df['func_file']=func_list[i]
    df_list.append(current_df)
behavior_df=pd.concat(df_list)
display(behavior_df.groupby(by='sub').mean())
func_total=nilearn.image.concat_imgs(behavior_df.func_file.unique())
```

### Code block 7

```python
pca=sklearn.decomposition.PCA(n_components=50)
print behavior_df.head()
func=func_total
current_masker=masker
X = current_masker.fit_transform(func)
X=pca.fit_transform(X)

#display(data.groupby(by='run').type.unique())

#sns.pairplot(data=data,hue='type')
plt.show()
print behavior_df['high_low']
```

### Code block 8

```python

print behavior_df.head()
func=func_total
current_masker=masker
X = current_masker.fit_transform(func)
X=pca.fit_transform(X)
print('working')
#don't run now normed_Xtrain=preprocessing.normalize(X_train)
#don't run now normed_Xtest=preprocessing.normalize(X_test)
#Training on affective vs informative (run1 vs run2)
# validating on affective vs informative (run3 vs run4)
scores=cross_val_score(svc,X=X,y=behavior_df.high_low,cv=20,n_jobs=20)
print np.mean(scores)
#data=pd.DataFrame({'PC1':X[:,0],'PC2':X[:,1],'PC3':X[:,2],'PC4':X[:,3],'PC5':X[:,4],'PC4':X[:,5],'PC5':X[:,6],
                   #'run':behavior_df.run,'type':behavior_df.type})
display(data.groupby(by='run').type.unique())

#sns.pairplot(data=data,hue='type')
```

### Code block 9

```python
print behavior_df['high_low'].value_counts()
```

### Code block 10

```python
behavior_df.reset_index(drop=True,inplace=True)
scores=[]
svc=sklearn.svm.SVC(C=1.0,
                    kernel='linear')
for sub in behavior_df['sub'].unique():
    print sub
    train_index=behavior_df.index[~behavior_df['sub'].isin([sub])].tolist()
    test_index=behavior_df.index[behavior_df['sub'].isin([sub])].tolist()
    Y_train=behavior_df.iloc[train_index]
    X_train=X[train_index]

    Y_test=behavior_df.iloc[test_index]
    X_test=X[test_index]
    print(test_index)
    print('training subjects:', Y_train['sub'].unique())
    print('testing subject:',Y_test['sub'].unique())
    svc.fit(X_train,Y_train['high_low'])
    scores.append(svc.score(X_test,Y_test['high_low']))
```

### Code block 11

```python
HL_scores=scores
print np.mean(HL_scores)
print('These are the scores for cross subject classification of generic high_vs low',
      [HL_scores,behavior_df['sub'].unique()])
```

### Code block 12

```python
a_i_scores=[]
for sub in behavior_df['sub'].unique():
    print sub
    train_index=behavior_df.index[np.logical_and(~behavior_df['sub'].isin([sub]),
                                                 behavior_df['type'].isin(['a']))].tolist()
    test_index=behavior_df.index[np.logical_and(behavior_df['sub'].isin([sub]),
                                                behavior_df['type'].isin(['i']))].tolist()
    Y_train=behavior_df.iloc[train_index]
    X_train=X[train_index]
    print Y_train['sub'].unique()
    Y_test=behavior_df.iloc[test_index]
    X_test=X[test_index]
    print(test_index)
    print('training subjects:', Y_train['sub'].unique())
    print('testing subject:',Y_test['sub'].unique())
    svc.fit(X_train,Y_train['high_low'])
    a_i_scores.append(svc.score(X_test,Y_test['high_low']))
```

### Code block 13

```python
print(a_i_scores)
print(np.mean(a_i_scores))
```

### Code block 14

```python
weights=svc.coef_
weight_img=pca.inverse_transform(weights)
weight_img=masker.inverse_transform(weight_img)
weight_img.to_filename('SVM_coef_trAHLteIHL_.nii')
plotting.plot_stat_map(weight_img,draw_cross=False,display_mode='ortho')
```

### Code block 15

```python
np.percentile([10,7,4,3,2,1],50)
```
