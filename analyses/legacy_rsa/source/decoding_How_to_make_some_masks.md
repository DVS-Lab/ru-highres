# Earlier decoding archive: How to make some masks.ipynb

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
                   ,sep='\t'))
for df in label_list:
    df['high_low']=df.apply(lambda row: np.greater(row[3],2.5),axis=1 )
```

### Code block 3

```python
#Let's check out our data and masks
#the behavioral is hopefully easiest to verify
print(sublist[0])
#we can check manually if we want that
#this is correct. It is
print(func_list[0])
display(label_list[0].head())
func=image.load_img(func_list[0])
mean_img=image.image.mean_img(func)
plotting.plot_epi(mean_img)
small_mask=masking.compute_background_mask(
    image.resample_to_img(pauli.maps,mean_img,interpolation='linear'))
plotting.plot_roi(small_mask,mean_img)
masker=input_data.NiftiMasker(small_mask)
masked_img=masker.fit_transform(func)
plotting.plot_glass_brain(image.image.mean_img(
    masker.inverse_transform(masked_img)))
```

### Code block 4

```python
print(pauli.labels)
display=plotting.plot_stat_map(image.index_img(pauli.maps,0),colorbar=False)
display.add_overlay(image.index_img(pauli.maps,1),
                   cmap=plotting.cm.black_blue)
display.add_overlay(image.index_img(pauli.maps,2),
                   cmap=plotting.cm.black_green)
plotting.show()
```

### Code block 5

```python
haxby_dataset=datasets.fetch_haxby()
```

### Code block 6

```python
mask=haxby_dataset.mask
from nilearn.input_data import NiftiMasker
masker=NiftiMasker(mask_img=mask)
```
