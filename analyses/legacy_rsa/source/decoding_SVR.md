# Earlier decoding archive: SVR.ipynb

Source for inspection, not an executable workflow. See [provenance and redactions](../README.md).

### Code block 1

```python
# This is a set of scripts to explore a MVPA analysis with Smith and Wang
# Python 2
# First thing is importing the libraries and change directories
import nilearn
from nilearn import datasets,image,masking,signal,plotting,input_data
import numpy as np
import pandas as pd
import sklearn as skl
import os
import matplotlib.pyplot as plt
import itertools
os.chdir('../')
```

### Code block 2

```python
#We also need to pull the data into an easily readable format I've chosen to us a dataframe

#List of z_images
func_list=[]
label_list=[]
#We create a subject lis based on the name of the folders below "data" psuedo-following bids allows this to work well

sublist=os.listdir('data')
print(sublist)
# We will create a list of dataframes which will later be concatenated together
# !! Please note this means you must re-index the dataframe, otherwise multiple rows will have the same index

df_list=[]
for i,sub in enumerate(sublist):
    current_df = pd.read_csv('data/%s/%s_labels.csv'%(sub,sub),sep='\t')
    current_df.drop(columns=[u'Unnamed: 0'],inplace=True)
    #we append in a seperate list with the names of the images we want to read in order later
    func_list.append('data/%s/%s_func.nii.gz'%(sub,sub))
    current_df.columns=['trial','deck','feedback','miss','type','run']
    current_df['high_low']=current_df.apply(lambda row: np.greater(row['feedback'],2.5),axis=1 )
    current_df['quantile']=pd.qcut(current_df['feedback'].astype(float),4,labels=False)
    current_df['quantile']=current_df['quantile']+1
    current_df['sub']=sub
    current_df['func_file']=func_list[i]
    #We append the list with the new data frame
    df_list.append(current_df)
#Concatenate all of the lists together here
behavior_df=pd.concat(df_list)
display(behavior_df.groupby(by='sub').mean())
print(func_list)
#We import one large 4d image to hold in memory to reduce time later on
#importing new images takes a lot of time so doing it subs*tests is a lot
func_total=nilearn.image.concat_imgs(func_list)
# We reset the index of the dataframe so that the index of each row matches the index of the 4d 'func_total'
behavior_df.reset_index(inplace=True)
display(behavior_df)
```

### Code block 3

```python
#We use the 7 area choi atlas
atlas_name='code/Choi_JNeurophysiol12_MNI152/Choi2012_7Networks_MNI152_FreeSurferConformed1mm_TightMask.nii.gz'
choi=image.load_img(atlas_name)
choi_list=[]
#Here we are turning the choi atlas based on intensity into a list of images where each intensity
# is a seperate image
func=image.load_img(func_list[0])
mean_img=image.image.mean_img(func)
for index in range(7):
    current_area=image.math_img('img==%s'%(index+1),img=choi)
    resampled_area=image.resample_to_img(current_area,mean_img,interpolation='linear')
    choi_list.append(resampled_area)

choi_maps=image.concat_imgs(choi_list)
choi_maps.to_filename("choi_atlas_4d.nii.gz")
#just plotting the atlas so we have an idea of what things look like
plotting.plot_roi(atlas_name,colorbar=True)
plt.show()

#make a list of masker objects to loop through later
mask_list=[]
masked_img_data=[]
if 'masked_choi_6.nii.gz' in os.listdir('.'):
    for f in os.listdir('.'):
        if f.startswith('masked_choi'):
            data=input_data.NiftiMasker().fit_transform(f)
            masked_img_data.append(data)

            for img in choi_list:

                mask=input_data.NiftiMasker(mask_img=img,smoothing_fwhm=1.5)
                mask_list.append(mask)
else:
    for img in choi_list:

        mask=input_data.NiftiMasker(mask_img=img,smoothing_fwhm=1.5)
        mask_list.append(mask)
        #make a list of 4d data images relating to each area of the 4d choi atlas

    for i,current_masker in enumerate(mask_list):
        temp_data=current_masker.fit_transform(func_total)
        current_masker.inverse_transform(temp_data).to_filename('masked_choi_%s.nii.gz'%(i))
        masked_img_data.append(temp_data)
```

### Code block 4

```python
def procedure(sub,behavior_df,X,mask_ind,tr_type,te_type,alg):

    svc=alg
    train_subs=[x for x in behavior_df['sub'].unique() if x != sub]
    train_index=behavior_df.index[(
        behavior_df['sub'].isin(train_subs) &
        behavior_df['type'].isin([tr_type]))].tolist()

    test_index=behavior_df.index[(
        behavior_df['sub'].isin([sub]) &
        behavior_df['type'].isin([te_type]))].tolist()

    Y_train=behavior_df.iloc[train_index]
    X_train=X[train_index]

    Y_test=behavior_df.iloc[test_index]
    X_test=X[test_index]
    print("fitting...sub: %s"%(sub))
    svc.fit(X_train,Y_train['feedback'].values)
    acc=svc.score(X=X_test,y=Y_test['feedback'].values)
    scores.append(acc)

    y_true.append(Y_test['feedback'].values)
    y_pred.append(svc.predict(X_test))

    row=['regression','Tr'+tr_type+'_Te'+te_type,mask_ind,sub,acc]
    return([row,y_true,y_pred])
```

### Code block 5

```python
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.svm import SVR
from sklearn.decomposition import PCA
from sklearn import preprocessing

pca=PCA(n_components=0.5)
#setting up an "accuracy dataframe to help organize the accuracies by test, mask , and subject"
columns=['Asana_test','Train_Test','mask','sub','Score']
asana_df=pd.DataFrame(columns=columns)
#setting the classifier object
svc=SVR(C=1,kernel='linear')
Asana_test='regression'
mask_comps=[]
from joblib import Parallel, delayed
import multiprocessing
results=[]
for mask_ind,mask in enumerate(mask_list):
    #everything at this indent is in the same mask
    print("The current area is area",mask_ind)
    #The data already exists remember? Nice now we don't have to wait for it to load on each loop
    X=masked_img_data[mask_ind]
    #X=preprocessing.normalize(X)
    #X=pca.fit_transform(X)
    #print(len(pca.components_))
    mask_comps.append(pca.get_params())
    plotting.plot_roi(roi_img=mask.mask_img,draw_cross=False)
    plt.show()
    for tr_te_ind,tr_test in enumerate(list(itertools.product(['a','i'],repeat=2))):
        #Everything at this indent is on the same Training scheme
        tr_type=tr_test[0]
        te_type=tr_test[1]
        print("Training Type: "+tr_test[0]+" Testing: "+tr_test[1])
        y_true=[]
        y_pred=[]
        scores=[]
        df_list=[]

        num_cores = multiprocessing.cpu_count()

        results_ = Parallel(n_jobs=num_cores)(delayed(procedure)
                                             (sub,behavior_df,X,mask_ind,tr_type,te_type,alg=svc)
                                             for sub in behavior_df['sub'].unique())
        results=[]
        for i in range(len(results_)):
            results.append(results_[i][0])
            y_true.append(results_[i][1])
            y_pred.append(results_[i][2])
        y_true=np.concatenate(np.concatenate(y_true))
        y_pred=np.concatenate(np.concatenate(y_pred))

        results=[float(item[4]) for item in results]
        print np.mean(results)
        print("coef of determination of true and predicted values")
        print(np.square(np.corrcoef(x=y_true,y=y_pred)))
        part_df=pd.DataFrame(results_[2],columns=columns)
        asana_df=asana_df.append(part_df)
        sns.regplot(x=y_true,y=y_pred)
        plt.show()



asana_df.to_csv('Regression_test_r2.tsv',sep='\t')
```
