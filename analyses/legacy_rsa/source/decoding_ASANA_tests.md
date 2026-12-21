# Earlier decoding archive: ASANA tests.ipynb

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
    print(current_df.iloc[0])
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
for img in choi_list:

    mask=input_data.NiftiMasker(mask_img=img)
    mask_list.append(mask)
#make a list of 4d data images relating to each area of the 4d choi atlas
masked_img_data=[]
for current_masker in mask_list:
    masked_img_data.append(current_masker.fit_transform(func_total))
```

### Code block 4

```python
#importing a few things I forgot earlier
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.svm import SVC
#setting up an "accuracy dataframe to help organize the accuracies by test, mask , and subject"
columns=['Asana_test','Train_Test','mask','sub','Accuracy']
asana_df=pd.DataFrame(columns=columns)
#setting the classifier object
svc=SVC(C=0.001,kernel='linear',class_weight='balanced')
all_cm=[]

# The loop starts with Asana Test-> Area -> Train_Test scheme -> Subject
# Using itertools to loop through all of the combinations 1v2,1v3,1v4,2v3,2v4,3v4
for test in list(itertools.combinations(['1','2','3','4'],2)):
    #Everythin in this indent is in the same test
    print("The current Test is classifying feedbacks levels", test[0],test[1])
    mask_cm=[]
    for mask_ind,mask in enumerate(mask_list):
        #everything at this indent is in the same mask
        print("The current area is area",mask_ind)
        #The data already exists remember? Nice now we don't have to wait for it to load on each loop
        X=masked_img_data[mask_ind]
        plotting.plot_roi(roi_img=mask.mask_img_,draw_cross=False)
        plt.show()
        tr_cm=[]
        for tr_te_ind,tr_test in enumerate(list(itertools.product(['a','i'],repeat=2))):
            #Everything at this indent is on the same Training scheme
            tr_type=tr_test[0]
            te_type=tr_test[1]
            print("Training Type: "+tr_test[0]+" Testing: "+tr_test[1])
            y_true=[]
            y_pred=[]

            scores=[]
            df_list=[]
            for sub in behavior_df['sub'].unique():
                #Everything her is the same subject fold
                train_subs=[x for x in behavior_df['sub'].unique() if x != sub]
                train_index=behavior_df.index[(
                    behavior_df['sub'].isin(train_subs) &
                    behavior_df['quantile'].isin([test[0],test[1]]) &
                    behavior_df['type'].isin([tr_type]))].tolist()

                test_index=behavior_df.index[(
                    behavior_df['sub'].isin([sub]) &
                    behavior_df['quantile'].isin([test[0],test[1]])&
                    behavior_df['type'].isin([te_type]))].tolist()

                Y_train=behavior_df.iloc[train_index]
                X_train=X[train_index]

                Y_test=behavior_df.iloc[test_index]
                X_test=X[test_index]

                svc.fit(X_train,Y_train['quantile'].values)
                acc=svc.score(X_test,Y_test['quantile'].values)
                scores.append(acc)

                y_true.append(Y_test['quantile'].values)
                y_pred.append(svc.predict(X_test))

                row=[test[0]+'v'+test[1],'Tr'+tr_type+'_Te'+te_type,mask_ind,sub,acc]
                df_list.append(row)
            print np.mean(scores)
            part_df=pd.DataFrame(df_list,columns=columns)
            asana_df=asana_df.append(part_df)
            tr_cm.append(confusion_matrix(y_true=np.concatenate(y_true),y_pred=np.concatenate(y_pred)))
            print tr_cm[tr_te_ind]
            sns.heatmap(tr_cm[tr_te_ind],annot=True, cmap="YlGnBu")
            plt.show()
        mask_cm.append(tr_cm)
    all_cm.append(mask_cm)
    plt_data=asana_df[asana_df['Asana_test']==test[0]+'v'+test[1]]
    sns.barplot(x="Train_Test",y="Accuracy",hue="mask",data=plt_data)
    plt.show()


asana_df.to_csv('Asana_test_acc2.tsv','sep=\t')
```

### Code block 5

```python
asana_df.to_csv('Asana_test_acc.tsv',sep='\t')
```
