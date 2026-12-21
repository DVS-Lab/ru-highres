# Archived source: Obj prob inf

Historical study code, not an executable workflow. See [provenance and redactions](../README.md).

## Obj_prob_inf.ipynb

### Code block 1

```python
import os
import pandas as pd
import pandas.core.algorithms as algos
import numpy as np
```

### Code block 2

```python
subject = private_list
dirname = os.path.dirname('<PROJECT>/derivatives/fsl/')
#subject = private_list
df_wsls_run1 = pd.DataFrame()
df_wsls_run2 = pd.DataFrame()
match_list = []
for sub in subject:
    print(sub)
    # combine run01 and run02
    run01 = os.path.join('<PROJECT>/EVfiles','sub-'+str(sub),'func/sub-'+str(sub)+'_task-inf_run-01_events.tsv')
    run02 = os.path.join('<PROJECT>/EVfiles','sub-'+str(sub),'func/sub-'+str(sub)+'_task-inf_run-02_events.tsv')
    df_run01 = pd.read_csv(run01, sep = '\t')
    len_run01 = df_run01.shape[0]
    # print(len_run01)
    df_run02 = pd.read_csv(run02, sep = '\t')
    len_run02 = df_run02.shape[0]
    # print(len_run02)

    df_prob = pd.DataFrame()
    n = 0
    run = [df_run01, df_run02]
    for r in run:
        df = r
        # skip missed trials
        l = []
        for i, row in enumerate(df['trial_type']):
            if row == 'missed_trial':
                l.append(i)
        df_new = df.drop(l)

        # count feedbacks
        number = []
        prob = []
        d = dict()

        for i, j in zip(*[iter(df_new['trial_type'])] * 2):
            key = i[-1]+j[-1]

            # objective probability
            if key == "1D":
                obj_prob = 4
            elif key == '1K':
                obj_prob = 3
            elif key == '1X':
                obj_prob = 2
            elif key == '1Z':
                obj_prob = 1
            elif key == "2D":
                obj_prob = 3
            elif key == '2K':
                obj_prob = 2
            elif key == '2X':
                obj_prob = 1
            elif key == '2Z':
                obj_prob = 4
            elif key == "3D":
                obj_prob = 2
            elif key == '3K':
                obj_prob == 1
            elif key == '3X':
                obj_prob = 4
            elif key == '3Z':
                obj_prob = 3
            prob.extend([obj_prob,obj_prob])
#         print(d)

        df_new['objective_prob'] = prob
        if n == 0:
#             df_new['run'] = 'run1'
#             df_new['obj_prob_run'] = df_new['objective_prob'].astype(str) + '_' + df_new['run']
            df_choice = df_new[df_new['trial_type'].str.contains("choice")]
            df_choice['match'] = df_choice.trial_type.eq(df_choice.trial_type.shift())
            df_choice["match"] = df_choice["match"].astype(int)
            df_choice = df_choice[['objective_prob','match']]
            df_wsls_run1 = df_wsls_run1.append(df_choice)
            print(df_wsls_run1)
        elif n == 1:
#             df_new['run'] = 'run2'
#             df_new['obj_prob_run'] = df_new['objective_prob'].astype(str) + '_' + df_new['run']
            df_choice = df_new[df_new['trial_type'].str.contains("choice")]
            df_choice['match'] = df_choice.trial_type.eq(df_choice.trial_type.shift())
            df_choice["match"] = df_choice["match"].astype(int)
            df_choice = df_choice[['objective_prob','match']]
            df_wsls_run2 = df_wsls_run2.append(df_choice)
            print(df_wsls_run2)

#         df_fb = df_new[df_new['trial_type'].str.contains("feedback")]
#         df_fb['trial_type'] = 'feedback_quartile_' + df_fb['objective_prob'].astype(str)
#         df_choice = df_new[df_new['trial_type'].str.contains("choice")]
#         df_misses = df[df['trial_type'].str.contains("missed_trial")]
#         #print(df_misses)
#         df_final_obj = pd.concat([df_fb, df_choice,df_misses])
#         df_out_obj = df_final_obj[['onset','duration','trial_type','response_time','run']]
#         df_out_obj = df_out_obj.sort_index()
#         out_filename1 = '<PROJECT>/EVfiles/sub-'+str(sub)+'/quartile_obj_run1.tsv'
#         out_filename2 = '<PROJECT>/EVfiles/sub-'+str(sub)+'/quartile_obj_run2.tsv'
#         if n == 0:
#             df_out_obj.to_csv(out_filename1, index=None, sep='\t')
#         elif n == 1:
#             df_out_obj.to_csv(out_filename2, index=None, sep='\t')
        n = n + 1
        #print(df_out_obj)



# pd.set_option('display.max_rows', 1000)
# wsls_run1 = df_wsls_run1.groupby(['objective_prob']).mean()
# wsls_run2 = df_wsls_run2.groupby(['objective_prob']).mean()
# print(wsls_run1)
# print(wsls_run2)
```

### Code block 3

```python
import seaborn as sns
sns.set_theme(style="whitegrid")
ax = sns.barplot(x="objective_prob", y="match", data=df_wsls_run1)
```

### Code block 4

```python
sns.set_theme(style="whitegrid")
ax = sns.barplot(x="objective_prob", y="match", data=df_wsls_run2)
```
