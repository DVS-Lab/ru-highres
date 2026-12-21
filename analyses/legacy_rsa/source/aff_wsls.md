# Archived source: aff wsls

Historical study code, not an executable workflow. See [provenance and redactions](../README.md).

## aff_wsls.ipynb

### Code block 1

```python
import os
import pandas as pd
import pandas.core.algorithms as algos
import numpy as np
from statsmodels.formula.api import ols
import statsmodels.api as sm
```

### Code block 2

```python
subject = private_list
dirname = os.path.dirname('<PROJECT>/derivatives/fsl/')
#subject = private_list
df_wsls_run1 = pd.DataFrame()
df_wsls_run2 = pd.DataFrame()

for sub in subject:
#     print(sub)
    # combine run01 and run02
    run01 = os.path.join('<PROJECT>/EVfiles','sub-'+str(sub),'func/sub-'+str(sub)+'_task-aff_run-01_events.tsv')
    run02 = os.path.join('<PROJECT>/EVfiles','sub-'+str(sub),'func/sub-'+str(sub)+'_task-aff_run-02_events.tsv')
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
        aff = []
        for i, j in zip(*[iter(df_new['trial_type'])] * 2):
            v = j[-1]
            aff.extend([v,v])
        df_new['aff'] = aff
#         print(df_new)
        if n == 0:
            df_choice = df_new[df_new['trial_type'].str.contains("choice")]
            df_choice['match'] = df_choice.trial_type.eq(df_choice.trial_type.shift())
            df_choice["match"] = df_choice["match"].astype(int)
            df_choice = df_choice[['aff','match']]
            df_wsls_run1 = df_wsls_run1.append(df_choice)
#             print(df_wsls_run1)
        elif n == 1:
            df_choice = df_new[df_new['trial_type'].str.contains("choice")]
            df_choice['match'] = df_choice.trial_type.eq(df_choice.trial_type.shift())
            df_choice["match"] = df_choice["match"].astype(int)
            df_choice = df_choice[['aff','match']]
            df_wsls_run2 = df_wsls_run2.append(df_choice)
#             print(df_wsls_run2)
        n = n + 1

wsls_run1 = df_wsls_run1.groupby(['aff']).mean()
wsls_run2 = df_wsls_run2.groupby(['aff']).mean()
print(wsls_run1)
print(wsls_run2)
```

### Code block 3

```python
import seaborn as sns
sns.set_theme(style="whitegrid")
ax = sns.barplot(x="aff", y="match", data=df_wsls_run1)
```

### Code block 4

```python
sns.set_theme(style="whitegrid")
ax = sns.barplot(x="aff", y="match", data=df_wsls_run2)
```

### Code block 5

```python
model = ols('match ~ aff', data = df_wsls_run1).fit()
anova_table = sm.stats.anova_lm(model, typ = 2)
anova_table
```
