# Archived source: Subj prob inf

Historical study code, not an executable workflow. See [provenance and redactions](../README.md).

## Subj_prob_inf.ipynb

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
def pct_rank_qcut(series, n):
    edges = pd.Series([float(i) / n for i in range(n + 1)])
    f = lambda x: (edges >= x).argmax()
    return series.rank(pct=1).apply(f)
```

### Code block 3

```python
subject = private_list
dirname = os.path.dirname('<PROJECT>/derivatives/fsl/')
#subject = private_list
df_wsls_run1 = pd.DataFrame()
df_wsls_run2 = pd.DataFrame()
match_list = []

for sub in subject:
#     print(sub)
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
    p = dict()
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
        if n == 0:
            for i, j in zip(*[iter(df_new['trial_type'])] * 2):
                key = i[-1]+j[-1]
                if key not in d:
                    d[key] = 1
                else:
                    d[key] += 1

                v = d[key]
                number.extend([v,v])
            df_new['number']=number
            #df_new['subj_prob'] = pd.qcut(df_new['number'],q = 4, labels = False, duplicates = 'drop')
            df_new['subj_prob'] = pct_rank_qcut(df_new['number'],4)
            pd.set_option("display.max_rows", None, "display.max_columns", None)
#             df_new = df_new.sort_values(by=['number','onset'])
#             print(df_new)

            #wsls
            df_choice = df_new[df_new['trial_type'].str.contains("choice")]
            df_choice['match'] = df_choice.trial_type.eq(df_choice.trial_type.shift())
            df_choice["match"] = df_choice["match"].astype(int)
            df_choice = df_choice[['subj_prob','match']]
            df_wsls_run1 = df_wsls_run1.append(df_choice)

            for x, y, z1,z2 in zip(*[iter(df_new['trial_type'])] * 2, *[iter(df_new['subj_prob'])] * 2):
                key = x[-1]+y[-1]
                p[key] = z1

        if n == 1:
            for i, j in zip(*[iter(df_new['trial_type'])] * 2):
                key = i[-1]+j[-1]
                if key not in p:
                    if key not in d:
                        d[key] = 1
                    else:
                        d[key] += 1
                else:
                    if p[key] == 1:
                        if key not in d:
                            d[key] = 1
                        else:
                            d[key] += 1
                    elif p[key] == 2:
                        if key not in d:
                            d[key] = 2
                        else:
                            d[key] += 1
                    elif p[key] == 3:
                        if key not in d:
                            d[key] = 3
                        else:
                            d[key] += 1
                    elif p[key] == 4:
                        if key not in d:
                            d[key] = 4
                        else:
                            d[key] += 1

                v = d[key]
                number.extend([v,v])
            df_new['number']=number
            #df_new['subj_prob'] = pd.qcut(df_new['number'],q = 4, labels = False)
            df_new['subj_prob'] = pct_rank_qcut(df_new['number'],4)
            pd.set_option("display.max_rows", None, "display.max_columns", None)
#             df_new = df_new.sort_values(by=['number','onset'])
#             print(df_new)
            df_choice = df_new[df_new['trial_type'].str.contains("choice")]
            df_choice['match'] = df_choice.trial_type.eq(df_choice.trial_type.shift())
            df_choice["match"] = df_choice["match"].astype(int)
            df_choice = df_choice[['subj_prob','match']]
            df_wsls_run2 = df_wsls_run2.append(df_choice)


        df_fb = df_new[df_new['trial_type'].str.contains("feedback")]
        df_fb['trial_type'] = 'feedback_quartile_' + df_fb['subj_prob'].astype(str)
        df_choice = df_new[df_new['trial_type'].str.contains("choice")]
        df_misses = df[df['trial_type'].str.contains("missed_trial")]
        #print(df_misses)
        df_final_obj = pd.concat([df_fb, df_choice,df_misses])
        df_out_obj = df_final_obj[['onset','duration','trial_type','response_time']]
        df_out_obj = df_out_obj.sort_index()
#         print(df_out_obj)
#         out_filename1 = '<PROJECT>/EVfiles/sub-'+str(sub)+'/quartile_subj_run1.tsv'
#         out_filename2 = '<PROJECT>/EVfiles/sub-'+str(sub)+'/quartile_subj_run2.tsv'
#         if n == 0:
#             df_out_obj.to_csv(out_filename1, index=None, sep='\t')
#         elif n == 1:
#             df_out_obj.to_csv(out_filename2, index=None, sep='\t')
        n = n + 1
# print(df_wsls_run1)
# print(df_wsls_run2)
wsls_run1 = df_wsls_run1.groupby(['subj_prob']).mean()
wsls_run2 = df_wsls_run2.groupby(['subj_prob']).mean()
print(wsls_run1)
print(wsls_run2)

df_wsls = pd.concat([df_wsls_run1, df_wsls_run2])
wsls = df_wsls.groupby(['subj_prob']).mean()
print(wsls)
```

### Code block 4

```python
import seaborn as sns
sns.set_theme(style="whitegrid")
ax = sns.barplot(x="subj_prob", y="match", data=df_wsls_run1)
```

### Code block 5

```python
sns.set_theme(style="whitegrid")
ax = sns.barplot(x="subj_prob", y="match", data=df_wsls_run2)
```

### Code block 6

```python
sns.set_theme(style="whitegrid")
ax = sns.barplot(x="subj_prob", y="match", data=df_wsls)
```

### Code block 7

```python
model = ols('match ~ subj_prob', data = df_wsls).fit()
anova_table = sm.stats.anova_lm(model, typ = 2)
anova_table
```

### Code block 8

```python
model_twoway = ols('match ~ C(subj_prob_aff) + C(subj_prob_inf) + C(subj_prob_aff):C(subj_prob_inf)', data=df).fit()
sm.stats.anova_lm(model_two_way, typ=2)
```

### Code block 9

```python
from bioinfokit.analys import stat
res = stat()
res.tukey_hsd(df_wsls, res_var = "match", xfac_var = "subj_prob", anova_model = "match ~ subj_prob")
res.tukey_summary
```
