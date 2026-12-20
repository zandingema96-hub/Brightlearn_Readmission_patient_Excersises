# %% [markdown]
# Predicting 30-Day Patient Readmission
# **Zandile Tracy Ngema | BrightLearn | Programming (Python)**
#
# Executed analysis of the supplied workbook, with aggregate outputs only. This is an academic experiment, not a clinical decision tool.
# To rerun: put the original workbook alongside this notebook or set DATA_PATH to its actual location. Install pandas, openpyxl, numpy, scipy, scikit-learn, matplotlib and seaborn in your Python environment. Run all cells in order. The original workbook is never modified.
# %%
from pathlib import Path
import os, sys, warnings
import numpy as np
import pandas as pd
import scipy
from scipy.stats import chi2_contingency, ttest_ind, mannwhitneyu
import sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, balanced_accuracy_score, brier_score_loss)
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings('ignore', category=FutureWarning)
SEED = 42
sns.set_theme(style='whitegrid', palette=['#22577A','#D97732'])
pd.set_option('display.max_columns', 20)
pd.set_option('display.width', 120)
print('Python:', sys.version.split()[0], '| pandas:', pd.__version__, '| scikit-learn:', sklearn.__version__, '| scipy:', scipy.__version__)
# %% [markdown]
# ## Task 1: Data preprocessing and cleanup
# Audit source types, completeness, duplicates, category validity and numerical ranges. Remove the identifier from predictors because it is not a clinical attribute. Explicitly map the outcome, and preserve the original data. Invalid numeric entries are converted to missing; training-only imputation handles missing predictors. The observed values do not define clinical reference ranges.
# %%
DATA_PATH = Path(os.environ.get('DATA_PATH', '1782395160512_Patient_Readmission.xlsx'))
if not DATA_PATH.exists():
    DATA_PATH = Path('upload') / DATA_PATH.name
if not DATA_PATH.exists():
    raise FileNotFoundError('Set DATA_PATH to the supplied workbook path.')
raw = pd.read_excel(DATA_PATH, sheet_name='Raw Data')
print('Source dimensions:', raw.shape)
print('Column / type / missing / unique')
audit = pd.DataFrame({'dtype': raw.dtypes.astype(str), 'missing': raw.isna().sum(), 'unique': raw.nunique()})
print(audit.to_string())
print('Exact duplicates:', raw.duplicated().sum(), '| Duplicate patient IDs:', raw['Patient ID'].duplicated().sum())
# %%
df = raw.drop_duplicates().copy()
num = ['Age','Length of Stay','Number of Diagnoses','Blood Pressure',
       'Blood Sugar Levels','Previous Admissions']
cat = ['Gender','Admission Type']
bounds = {'Age':(0,120), 'Length of Stay':(0,np.inf),
          'Number of Diagnoses':(0,np.inf), 'Blood Pressure':(0,np.inf),
          'Blood Sugar Levels':(0,np.inf), 'Previous Admissions':(0,np.inf)}
invalid = {}
for c,(lo,hi) in bounds.items():
    v = pd.to_numeric(df[c], errors='coerce')
    bad = (v < lo) | (v > hi) | (df[c].notna() & v.isna())
    if c in ['Blood Pressure','Blood Sugar Levels']:
        bad |= v.eq(0)
    invalid[c] = int(bad.sum())
    df[c] = v.mask(bad)
for c,valid in {'Gender':['Female','Male'],'Admission Type':['Elective','Emergency'],
                'Readmission':['No','Yes']}.items():
    v = df[c].astype('string').str.strip().str.title()
    bad = v.notna() & ~v.isin(valid)
    invalid[c] = int(bad.sum())
    df[c] = v.mask(bad)
df = df.dropna(subset=['Readmission'])
df['Readmission'] = df['Readmission'].map({'No':0,'Yes':1}).astype(int)
print('Invalid values:', invalid)
print('Retained rows:',len(df))
print('Target counts and proportions:')
target_counts = df['Readmission'].value_counts().sort_index()
print(pd.DataFrame({'n':target_counts,'fraction':target_counts/len(df)}).to_string())
X = df[num+cat].copy()
y = df['Readmission'].copy()
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=.20,stratify=y,random_state=SEED)
split = pd.DataFrame({'rows':[len(y_train),len(y_test)],
                      'no':[(y_train==0).sum(),(y_test==0).sum()],
                      'yes':[y_train.sum(),y_test.sum()],
                      'positive rate':[y_train.mean(),y_test.mean()]},index=['Train','Test'])
print(split.to_string())
# %%
def make_preprocessor(numeric=num, categorical=cat, scale=True):
    return ColumnTransformer([
        ('numeric', Pipeline([('impute',SimpleImputer(strategy='median')),
                              ('scale', StandardScaler() if scale else 'passthrough')]), numeric),
        ('category', Pipeline([('impute',SimpleImputer(strategy='most_frequent')),
                               ('encode',OneHotEncoder(handle_unknown='ignore',drop='if_binary',sparse_output=False))]), categorical)
    ], remainder='drop', verbose_feature_names_out=False)
pre = make_preprocessor()
Z_train = pre.fit_transform(X_train)
Z_test = pre.transform(X_test)
encoded = list(pre.get_feature_names_out())
print('Encoded predictors:',encoded)
print('Training means of scaled numeric predictors:', np.round(Z_train[:,:len(num)].mean(axis=0),5))
print('Training SDs of scaled numeric predictors:', np.round(Z_train[:,:len(num)].std(axis=0),5))
print('Encoded train/test shapes:',Z_train.shape,Z_test.shape)
# %% [markdown]
# ## Task 2: Exploratory data analysis
# Descriptive statistics use the cleaned full cohort; analyses that influence selection and modelling below use training data only. Figures display aggregate summaries, not patient-level data. Correlations are descriptive and do not imply causality.
# %%
desc = df[num].describe().T
print(desc.round(3).to_string())
for c in cat:
    counts=pd.crosstab(df[c],df['Readmission'])
    counts['rate']=counts[1]/counts.sum(axis=1)
    print('\n',c,'\n',counts.round(4).to_string())
group_means = df.groupby('Readmission')[num].mean().T
group_means.columns=['No','Yes']
print('\nGroup means:\n',group_means.round(3).to_string())
# %%
fig,ax=plt.subplots(figsize=(6,3.4))
bars=ax.bar(['No','Yes'],target_counts.values,color=['#22577A','#D97732'])
ax.bar_label(bars,labels=[f'{n:,} ({n/len(df):.1%})' for n in target_counts],padding=3)
ax.set(ylabel='Admissions',title='30-day readmission outcome',ylim=(0,max(target_counts)*1.16))
fig.tight_layout(); plt.show()
# %%
fig,axes=plt.subplots(2,3,figsize=(12,6.8))
for c,ax in zip(num,axes.flat):
    ax.hist(df[c],bins=15 if df[c].nunique()>15 else df[c].nunique(),color='#22577A',edgecolor='white')
    ax.set(title=c,ylabel='Frequency')
fig.suptitle('Distribution of numerical predictors'); fig.tight_layout(); plt.show()
# %%
fig,axes=plt.subplots(2,3,figsize=(12,6.8))
for c,ax in zip(num,axes.flat):
    sns.boxplot(data=df,x='Readmission',y=c,ax=ax,hue='Readmission',legend=False)
    ax.set(xlabel='0 = No, 1 = Yes',title=c)
fig.suptitle('Numerical predictors by readmission outcome'); fig.tight_layout(); plt.show()
# %%
corr=df[num+['Readmission']].corr()
print('Pearson correlations with readmission:\n',corr['Readmission'].sort_values(ascending=False).round(4).to_string())
fig,ax=plt.subplots(figsize=(8.8,6.1))
sns.heatmap(corr,annot=True,fmt='.2f',cmap='vlag',center=0,vmin=-1,vmax=1,ax=ax)
ax.set_title('Pearson correlation matrix'); fig.tight_layout(); plt.show()
# %%
fig,axes=plt.subplots(1,2,figsize=(9.5,3.7))
for c,ax in zip(cat,axes):
    t=df.groupby(c)['Readmission'].agg(['mean','size'])
    bars=ax.bar(t.index,100*t['mean'],color='#22577A')
    ax.bar_label(bars,labels=[f'{100*x:.1f}%\n(n={n})' for x,n in zip(t['mean'],t['size'])],padding=3)
    ax.set(title=c,ylabel='Readmission rate (%)',ylim=(0,45))
fig.tight_layout();plt.show()
# %% [markdown]
# ## Task 3: Feature selection and statistical analysis
# Tests are calculated on training data. For categorical variables use Pearson chi-square tests of independence (without continuity correction) and Cramer's V. For numerical variables use Welch's unequal-variance t-test, Mann-Whitney U as a distributional sensitivity check, and Cohen's d. Benjamini-Hochberg controls false discovery rate across the eight primary tests. These are exploratory association tests; no causal claims follow.
# %%
rows=[]
for c in cat:
    t=pd.crosstab(X_train[c],y_train)
    chi,p,dof,expected=chi2_contingency(t,correction=False)
    v=np.sqrt(chi/(t.values.sum()*min(t.shape[0]-1,t.shape[1]-1)))
    rows.append({'feature':c,'test':'Chi-square','statistic':chi,'p':p,'effect':v,'effect type':'Cramer V','MW p':np.nan})
    print(c,'minimum expected count:',round(expected.min(),2))
for c in num:
    a=X_train.loc[y_train==1,c].dropna(); b=X_train.loc[y_train==0,c].dropna()
    stat,p=ttest_ind(a,b,equal_var=False)
    u,mp=mannwhitneyu(a,b,alternative='two-sided')
    pooled=np.sqrt(((len(a)-1)*a.var()+(len(b)-1)*b.var())/(len(a)+len(b)-2))
    rows.append({'feature':c,'test':'Welch t','statistic':stat,'p':p,'effect':(a.mean()-b.mean())/pooled,'effect type':'Cohen d','MW p':mp})
tests=pd.DataFrame(rows).set_index('feature')
p=tests['p'].to_numpy(); order=np.argsort(p); m=len(p)
q_sorted=np.minimum.accumulate((p[order]*m/np.arange(1,m+1))[::-1])[::-1].clip(0,1)
q=np.empty(m); q[order]=q_sorted; tests['BH q']=q
print(tests.round(5).to_string())
# %%
mi=mutual_info_classif(Z_train,y_train,discrete_features=[False]*len(num)+[True]*(len(encoded)-len(num)),random_state=SEED)
mi_rank=pd.Series(mi,index=num+cat,name='mutual information').sort_values(ascending=False)
# RF importance is training-only; it is exploratory and can be biased toward continuous features.
rf_screen=RandomForestClassifier(n_estimators=200,max_depth=5,random_state=SEED,n_jobs=1)
rf_screen.fit(Z_train,y_train)
rf_imp=pd.Series(rf_screen.feature_importances_,index=num+cat,name='RF impurity importance').sort_values(ascending=False)
ranking=pd.concat([mi_rank,rf_imp],axis=1).sort_values('mutual information',ascending=False)
print(ranking.round(5).to_string())
fig,axes=plt.subplots(1,2,figsize=(11,4.6))
for s,ax,title in [(mi_rank,axes[0],'Mutual information'),(rf_imp,axes[1],'Random forest impurity importance')]:
    s.sort_values().plot.barh(ax=ax,color='#22577A'); ax.set_title(title)
fig.tight_layout();plt.show()
# %% [markdown]
# Retain all eight clinically interpretable candidate predictors in the primary model because this is a small feature set and univariate screening may miss interactions. To assess whether a restricted set improves performance without leaking validation observations, compare an alternative pipeline using fold-local SelectKBest (mutual information) during cross-validation. A feature is selected by a fold only using its training subset. Compare all-feature and restricted variants on the same folds.
# %%
from sklearn.feature_selection import SelectKBest
from functools import partial
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
def mi_score(a,b):
    return mutual_info_classif(a,b,discrete_features=[False]*len(num)+[True]*(a.shape[1]-len(num)),random_state=SEED)
def pipeline(model,scale=True,select='passthrough'):
    return Pipeline([('prep',make_preprocessor(scale=scale)),('select',select),('clf',model)])
# Fold-local comparison; score by AUC, which measures ranking rather than majority-class accuracy.
from sklearn.model_selection import cross_val_score
feature_comparison=[]
for k in [4,6,'all']:
    selector='passthrough' if k=='all' else SelectKBest(score_func=mi_score,k=k)
    estimator=pipeline(LogisticRegression(max_iter=1000,random_state=SEED),select=selector)
    scores=cross_val_score(estimator,X_train,y_train,cv=cv,scoring='roc_auc',n_jobs=1)
    feature_comparison.append([str(k),scores.mean(),scores.std()])
feature_comparison=pd.DataFrame(feature_comparison,columns=['features','CV mean AUC','CV SD'])
print(feature_comparison.round(4).to_string(index=False))
# %% [markdown]
# ## Task 4: Model development and tuning
# A dummy classifier provides the majority-class baseline. Logistic regression models log odds; decision trees learn nonlinear rules; random forests average multiple trees. Fit preprocessing inside each fold. Optimise mean validation ROC-AUC on five stratified folds; the test set remains untouched during tuning. Class weighting is a candidate rather than a mandatory correction for imbalance.
# %%
models={
 'Baseline':(DummyClassifier(strategy='most_frequent'),{},True),
 'Logistic regression':(LogisticRegression(max_iter=2000,random_state=SEED),{'clf__C':[.01,.1,1,10],'clf__class_weight':[None,'balanced']},True),
 'Decision tree':(DecisionTreeClassifier(random_state=SEED),{'clf__max_depth':[2,4,6,None],'clf__min_samples_leaf':[5,20,50],'clf__class_weight':[None,'balanced']},False),
 'Random forest':(RandomForestClassifier(random_state=SEED,n_estimators=120,n_jobs=1),{'clf__max_depth':[3,6,None],'clf__min_samples_leaf':[5,20],'clf__class_weight':[None,'balanced']},False)}
searches={};cv_rows=[]
for name,(model,grid,scale) in models.items():
    search=GridSearchCV(pipeline(model,scale),grid,scoring='roc_auc',cv=cv,n_jobs=1,return_train_score=True,refit=True)
    search.fit(X_train,y_train)
    searches[name]=search
    i=search.best_index_
    cv_rows.append([name,search.best_score_,search.cv_results_['std_test_score'][i],search.cv_results_['mean_train_score'][i],str(search.best_params_)])
cv_results=pd.DataFrame(cv_rows,columns=['Model','CV AUC','CV SD','CV train AUC','Best parameters']).set_index('Model')
print(cv_results.to_string())
best_name=cv_results.loc[cv_results.index!='Baseline','CV AUC'].idxmax()
best=searches[best_name].best_estimator_
print('\nSelected model by training CV:',best_name)
# %% [markdown]
# ## Task 5: Model evaluation and testing
# Compare threshold-0.50 predictions on the held-out set, using positive class Yes. Precision is the share of positive alerts that are correct; recall is the share of readmissions detected. F1 balances precision and recall. ROC-AUC measures ranking; average precision summarises the precision-recall curve. A 0.50 AUC is chance ranking, not 50% accuracy.
# %%
def metrics(y_true,prob,threshold=.5):
    pred=(prob>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y_true,pred,labels=[0,1]).ravel()
    return {'Accuracy':accuracy_score(y_true,pred),'Precision':precision_score(y_true,pred,zero_division=0),
            'Recall':recall_score(y_true,pred,zero_division=0),'F1':f1_score(y_true,pred,zero_division=0),
            'ROC AUC':roc_auc_score(y_true,prob),'AP':average_precision_score(y_true,prob),
            'Balanced acc':balanced_accuracy_score(y_true,pred),'Brier':brier_score_loss(y_true,prob),
            'TN':tn,'FP':fp,'FN':fn,'TP':tp}
probs={name:s.best_estimator_.predict_proba(X_test)[:,1] for name,s in searches.items()}
results=pd.DataFrame({name:metrics(y_test,p) for name,p in probs.items()}).T
print(results.round(4).to_string())
print('\nSelected model classification report at 0.50:\n',classification_report(y_test,(probs[best_name]>=.5).astype(int),zero_division=0))
# %%
fig,axes=plt.subplots(2,2,figsize=(8,7))
for (name,p),ax in zip(probs.items(),axes.flat):
    cm=confusion_matrix(y_test,p>=.5,labels=[0,1])
    sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',cbar=False,ax=ax,xticklabels=['No','Yes'],yticklabels=['No','Yes'])
    ax.set(title=name,xlabel='Predicted',ylabel='Actual')
fig.tight_layout();plt.show()
# %%
fig,axes=plt.subplots(1,2,figsize=(11,4.5))
for name,p in probs.items():
    fpr,tpr,_=roc_curve(y_test,p)
    precision,recall,_=precision_recall_curve(y_test,p)
    axes[0].plot(fpr,tpr,label=f'{name} ({results.loc[name,"ROC AUC"]:.3f})')
    axes[1].plot(recall,precision,label=f'{name} ({results.loc[name,"AP"]:.3f})')
axes[0].plot([0,1],[0,1],'--',color='gray');axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title='ROC curves (AUC)')
axes[1].axhline(y_test.mean(),ls='--',color='gray');axes[1].set(xlabel='Recall',ylabel='Precision',title='Precision-recall curves (AP)')
for ax in axes:ax.legend(fontsize=8,loc='best')
fig.tight_layout();plt.show()
# %%
# Illustrative operating threshold: maximise F1 using training out-of-fold predictions only.
# Hyperparameters were selected using these training observations, so OOF performance may be optimistic.
oof=cross_val_predict(best,X_train,y_train,cv=cv,method='predict_proba',n_jobs=1)[:,1]
thresholds=np.round(np.arange(.10,.91,.01),2)
threshold_table=pd.DataFrame([{'threshold':t,**metrics(y_train,oof,t)} for t in thresholds])
chosen=float(threshold_table.loc[threshold_table['F1'].idxmax(),'threshold'])
threshold_results=pd.DataFrame({'0.50 default':metrics(y_test,probs[best_name],.5),
                                f'{chosen:.2f} OOF F1':metrics(y_test,probs[best_name],chosen)}).T
print('Chosen threshold:',chosen)
print(threshold_results.round(4).to_string())
fig,ax=plt.subplots(figsize=(7.2,3.9))
for c in ['F1','Precision','Recall']:
    ax.plot(thresholds,threshold_table[c],label=c)
ax.axvline(chosen,color='gray',ls='--',label=f'Chosen {chosen:.2f}')
ax.set(xlabel='Probability threshold',ylabel='Training OOF score',title='Threshold choice (training only)',ylim=(0,1.03))
ax.legend();fig.tight_layout();plt.show()
# %%
# Overfitting and uncertainty: training fit vs cross-validation vs test AUC.
overfit=pd.DataFrame({'Train fit AUC':{name:roc_auc_score(y_train,s.best_estimator_.predict_proba(X_train)[:,1]) for name,s in searches.items()},
                      'CV AUC':cv_results['CV AUC'],'Test AUC':results['ROC AUC']})
overfit['Train-test gap']=overfit['Train fit AUC']-overfit['Test AUC']
print(overfit.round(4).to_string())
rng=np.random.default_rng(SEED); p=probs[best_name]; yarr=y_test.to_numpy()
boot=[]
for _ in range(1000):
    i=rng.integers(0,len(yarr),len(yarr))
    if len(np.unique(yarr[i]))==2: boot.append(roc_auc_score(yarr[i],p[i]))
ci=np.percentile(boot,[2.5,97.5])
print(f'{best_name} test AUC 95% bootstrap interval: {ci[0]:.3f} to {ci[1]:.3f}')
# Held-out permutation importance is post-hoc interpretation only, never used for model selection.
pi=permutation_importance(best,X_test,y_test,scoring='roc_auc',n_repeats=20,random_state=SEED,n_jobs=1)
perm=pd.Series(pi.importances_mean,index=X_test.columns).sort_values(ascending=False)
print('Held-out permutation importance (mean AUC decrease):\n',perm.round(5).to_string())
# %% [markdown]
# Educational conclusion: verify discrimination, class imbalance, and consequences of missed cases and false alarms before recommending a model. The threshold comparison is an illustrative research decision, not a clinical cutoff. There are no dates or sites in the workbook; the brief specifies blood pressure in mmHg and blood sugar in mg/dL; external validation, outcome verification, fairness assessment, privacy protection and clinician oversight would be prerequisites for practical use.
# %% [markdown]
# ## Supplementary evidence for Tasks 1–5
# The brief specifies additional audit tables, categorical counts, diagnosis/prior-admission rates, an untuned comparison and a learning curve. The first five teaching rows are previewed without their identifier. The source brief specifies blood pressure in mmHg and blood sugar in mg/dL.
# %%
print('First five teaching rows (identifier excluded):')
print(raw.drop(columns='Patient ID').head().to_string(index=False))
print('\nDescriptive statistics (all raw fields):')
print(raw.describe(include='all').round(3).to_string())
print('\nUnique categorical values:')
for c in cat+['Readmission']: print(c,sorted(raw[c].unique()))
before_after = pd.DataFrame({'Raw':[len(raw),raw.shape[1],raw.isna().sum().sum(),raw.duplicated().sum(),raw['Patient ID'].duplicated().sum()],
                             'Cleaned':[len(df),df.shape[1],df.isna().sum().sum(),df.duplicated().sum(),df['Patient ID'].duplicated().sum()]},
                            index=['Rows','Columns','Missing cells','Exact duplicate rows','Duplicate IDs'])
print('\nBefore and after:\n',before_after.to_string())
iqr_check=[]
for c in num:
    q1,q3=df[c].quantile([.25,.75]); iqr=q3-q1
    iqr_check.append([c,q1-1.5*iqr,q3+1.5*iqr,int(((df[c]<q1-1.5*iqr)|(df[c]>q3+1.5*iqr)).sum())])
iqr_check=pd.DataFrame(iqr_check,columns=['Feature','Lower fence','Upper fence','Outliers']).set_index('Feature')
print('\nIQR outliers:\n',iqr_check.round(2).to_string())
# %%
fig,axes=plt.subplots(1,2,figsize=(9.5,3.5))
for c,ax in zip(cat,axes):
    counts=df[c].value_counts(); bars=ax.bar(counts.index,counts,color='#22577A')
    ax.bar_label(bars,padding=3);ax.set(title=c,ylabel='Admission count',ylim=(0,max(counts)*1.15))
fig.tight_layout();plt.show()
# %%
fig,axes=plt.subplots(1,2,figsize=(9.5,3.7))
rates={}
for c,ax in zip(['Number of Diagnoses','Previous Admissions'],axes):
    rate=df.groupby(c)['Readmission'].agg(['mean','size']);rates[c]=rate
    ax.plot(rate.index,100*rate['mean'],marker='o',color='#22577A')
    ax.axhline(100*y.mean(),ls='--',color='gray',label='Overall rate')
    ax.set(xlabel=c,ylabel='Readmission rate (%)',title='Outcome by '+c.lower(),xticks=rate.index)
    ax.legend(fontsize=8)
    print(c,'\n',rate.round(4).to_string())
fig.tight_layout();plt.show()
# %%
# Untuned comparator with the same fixed folds and preprocessing.
untuned_models={'Logistic regression':LogisticRegression(max_iter=2000,random_state=SEED),
                'Decision tree':DecisionTreeClassifier(random_state=SEED),
                'Random forest':RandomForestClassifier(n_estimators=120,random_state=SEED,n_jobs=1)}
untuned_rows=[]
for name,m in untuned_models.items():
    score=cross_val_score(pipeline(m,scale=name=='Logistic regression'),X_train,y_train,cv=cv,scoring='roc_auc',n_jobs=1)
    untuned_rows.append([name,score.mean(),score.std(),cv_results.loc[name,'CV AUC'],cv_results.loc[name,'CV AUC']-score.mean()])
untuned=pd.DataFrame(untuned_rows,columns=['Model','Untuned CV AUC','Untuned SD','Tuned CV AUC','Difference']).set_index('Model')
print(untuned.round(4).to_string())
# %%
from sklearn.model_selection import learning_curve
sizes,tr_scores,va_scores=learning_curve(best,X_train,y_train,cv=cv,scoring='roc_auc',train_sizes=[.2,.4,.6,.8,1.0],shuffle=True,random_state=SEED,n_jobs=1)
learning=pd.DataFrame({'Training rows per fold':sizes,'Train AUC':tr_scores.mean(axis=1),'Validation AUC':va_scores.mean(axis=1),'Validation SD':va_scores.std(axis=1)})
print(learning.round(4).to_string(index=False))
fig,ax=plt.subplots(figsize=(7.2,3.9))
ax.plot(sizes,tr_scores.mean(axis=1),marker='o',label='Training AUC')
ax.plot(sizes,va_scores.mean(axis=1),marker='o',label='Validation AUC')
ax.fill_between(sizes,va_scores.mean(axis=1)-va_scores.std(axis=1),va_scores.mean(axis=1)+va_scores.std(axis=1),alpha=.16)
ax.axhline(.5,ls='--',color='gray');ax.set(xlabel='Training records per fold',ylabel='ROC-AUC',title='Learning curve: '+best_name)
ax.legend();fig.tight_layout();plt.show()
# %% [markdown]
# ## Final findings
# The decision tree achieved test ROC-AUC of approximately 0.524, with substantial uncertainty around chance-level ranking. A majority-class baseline produced higher accuracy but zero recall; the tree detected some positive cases at the cost of many false alerts. The low illustrative F1 threshold detects more positive cases while alerting almost every patient. These results do not support clinical deployment. Retain the eight predictors for academic comparison, exclude the identifier, verify the data and conduct prospective validation before considering practical use.
