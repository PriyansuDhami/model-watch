"""Group-held-out acoustic regression and reference/current drift diagnostics."""
from pathlib import Path
import hashlib,json,urllib.request,zipfile
import numpy as np
import pandas as pd
import joblib
from scipy.stats import ks_2samp
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error
from sklearn.dummy import DummyRegressor

FEATURES=['frequency','angle','chord','velocity','thickness']
URL='https://archive.ics.uci.edu/static/public/291/airfoil+self+noise.zip'
SCHEMA_HASH=hashlib.sha256(','.join(FEATURES).encode()).hexdigest()

def drift(reference,current):
    reference=np.asarray(reference,dtype=float);current=np.asarray(current,dtype=float)
    if reference.ndim!=2 or current.ndim!=2 or reference.shape[1]!=5 or current.shape[1]!=5:raise ValueError('Expected five features')
    if len(current)<30 or len(reference)<30 or not np.isfinite(reference).all() or not np.isfinite(current).all():raise ValueError('Need at least 30 finite rows per window')
    results={}
    for j,name in enumerate(FEATURES):
        r=reference[:,j];c=current[:,j];test=ks_2samp(r,c)
        edges=np.unique(np.quantile(r,np.linspace(0,1,11)));edges[0]=-np.inf;edges[-1]=np.inf
        if len(edges)<2:edges=np.asarray([-np.inf,np.inf])
        a=np.histogram(r,bins=edges)[0]/len(r);b=np.histogram(c,bins=edges)[0]/len(c)
        a=np.maximum(a,1e-6);b=np.maximum(b,1e-6)
        a=a/a.sum();b=b/b.sum()
        results[name]={'ks_statistic':float(test.statistic),'p_value':float(test.pvalue),
            'psi':float(np.sum((b-a)*np.log(b/a))),
            'outside_reference_range_fraction':float(((c<r.min())|(c>r.max())).mean()),
            'flag':bool(test.pvalue<.01/5 and test.statistic>.2)}
    return {'features':results,'any_flag':any(x['flag'] for x in results.values()),
            'policy':'KS p<0.01/5 plus statistic>0.2; PSI descriptive; input shift is not model performance loss'}

def run():
    root=Path(__file__).parent;raw=root/'data/raw';raw.mkdir(parents=True,exist_ok=True)
    archive=raw/'airfoil.zip'
    if not archive.exists():archive.write_bytes(urllib.request.urlopen(URL,timeout=60).read())
    with zipfile.ZipFile(archive) as z:
        name=next(n for n in z.namelist() if n.endswith('.dat'))
        import io
        data=pd.read_csv(io.BytesIO(z.read(name)),sep=r'\s+',header=None,names=FEATURES+['target'])
    if not np.isfinite(data.to_numpy()).all():raise ValueError('Dataset contains nonfinite data')
    # Hold complete physical configurations together; frequency sweeps from the
    # same configuration must not be randomly scattered between partitions.
    groups=data[['angle','chord','velocity','thickness']].astype(str).agg('|'.join,axis=1)
    dev,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(data,groups=groups))
    ti,vi=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=43).split(data.iloc[dev],groups=groups.iloc[dev]))
    train=dev[ti];val=dev[vi]
    assert not set(groups.iloc[train])&set(groups.iloc[val])
    assert not set(groups.iloc[dev])&set(groups.iloc[test])
    candidates={'mean':DummyRegressor(),'forest':RandomForestRegressor(n_estimators=150,min_samples_leaf=2,random_state=42,n_jobs=2),
        'hist_gradient':HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,early_stopping=False,random_state=42)}
    scores={}
    for name,m in candidates.items():
        m.fit(data.iloc[train][FEATURES],data.iloc[train].target)
        scores[name]=float(mean_absolute_error(data.iloc[val].target,m.predict(data.iloc[val][FEATURES])))
    selected=min(scores,key=scores.get);model=candidates[selected]
    model.fit(data.iloc[dev][FEATURES],data.iloc[dev].target)
    p=model.predict(data.iloc[test][FEATURES]);actual=data.iloc[test].target
    reference=data.iloc[train][FEATURES].to_numpy()
    # Controlled replay isolates the monitoring mechanism from test labels.
    rng=np.random.default_rng(42);current=reference[rng.choice(len(reference),min(300,len(reference)),replace=False)].copy()
    unchanged=drift(reference,current);shifted=current.copy();shifted[:,0]*=3
    injected=drift(reference,shifted)
    result={'dataset_rows':len(data),'physical_configuration_groups':int(groups.nunique()),'train_rows':len(train),'validation_rows':len(val),'test_rows':len(test),
        'split':'group-disjoint physical configurations; no claim of temporal deployment validation',
        'validation_mae':scores,'selected':selected,'test_mae_db':float(mean_absolute_error(actual,p)),
        'test_rmse_db':float(np.sqrt(mean_squared_error(actual,p))),
        'test_mean_baseline_mae_db':float(mean_absolute_error(actual,np.repeat(data.iloc[dev].target.mean(),len(test)))),
        'schema_hash':SCHEMA_HASH,'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
        'unchanged_replay':unchanged,'synthetic_frequency_shift_replay':injected}
    artifacts=root/'artifacts';artifacts.mkdir(exist_ok=True)
    joblib.dump({'model':model,'reference':reference,'version':'0.1.0','features':FEATURES,'schema_hash':SCHEMA_HASH},artifacts/'model.joblib')
    reports=root/'reports';reports.mkdir(exist_ok=True)
    (reports/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (reports/'MODEL_CARD.md').write_text(f"""# ModelWatch model card

Airfoil self-noise regression on {len(data)} historical observations. Whole physical configurations are held out across development/test; frequency sweeps from one configuration remain together. This is stronger than a naive random row split but not a prospective industrial validation.

Selected {selected} on validation MAE; held-out MAE {result['test_mae_db']:.3f} dB versus {result['test_mean_baseline_mae_db']:.3f} dB mean baseline. No operational acoustic-safety claim is made.

Monitoring compares reference and current feature windows using KS tests with a Bonferroni/effect-size rule, descriptive PSI and range fractions. A synthetic frequency-times-three replay tests the detector. Input drift does not establish concept drift or accuracy degradation; delayed labels are needed for performance monitoring. No automatic retraining or promotion.

The API is a local prototype with bounded requests, version/schema responses and metadata-only SQLite request logs. It does not provide authentication, a public production deployment, durable distributed telemetry or MLflow registry integration. Expose it only on localhost. Joblib artifacts are executable serialization and must be trusted.
""",encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if 'replay' not in k},indent=2))

if __name__=='__main__':run()
