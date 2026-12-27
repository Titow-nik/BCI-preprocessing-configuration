import numpy as np, mne, pandas as pd, os, sys, time, warnings, argparse
from mne.decoding import CSP
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from pyriemann.classification import MDM

warnings.filterwarnings('ignore', message='.*Concatenation of Annotations.*')
mne.set_log_level('warning')

RUNS = [6, 10, 14]
CONFIGS = [
    dict(name='cfg1', band=(7, 30), tmin=1., tmax=5.),
    dict(name='cfg2', band=(7, 30), tmin=0., tmax=4.),
    dict(name='cfg3', band=(8, 13), tmin=1., tmax=5.),
    dict(name='cfg4', band=(13, 30), tmin=1., tmax=5.),
]
BASE = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(BASE, 'data', 'results_all.csv')
ALL_METHODS = ['bp_lda', 'csp_lda', 'csp_svm', 'mdm', 'ts_lda', 'ts_svm']

def build_method(name):
    if name == 'csp_svm':
        return Pipeline([('csp', CSP(n_components=8, log=True, norm_trace=False)),
                         ('scaler', StandardScaler()), ('clf', SVC(kernel='linear'))])
    if name == 'csp_lda':
        return Pipeline([('csp', CSP(n_components=8, log=True, norm_trace=False)),
                         ('clf', LDA(shrinkage='auto', solver='lsqr'))])
    if name == 'bp_lda':
        return Pipeline([('clf', LDA(shrinkage='auto', solver='lsqr'))])
    if name == 'mdm':
        return Pipeline([('cov', Covariances(estimator='oas')), ('clf', MDM())])
    if name == 'ts_lda':
        return Pipeline([('cov', Covariances(estimator='oas')), ('ts', TangentSpace()),
                         ('clf', LDA(shrinkage='auto', solver='lsqr'))])
    if name == 'ts_svm':
        return Pipeline([('cov', Covariances(estimator='oas')), ('ts', TangentSpace()),
                         ('scaler', StandardScaler()), ('clf', SVC(kernel='linear'))])
    raise ValueError(name)

def bandpower_features(X):
    return np.log(np.clip(X.var(axis=2), 1e-12, None))

def process_subject(subject_id, methods):
    rows, n_epochs = [], None
    for cfg in CONFIGS:
        epochs_list, ok = [], True
        for run in RUNS:
            try:
                fname = mne.datasets.eegbci.load_data(subject_id, runs=[run])[0]
            except Exception as e:
                print(f"  [skip] subj {subject_id} run {run}: {e}")
                ok = False
                break
            raw = mne.io.read_raw_edf(fname, preload=True, verbose=False)
            mne.datasets.eegbci.standardize(raw)
            raw.filter(cfg['band'][0], cfg['band'][1], verbose=False)
            events, _ = mne.events_from_annotations(raw, verbose=False)
            ep = mne.Epochs(raw, events, event_id={'T1': 2, 'T2': 3},
                            tmin=cfg['tmin'], tmax=cfg['tmax'],
                            baseline=None, preload=True, verbose=False)
            epochs_list.append(ep)
        if not ok:
            return None
        epochs = mne.concatenate_epochs(epochs_list, verbose=False)
        if len(epochs) < 10:
            return None
        X, y = epochs.get_data(), epochs.events[:, 2]
        n_epochs = len(epochs)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for m in methods:
            Xf = bandpower_features(X) if m == 'bp_lda' else X
            scores = cross_val_score(build_method(m), Xf, y, cv=cv, scoring='accuracy')
            rows.append(dict(subject=subject_id, config=cfg['name'], method=m,
                             acc=scores.mean(), std=scores.std(), n_epochs=n_epochs))
    return rows

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', nargs='+', default=ALL_METHODS, choices=ALL_METHODS)
    ap.add_argument('--clean', action='store_true')
    args = ap.parse_args()

    if args.clean and os.path.exists(OUT_CSV):
        os.remove(OUT_CSV)
        print("CSV deleted")

    results, done = [], set()
    if os.path.exists(OUT_CSV):
        old = pd.read_csv(OUT_CSV)
        results = old.to_dict('records')
        done = set(zip(old.subject, old.method))
        print(f"pair ready: (subject, method): {len(done)}")

    t0 = time.time()
    for subj in range(1, 110):
        todo = [m for m in args.methods if (subj, m) not in done]
        if not todo:
            continue
        print(f"[{subj}/109] methods: {todo}... {time.time()-t0:.0f} с")
        rows = process_subject(subj, todo)
        if rows:
            results.extend(rows)
            pd.DataFrame(results).to_csv(OUT_CSV, index=False)
        else:
            print(f"  [skip] subject {subj}")
    print("DONE:", len(results), "Rows")