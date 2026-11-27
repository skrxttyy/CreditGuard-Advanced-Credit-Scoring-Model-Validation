import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix

def dataset(data, rare=False):
    if 'rows' in data:
        rows = sorted(data['rows'], key=lambda r: r['time'])
        x = np.array([r['features'] for r in rows], dtype=float)
        y = np.array([r['label'] for r in rows])
        if len({r['time'] for r in rows}) != len(rows):
            raise ValueError('Example loader requires unique ordered timestamps')
    else:
        rng = np.random.default_rng(42)
        x = rng.normal(size=(data['n_samples'], 8))
        x[:, 0] += np.linspace(0, .5, len(x))
        logits = 1.6 * x[:, 0] - x[:, 1] + .5 * x[:, 2] ** 2 - (4 if rare else 1.2)
        y = (rng.random(len(x)) < 1 / (1 + np.exp(-logits))).astype(int)
    if not np.isfinite(x).all() or not np.isin(y, [0,1]).all():
        raise ValueError('Finite features and binary labels required')
    a, b = int(len(y) * .6), int(len(y) * .8)
    partitions = [(x[:a], y[:a]), (x[a:b], y[a:b]), (x[b:], y[b:])]
    if any(len(set(labels)) < 2 for _, labels in partitions):
        raise ValueError('Each chronological partition needs both classes')
    return partitions

def quality(y, p):
    return {'n': len(y), 'positive_rate': float(y.mean()), 'roc_auc': float(roc_auc_score(y, p)),
            'average_precision': float(average_precision_score(y, p)), 'brier': float(brier_score_loss(y, p))}

def reliability(y, p):
    index = np.minimum((p * 5).astype(int), 4)
    return [{'bin': b, 'n': int((index == b).sum()), 'mean_probability': float(p[index == b].mean()),
             'default_rate': float(y[index == b].mean())} for b in range(5) if (index == b).any()]

def run(data):
    (x_train, y_train), (x_cal, y_cal), (x_test, y_test) = dataset(data)
    models = {'logistic': make_pipeline(StandardScaler(), LogisticRegression(random_state=42)),
              'boosting': HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15, random_state=42)}
    report = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        def log_odds(x):
            p = np.clip(model.predict_proba(x)[:, 1], 1e-6, 1 - 1e-6)
            return np.log(p / (1 - p)).reshape(-1, 1)
        calibrator = LogisticRegression(C=1e6, random_state=42).fit(log_odds(x_cal), y_cal)
        raw = model.predict_proba(x_test)[:, 1]
        calibrated = calibrator.predict_proba(log_odds(x_test))[:, 1]
        report[name] = {'raw': quality(y_test, raw), 'calibrated': quality(y_test, calibrated), 'reliability': reliability(y_test, calibrated)}
    return {'dataset': data['dataset'], 'split': 'ordered 60% fit / 20% calibration / 20% test', 'models': report}
