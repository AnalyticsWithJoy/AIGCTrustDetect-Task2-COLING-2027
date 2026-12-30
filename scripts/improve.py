"""Training-only nested validation for IDF-weighted character classifiers."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from scipy.sparse import load_npz, save_npz
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import normalize
from baseline import ROOT, training_data


def locations(task):
    folder = ROOT / f'models/task{task}-improved'
    folder.mkdir(exist_ok=True)
    features = ROOT / f'models/task{task}-features'
    features.mkdir(exist_ok=True)
    return folder, features


def blocks(features, n):
    for start in range(0, n, 512):
        yield start, min(start + 512, n), features / f'{start}.npz'


def prepare(task):
    folder, features = locations(task)
    texts, y, groups, languages, inspection = training_data(task)
    vectorizer = HashingVectorizer(analyzer='char', ngram_range=(2, 4),
        n_features=2**20, alternate_sign=False, lowercase=False, dtype=np.float32)
    for start, end, path in blocks(features, len(y)):
        if not path.exists():
            temporary = path.with_suffix('.tmp.npz')
            save_npz(temporary, vectorizer.transform(texts[start:end]), compressed=False)
            temporary.replace(path)
    outer_train, outer_test = next(GroupShuffleSplit(n_splits=1, test_size=.2,
        random_state=42).split(y, y, groups))
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=43).split(
        y[outer_train], y[outer_train], groups[outer_train]))
    inner_train, inner_dev = outer_train[a], outer_train[b]
    assert set(groups[inner_train]).isdisjoint(groups[inner_dev])
    assert set(groups[outer_train]).isdisjoint(groups[outer_test])
    joblib.dump({'y': y, 'languages': languages, 'inner_train': inner_train,
        'inner_dev': inner_dev, 'outer_train': outer_train, 'outer_test': outer_test,
        'vectorizer': vectorizer, 'inspection': inspection}, folder / 'data.joblib')
    for stage, indices in [('tune', inner_train), ('outer', outer_train), ('full', np.arange(len(y)))]:
        selected = np.zeros(len(y), dtype=bool)
        selected[indices] = True
        df = np.zeros(2**20, dtype=np.int64)
        for start, end, path in blocks(features, len(y)):
            local = np.flatnonzero(selected[start:end])
            if len(local):
                X = load_npz(path)[local]
                df += np.bincount(X.indices, minlength=2**20)
        idf = (np.log((1 + len(indices)) / (1 + df)) + 1).astype(np.float32)
        np.save(folder / f'{stage}-idf.npy', idf)
    print(f'Prepared task {task}: inner train {len(inner_train)}, dev {len(inner_dev)}, outer holdout {len(outer_test)}', flush=True)


def transformed(path, indices, idf):
    return normalize(load_npz(path)[indices].multiply(idf).tocsr(), copy=False)


def fit(task, stage, alpha, epochs):
    folder, features = locations(task)
    data = joblib.load(folder / 'data.joblib')
    y = data['y']
    indices = data[{'tune': 'inner_train', 'outer': 'outer_train'}[stage]] if stage != 'full' else np.arange(len(y))
    idf = np.load(folder / f'{stage}-idf.npy')
    name = folder / f'{stage}-{alpha}.joblib'
    clf = SGDClassifier(loss='log_loss', alpha=alpha, random_state=42, n_jobs=1)
    begin = 0
    if name.exists():
        state = joblib.load(name)
        clf, begin = state['classifier'], state['next_epoch']
    mask = np.zeros(len(y), dtype=bool)
    mask[indices] = True
    classes, counts = np.unique(y[indices], return_counts=True)
    weights = len(indices) / (len(classes) * counts)
    chunks = list(blocks(features, len(y)))
    for epoch in range(begin, epochs):
        rng = np.random.RandomState(42 + epoch)
        for k in rng.permutation(len(chunks)):
            start, end, path = chunks[k]
            local = np.flatnonzero(mask[start:end])
            if not len(local):
                continue
            rng.shuffle(local)
            labels = y[start:end][local]
            clf.partial_fit(transformed(path, local, idf), labels, classes=classes,
                sample_weight=weights[labels].astype(np.float32))
        temporary = name.with_suffix('.tmp.joblib')
        joblib.dump({'classifier': clf, 'next_epoch': epoch + 1, 'alpha': alpha}, temporary)
        temporary.replace(name)
        print(f'Task {task} {stage} alpha={alpha} epoch={epoch+1}/{epochs}', flush=True)
    if stage == 'full':
        joblib.dump({'classifier': clf, 'vectorizer': data['vectorizer'], 'idf': idf,
            'task': task}, folder / 'final.joblib')


def evaluate(task, stage, alpha):
    folder, features = locations(task)
    data = joblib.load(folder / 'data.joblib')
    indices = data['inner_dev' if stage == 'tune' else 'outer_test']
    clf = joblib.load(folder / f'{stage}-{alpha}.joblib')['classifier']
    idf = np.load(folder / f'{stage}-idf.npy')
    positions = np.full(len(data['y']), -1, dtype=int)
    positions[indices] = np.arange(len(indices))
    pred = np.empty(len(indices), dtype=int)
    for start, end, path in blocks(features, len(data['y'])):
        local = np.flatnonzero(positions[start:end] >= 0)
        if len(local):
            pred[positions[start:end][local]] = clf.predict(transformed(path, local, idf))
    report = {'task': task, 'stage': stage, 'alpha': alpha,
        'macro_f1': f1_score(data['y'][indices], pred, average='macro'),
        'examples': len(indices), 'classification_report': classification_report(
            data['y'][indices], pred, output_dict=True, zero_division=0)}
    (ROOT / f'reports/task{task}-{stage}-{alpha}.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'classification_report'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'fit', 'evaluate'])
    parser.add_argument('--task', type=int, choices=[1, 2], required=True)
    parser.add_argument('--stage', choices=['tune', 'outer', 'full'], default='tune')
    parser.add_argument('--alpha', type=float, default=1e-5)
    parser.add_argument('--epochs', type=int, default=8)
    args = parser.parse_args()
    if args.mode == 'prepare': prepare(args.task)
    elif args.mode == 'fit': fit(args.task, args.stage, args.alpha, args.epochs)
    else:
        if args.stage == 'full': parser.error('Full-data fit has no validation set')
        evaluate(args.task, args.stage, args.alpha)
