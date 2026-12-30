"""Alternative Task 2 linear SVM selected on the inner training-only split."""
import argparse
import json
import joblib
import numpy as np
from scipy.sparse import load_npz, vstack
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
from baseline import ROOT
from improve import locations, blocks

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--stage', choices=['tune', 'outer', 'full'], required=True)
parser.add_argument('--c', type=float, default=1.0)
args = parser.parse_args()
folder, features = locations(2)
data = joblib.load(folder / 'data.joblib')
y = data['y']
X = vstack([load_npz(path) for _, _, path in blocks(features, len(y))], format='csr')
train = data['inner_train' if args.stage == 'tune' else 'outer_train'] if args.stage != 'full' else np.arange(len(y))
model = LinearSVC(C=args.c, class_weight='balanced', dual=True, max_iter=5000, random_state=42)
model.fit(X[train], y[train])
joblib.dump({'classifier': model, 'vectorizer': data['vectorizer'], 'task': 2},
    folder / f'svm-{args.stage}-{args.c}.joblib')
if args.stage != 'full':
    val = data['inner_dev' if args.stage == 'tune' else 'outer_test']
    report = {'task': 2, 'stage': args.stage, 'C': args.c,
        'macro_f1': f1_score(y[val], model.predict(X[val]), average='macro'),
        'examples': len(val), 'iterations': int(model.n_iter_)}
    (ROOT / f'reports/task2-svm-{args.stage}-{args.c}.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
