import csv
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent

with (HERE / "data" / "landmarks.csv").open(newline="") as f:
    rows = list(csv.reader(f))[1:]
y = np.array([row[0] for row in rows])
X = np.array([row[1:] for row in rows], dtype=float)

labels, counts = np.unique(y, return_counts=True)
print("samples per class:", dict(zip(labels.tolist(), counts.tolist())))

test = np.zeros(len(y), dtype=bool)
for label in labels:
    idx = np.flatnonzero(y == label)
    test[idx[int(len(idx) * 0.8):]] = True
X_train, y_train, X_test, y_test = X[~test], y[~test], X[test], y[test]

models = {
    "Random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=1, max_features="sqrt", random_state=42),
    "SVM": CalibratedClassifierCV(SVC(C=1.0, kernel="rbf", gamma="scale"), ensemble=False),
    "SVM + scaler": make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(C=1.0, kernel="rbf", gamma="scale"), ensemble=False), memory=None),
    "MLP + scaler": make_pipeline(StandardScaler(), MLPClassifier((64, 32), max_iter=2000, random_state=42), memory=None),
}

print("\n5-fold cross-validation on the training part:")
scores = {}
for name, model in models.items():
    cv = cross_val_score(model, X_train, y_train, cv=5)
    scores[name] = cv.mean()
    print(f"  {name:14} {cv.mean():.3f} ± {cv.std():.3f}")

best = max(scores, key=scores.get)
model = models[best].fit(X_train, y_train)
pred = model.predict(X_test)
print(f"\nBest: {best}. Test accuracy on the last 20% of each class: {accuracy_score(y_test, pred):.3f}")
print(classification_report(y_test, pred))

ConfusionMatrixDisplay.from_predictions(y_test, pred, xticks_rotation=45)
plt.title(f"{best} on held-out recordings")
plt.tight_layout()
plt.savefig(HERE / "confusion_matrix.png", dpi=150)

model.fit(X, y)
joblib.dump(model, HERE / "model.joblib")
print("Saved model.joblib (retrained on all data) and confusion_matrix.png")