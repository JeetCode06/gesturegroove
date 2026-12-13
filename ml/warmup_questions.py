from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)

for seed in range(5):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    model = make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", gamma="scale"), memory=None).fit(X_train, y_train)
    print("seed", seed, "SVM accuracy", round(model.score(X_test, y_test), 3))

print("5-fold, with scaler:   ", round(cross_val_score(make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", gamma="scale"), memory=None), X, y, cv=5).mean(), 3))
print("5-fold, without scaler:", round(cross_val_score(SVC(C=1.0, kernel="rbf", gamma="scale"), X, y, cv=5).mean(), 3))