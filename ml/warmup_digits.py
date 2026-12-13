from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

X, y = load_digits(return_X_y=True)
print("samples:", X.shape[0], "features per sample:", X.shape[1])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

models = {
    "Random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=1, max_features="sqrt", random_state=42),
    "SVM": make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", gamma="scale"), memory=None),
    "MLP": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), max_iter=1000, random_state=42), memory=None),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"\n=== {name}: accuracy {accuracy_score(y_test, pred):.3f}")
    print(confusion_matrix(y_test, pred))

print("\nPer-class report for the SVM:")
print(classification_report(y_test, models["SVM"].predict(X_test)))