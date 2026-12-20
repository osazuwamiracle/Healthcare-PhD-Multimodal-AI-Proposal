# Multimodal Clinical Prediction: Image + Text + Tabular Fusion - Demo
# Nicholas Hanks Osazuwa Okunwe, ORCID 0009-0005-9664-9764
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

np.random.seed(42)
n = 1000
image_features = np.random.rand(n, 16)    # from medical image encoder
text_features = np.random.rand(n, 16)     # from clinical notes encoder
tabular = np.random.rand(n, 8)            # age, labs, vitals

# Multimodal fusion: concatenate all modalities
X = np.hstack([image_features, text_features, tabular])
y = (X.mean(axis=1) + np.random.normal(0, 0.05, n) > 0.5).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, pred))
print("ROC-AUC:", roc_auc_score(y_test, proba))
print(classification_report(y_test, pred, target_names=["Low Risk", "High Risk"]))
print("Top feature importance:", np.argsort(model.feature_importances_)[-5:])
