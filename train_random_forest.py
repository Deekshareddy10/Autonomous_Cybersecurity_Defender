import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import cross_val_score

from scripts.preprocess import load_and_preprocess

X_train, X_test, y_train, y_test = load_and_preprocess()
# then train your model


# Assuming you already have: X_train, X_test, y_train, y_test from Phase 1

# 1. Initialize Random Forest
rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)

# 2. Train the model
rf.fit(X_train, y_train)

# 3. Predict
y_pred = rf.predict(X_test)

# 4. Evaluate
print("✅ Model Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# 5. (Optional) Cross-Validation
scores = cross_val_score(rf, X_train, y_train, cv=5)
print("Cross-Validation Accuracy: %.2f%%" % (scores.mean() * 100))

# 6. Save the model
joblib.dump(rf, "models/random_forest_cicids2017.pkl")
print("✅ Model saved to models/random_forest_cicids2017.pkl")


print("Label distribution in test set:")
print(y_test.value_counts())
