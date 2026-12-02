
import pandas as pd
import numpy as np
import sklearn
import sys

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import mean_absolute_error

# 1. Load dataset
data = pd.read_csv("assets__data__eee213__ccpp.csv")

print("Data shape:", data.shape)

# 2. Separate features and target
X = data[["AT", "V", "AP", "RH"]]
y = data["PE"]

# 3. Fixed training and test split
X_train = X.iloc[:7654]
y_train = y.iloc[:7654]

X_test = X.iloc[7654:]
y_test = y.iloc[7654:]

print("Training samples:", len(X_train))
print("Test samples:", len(X_test))

# 4. Define Random Forest model
model = RandomForestRegressor(
    random_state=42,
    n_jobs=1
)

# 5. Define hyperparameter grid
param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [5, 10, 20, None]
}

# 6. Define 5-fold cross-validation
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 7. Grid search using training data only
search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring="neg_mean_absolute_error",
    cv=cv,
    n_jobs=1,
    return_train_score=True
)

search.fit(X_train, y_train)

# 8. Best cross-validation results
best_index = search.best_index_

cv_mean = -search.best_score_
cv_std = search.cv_results_["std_test_score"][best_index]

print("\n--- CROSS-VALIDATION RESULTS ---")
print("Number of folds: 5")
print("Random seed: 42")
print("Best parameters:", search.best_params_)
print("Mean CV MAE:", round(cv_mean, 4), "MW")
print("CV standard deviation:", round(cv_std, 4), "MW")


# 9. Evaluate training and test performance
best_model = search.best_estimator_

# Training MAE
train_predictions = best_model.predict(X_train)
train_mae = mean_absolute_error(y_train, train_predictions)

# Test MAE
test_predictions = best_model.predict(X_test)
test_mae = mean_absolute_error(y_test, test_predictions)

print("\n--- FINAL RESULTS ---")
print("Training MAE:", round(train_mae, 4), "MW")
print("Test MAE:", round(test_mae, 4), "MW")



test_predictions = best_model.predict(X_test)
test_mae = mean_absolute_error(y_test, test_predictions)

print("\n--- FINAL TEST RESULTS ---")
print("Test MAE:", round(test_mae, 4), "MW")

# 10. Software versions
print("\n--- SOFTWARE VERSIONS ---")
print("Python:", sys.version.split()[0])
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
