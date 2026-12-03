import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression
)

from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.neighbors import KNeighborsClassifier


def train_models(df, target_column, problem_type):

    # Copy dataset
    data = df.copy()

    # Remove rows where target is missing
    data = data.dropna(
        subset=[target_column]
    )

    # Separate features and target
    X = data.drop(
        columns=[target_column]
    )

    y = data[target_column]

    # Convert categorical features into numbers
    X = pd.get_dummies(
        X,
        drop_first=True
    )

    # Fill missing numerical values
    X = X.fillna(
        X.median(numeric_only=True)
    )

    X = X.fillna(0)

    # Encode classification target
    if problem_type == "Classification":

        if (
            y.dtype == "object"
            or y.dtype.name == "category"
        ):

            encoder = LabelEncoder()

            y = encoder.fit_transform(y)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    results = []

    trained_models = {}

    # ==================================================
    # CLASSIFICATION
    # ==================================================

    if problem_type == "Classification":

        models = {

            "Logistic Regression":
                LogisticRegression(
                    max_iter=1000
                ),

            "Decision Tree":
                DecisionTreeClassifier(
                    random_state=42
                ),

            "Random Forest":
                RandomForestClassifier(
                    random_state=42
                ),

            "K-Nearest Neighbors":
                KNeighborsClassifier()
        }

        for name, model in models.items():

            try:

                model.fit(
                    X_train,
                    y_train
                )

                predictions = model.predict(
                    X_test
                )

                accuracy = accuracy_score(
                    y_test,
                    predictions
                )

                results.append({
                    "Model": name,
                    "Accuracy": round(
                        accuracy * 100,
                        2
                    )
                })

                trained_models[name] = model

            except Exception as e:

                results.append({
                    "Model": name,
                    "Accuracy": None,
                    "Error": str(e)
                })

    # ==================================================
    # REGRESSION
    # ==================================================

    elif problem_type == "Regression":

        models = {

            "Linear Regression":
                LinearRegression(),

            "Decision Tree":
                DecisionTreeRegressor(
                    random_state=42
                ),

            "Random Forest":
                RandomForestRegressor(
                    random_state=42
                )
        }

        for name, model in models.items():

            try:

                model.fit(
                    X_train,
                    y_train
                )

                predictions = model.predict(
                    X_test
                )

                mae = mean_absolute_error(
                    y_test,
                    predictions
                )

                mse = mean_squared_error(
                    y_test,
                    predictions
                )

                rmse = mse ** 0.5

                r2 = r2_score(
                    y_test,
                    predictions
                )

                results.append({
                    "Model": name,
                    "MAE": round(mae, 3),
                    "RMSE": round(rmse, 3),
                    "R2 Score": round(r2, 3)
                })

                trained_models[name] = model

            except Exception as e:

                results.append({
                    "Model": name,
                    "Error": str(e)
                })

    # Results table
    results_df = pd.DataFrame(
        results
    )

    # Return everything needed later
    return (
        results_df,
        trained_models,
        X.columns.tolist()
    )