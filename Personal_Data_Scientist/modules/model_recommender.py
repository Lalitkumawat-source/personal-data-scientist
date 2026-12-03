def recommend_models(problem_type):

    if problem_type == "Classification":

        return [
            {
                "Model": "Logistic Regression",
                "Reason": "Suitable for simple binary and multiclass classification problems."
            },
            {
                "Model": "Decision Tree Classifier",
                "Reason": "Easy to understand and works with different types of features."
            },
            {
                "Model": "Random Forest Classifier",
                "Reason": "Useful for more complex datasets and can handle nonlinear relationships."
            },
            {
                "Model": "K-Nearest Neighbors",
                "Reason": "Simple model that classifies observations based on nearby data points."
            }
        ]

    elif problem_type == "Regression":

        return [
            {
                "Model": "Linear Regression",
                "Reason": "Suitable when the relationship between features and target is approximately linear."
            },
            {
                "Model": "Decision Tree Regressor",
                "Reason": "Can model nonlinear relationships between features and the target."
            },
            {
                "Model": "Random Forest Regressor",
                "Reason": "Useful for complex regression problems and nonlinear relationships."
            }
        ]

    else:

        return [
            {
                "Model": "Unknown",
                "Reason": "ML problem type could not be determined."
            }
        ]