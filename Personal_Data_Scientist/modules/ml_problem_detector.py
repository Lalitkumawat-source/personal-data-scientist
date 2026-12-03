def detect_problem_type(df, target_column):

    if target_column not in df.columns:
        return {
            "Problem Type": "Unknown",
            "Reason": "Selected target column does not exist."
        }

    target = df[target_column]

    # Categorical target
    if target.dtype == "object" or target.dtype.name == "category":
        return {
            "Problem Type": "Classification",
            "Reason": "The target column contains categorical values."
        }

    # Numerical target with few unique values
    if target.nunique() <= 10:
        return {
            "Problem Type": "Classification",
            "Reason": (
                "The numerical target has a small number "
                "of unique values."
            )
        }

    # Numerical target with many unique values
    return {
        "Problem Type": "Regression",
        "Reason": (
            "The target column is numerical and contains "
            "many unique values."
        )
    }