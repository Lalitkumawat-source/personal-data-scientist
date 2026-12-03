import pandas as pd


def get_eda_data(df):

    results = {}

    # Numerical columns
    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if numeric_columns:
        results["numeric_summary"] = df[
            numeric_columns
        ].describe().T

    else:
        results["numeric_summary"] = pd.DataFrame()

    # Categorical columns
    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    if categorical_columns:
        categorical_summary = []

        for column in categorical_columns:
            categorical_summary.append({
                "Column": column,
                "Unique Values": df[column].nunique(),
                "Most Common": df[column].mode().iloc[0]
                if not df[column].mode().empty else "N/A"
            })

        results["categorical_summary"] = pd.DataFrame(
            categorical_summary
        )

    else:
        results["categorical_summary"] = pd.DataFrame()

    return results