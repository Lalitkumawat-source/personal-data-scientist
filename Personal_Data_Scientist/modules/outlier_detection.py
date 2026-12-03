import pandas as pd


def detect_outliers(df):

    results = []

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns

    for column in numeric_columns:

        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)

        IQR = Q3 - Q1

        lower_limit = Q1 - 1.5 * IQR
        upper_limit = Q3 + 1.5 * IQR

        outliers = df[
            (df[column] < lower_limit) |
            (df[column] > upper_limit)
        ]

        outlier_count = len(outliers)

        outlier_percent = (
            outlier_count / len(df)
        ) * 100

        if outlier_count == 0:
            risk = "Good"
            recommendation = "No significant outliers detected."

        elif outlier_percent <= 5:
            risk = "Low"
            recommendation = (
                "Few outliers detected. "
                "Investigate before removing them."
            )

        elif outlier_percent <= 20:
            risk = "Moderate"
            recommendation = (
                "Several outliers detected. "
                "Check whether they are genuine values."
            )

        else:
            risk = "High"
            recommendation = (
                "Large number of outliers detected. "
                "Investigate the data collection process."
            )

        results.append({
            "Column": column,
            "Outliers": outlier_count,
            "Outlier %": round(outlier_percent, 2),
            "Risk": risk,
            "Recommendation": recommendation
        })

    return results