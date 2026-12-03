def analyze_missing_values(df):

    results = []

    for column in df.columns:

        missing_percent = df[column].isnull().mean() * 100

        if missing_percent == 0:
            risk = "Good"
            recommendation = "No action required."

        elif missing_percent <= 5:
            risk = "Low"
            recommendation = (
                "Small amount of missing data. "
                "Simple imputation may be suitable."
            )

        elif missing_percent <= 20:
            risk = "Moderate"
            recommendation = (
                "Investigate the reason for missing values "
                "and consider imputation."
            )

        elif missing_percent <= 50:
            risk = "High"
            recommendation = (
                "Carefully investigate this column "
                "before using it for ML."
            )

        else:
            risk = "Critical"
            recommendation = (
                "Consider removing the column or "
                "collecting better data."
            )

        results.append({
            "Column": column,
            "Missing %": round(missing_percent, 2),
            "Risk": risk,
            "Recommendation": recommendation
        })

    return results