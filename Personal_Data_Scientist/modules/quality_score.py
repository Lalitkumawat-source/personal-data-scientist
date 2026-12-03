def calculate_quality_score(df):

    total_columns = len(df.columns)

    if total_columns == 0:
        return 0

    # Missing value score
    total_cells = df.shape[0] * df.shape[1]
    missing_cells = df.isnull().sum().sum()

    missing_percent = (
        missing_cells / total_cells
    ) * 100

    missing_score = max(0, 100 - missing_percent)

    # Duplicate score
    duplicate_count = df.duplicated().sum()

    duplicate_percent = (
        duplicate_count / len(df)
    ) * 100 if len(df) > 0 else 0

    duplicate_score = max(0, 100 - duplicate_percent)

    # Constant column score
    constant_columns = sum(
        df[column].nunique(dropna=False) <= 1
        for column in df.columns
    )

    constant_percent = (
        constant_columns / total_columns
    ) * 100

    constant_score = max(0, 100 - constant_percent)

    # Overall score
    quality_score = (
        missing_score * 0.5
        + duplicate_score * 0.3
        + constant_score * 0.2
    )

    return round(quality_score, 2)