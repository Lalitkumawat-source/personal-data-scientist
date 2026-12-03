import pandas as pd
def profile_dataset(df):
    profile = {}
    
    #Basic information
    profile["rows"] = df.shape[0]
    profile["columns"] = df.shape[1]
    profile["memory_usage_mb"] = round(
        
        df.memory_usage(deep=True).sum() / (1024 ** 2),2
    )
    
    #Column types
    profile["numeric_columns"] = df.select_dtypes(
        include="number"
    ).columns.tolist()
    
    profile["categorical_columns"] = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()
    
    profile["datetime_columns"] = df.select_dtypes(
        include=["datetime"]
    ).columns.tolist()
    
    #Missing values
    missing = df.isnull().sum()
    
    profile["missing_columns"] = missing[
        missing > 0
    ].to_dict()
    
    #Duplicate rows
    profile["duplicate_rows"] = int(df.duplicated().sum())
    
    #Constant columns
    constant_columns = [
        column 
        for column in df.columns
        if df[column].nunique(dropna=False) <= 1
    ]
    
    profile["constant_columns"] = constant_columns
    
    #column summary
    column_summary = []
    
    for column in df.columns:
        
        column_summary.append({
          "Column": column,
            "Data Type": str(df[column].dtype),
            "Missing": int(df[column].isnull().sum()),
            "Missing %": round(
                df[column].isnull().mean() * 100, 2
            ),
            "Unique Values": int(df[column].nunique())   
        })
    profile["column_summary"] = pd.DataFrame(column_summary)

    return profile
    
        