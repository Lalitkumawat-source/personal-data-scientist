import matplotlib.pyplot as plt
import seaborn as sns


# -------------------------
# Histogram
# -------------------------

def plot_histogram(df, column):

    fig, ax = plt.subplots()

    ax.hist(
        df[column].dropna(),
        bins=20,
        edgecolor="black"
    )

    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")

    return fig


# -------------------------
# Box Plot
# -------------------------

def plot_boxplot(df, column):

    fig, ax = plt.subplots()

    ax.boxplot(
        df[column].dropna()
    )

    ax.set_title(f"Box Plot of {column}")
    ax.set_ylabel(column)

    return fig


# -------------------------
# Correlation Heatmap
# -------------------------

def plot_correlation(df):

    numeric_df = df.select_dtypes(
        include="number"
    )

    if numeric_df.shape[1] < 2:
        return None

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        ax=ax
    )

    ax.set_title(
        "Correlation Heatmap"
    )

    return fig


# -------------------------
# Missing Values
# -------------------------

def plot_missing_values(df):

    missing = df.isnull().sum()

    missing = missing[missing > 0]

    if missing.empty:
        return None

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    missing.sort_values(
        ascending=False
    ).plot(
        kind="bar",
        ax=ax,
        edgecolor="black"
    )

    ax.set_title(
        "Missing Values by Column"
    )

    ax.set_xlabel("Column")
    ax.set_ylabel("Number of Missing Values")

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.tight_layout()

    return fig


# -------------------------
# Category Bar Chart
# -------------------------

def plot_category_bar(df, column):

    counts = df[column].value_counts().head(10)

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    counts.plot(
        kind="bar",
        ax=ax,
        edgecolor="black"
    )

    ax.set_title(
        f"Top Categories in {column}"
    )

    ax.set_xlabel(column)
    ax.set_ylabel("Count")

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.tight_layout()

    return fig


# -------------------------
# Category Pie Chart
# -------------------------

def plot_category_pie(df, column):

    counts = df[column].value_counts().head(8)

    fig, ax = plt.subplots(
        figsize=(7, 7)
    )

    ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%"
    )

    ax.set_title(
        f"Category Distribution - {column}"
    )

    return fig


# -------------------------
# Scatter Plot
# -------------------------

def plot_scatter(df, x_column, y_column):

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.scatter(
        df[x_column],
        df[y_column]
    )

    ax.set_title(
        f"{x_column} vs {y_column}"
    )

    ax.set_xlabel(x_column)
    ax.set_ylabel(y_column)

    plt.tight_layout()

    return fig