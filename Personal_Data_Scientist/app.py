import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from reportlab.platypus import Image as PDFImage
from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)

from modules.Data_Profiler import profile_dataset
from modules.data_quality import analyze_missing_values
from modules.outlier_detection import detect_outliers
from modules.quality_score import calculate_quality_score
from modules.eda import get_eda_data 
from modules.ml_problem_detector import detect_problem_type
from modules.model_recommender import recommend_models
from modules.model_training import train_models

from modules.visualizations import (
    plot_histogram,
    plot_boxplot,
    plot_correlation,
    plot_missing_values,
    plot_category_bar,
    plot_category_pie,
    plot_scatter
)


def create_pdf_report(df):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()
    story = []

    # Report title
    story.append(
        Paragraph(
            "Personal Data Scientist",
            styles["Title"]
        )
    )

    story.append(
        Paragraph(
            "Automated Dataset Analysis Report",
            styles["Heading2"]
        )
    )

    story.append(Spacer(1, 20))

    # Dataset overview
    story.append(
        Paragraph("1. Dataset Overview", styles["Heading2"])
    )

    overview_data = [
        ["Metric", "Value"],
        ["Total Rows", str(len(df))],
        ["Total Columns", str(len(df.columns))],
        ["Duplicate Rows", str(int(df.duplicated().sum()))],
        ["Missing Cells", str(int(df.isna().sum().sum()))],
        ["Numerical Columns", str(len(df.select_dtypes(include="number").columns))],
        ["Categorical Columns", str(len(df.select_dtypes(include=["object", "category"]).columns))]
    ]

    table = Table(overview_data, colWidths=[220, 220])

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke)
    ]))

    story.append(table)
    story.append(Spacer(1, 20))

    # Missing values
    story.append(
        Paragraph("2. Missing Values Analysis", styles["Heading2"])
    )

    missing_data = [["Column", "Missing Values"]]

    for column in df.columns:
        missing_count = int(df[column].isna().sum())

        if missing_count > 0:
            missing_data.append([
                escape(str(column)),
                str(missing_count)
            ])

    if len(missing_data) == 1:
        missing_data.append(["No missing values", "0"])

    missing_table = Table(missing_data, colWidths=[220, 220])

    missing_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7)
    ]))

    story.append(missing_table)
    story.append(Spacer(1, 20))

    # Numerical analysis
    story.append(
        Paragraph("3. Numerical Data Summary", styles["Heading2"])
    )

    numeric_columns = df.select_dtypes(include="number").columns

    numeric_data = [
        ["Column", "Mean", "Minimum", "Maximum"]
    ]

    for column in numeric_columns[:10]:

        numeric_data.append([
            escape(str(column)),
            str(round(df[column].mean(), 2)),
            str(round(df[column].min(), 2)),
            str(round(df[column].max(), 2))
        ])

    if len(numeric_data) == 1:
        numeric_data.append(["No numerical columns", "-", "-", "-"])

    numeric_table = Table(
        numeric_data,
        colWidths=[150, 100, 100, 100],
        repeatRows=1
    )

    numeric_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 6)
    ]))

    story.append(numeric_table)
    story.append(Spacer(1, 20))

    # Categorical analysis
    story.append(
        Paragraph("4. Categorical Data Summary", styles["Heading2"])
    )

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    for column in categorical_columns[:10]:

        top_values = df[column].value_counts().head(5)

        story.append(
            Paragraph(
                f"<b>{escape(str(column))}</b>",
                styles["BodyText"]
            )
        )

        for value, count in top_values.items():

            story.append(
                Paragraph(
                    f"{escape(str(value))}: {count}",
                    styles["BodyText"]
                )
            )

        story.append(Spacer(1, 8))

    if len(categorical_columns) == 0:
        story.append(
            Paragraph("No categorical columns found.", styles["BodyText"])
        )
        
        
    # -------------------------
    # 5. DATA VISUALIZATIONS
    # -------------------------

    story.append(
        Paragraph("5. Data Visualizations", styles["Heading2"])
    )

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    def add_pdf_chart(chart, heading):

        if chart is None:
            return

        # Support both Matplotlib Figure and Axes
        if hasattr(chart, "figure") and not hasattr(chart, "savefig"):
            chart = chart.figure

        story.append(
            Paragraph(escape(heading), styles["Heading3"])
        )

        chart_buffer = BytesIO()

        chart.savefig(
            chart_buffer,
            format="png",
            dpi=150,
            bbox_inches="tight"
        )

        chart_buffer.seek(0)

        story.append(
            PDFImage(chart_buffer, width=450, height=260)
        )

        story.append(Spacer(1, 12))
        plt.close(chart)

    # Numerical visualizations
    for column in numeric_columns[:4]:

        try:
            add_pdf_chart(
                plot_histogram(df, column),
                f"Distribution: {column}"
            )

            add_pdf_chart(
                plot_boxplot(df, column),
                f"Boxplot: {column}"
            )

        except Exception:
            story.append(
                Paragraph(
                    f"Numerical charts unavailable for {escape(str(column))}.",
                    styles["BodyText"]
                )
            )

    # Correlation heatmap
    if len(numeric_columns) >= 2:

        try:
            add_pdf_chart(
                plot_correlation(df),
                "Correlation Heatmap"
            )
        except Exception:
            story.append(
                Paragraph(
                    "Correlation heatmap could not be generated.",
                    styles["BodyText"]
                )
            )

    # Missing values chart
    try:
        add_pdf_chart(
            plot_missing_values(df),
            "Missing Values Visualization"
        )
    except Exception:
        story.append(
            Paragraph(
                "Missing values chart could not be generated.",
                styles["BodyText"]
            )
        )

    # Categorical visualizations
    for column in categorical_columns[:3]:

        try:
            add_pdf_chart(
                plot_category_bar(df, column),
                f"Category Bar Chart: {column}"
            )

            add_pdf_chart(
                plot_category_pie(df, column),
                f"Category Pie Chart: {column}"
            )

        except Exception:
            story.append(
                Paragraph(
                    f"Category charts unavailable for {escape(str(column))}.",
                    styles["BodyText"]
                )
            )

    # Scatter plot
    if len(numeric_columns) >= 2:

        try:
            add_pdf_chart(
                plot_scatter(
                    df,
                    numeric_columns[0],
                    numeric_columns[1]
                ),
                f"Scatter Plot: {numeric_columns[0]} vs {numeric_columns[1]}"
            )
        except Exception:
            story.append(
                Paragraph(
                    "Scatter plot could not be generated.",
                    styles["BodyText"]
                )
            )


    # Final findings
    story.append(
        Paragraph("6. Final Findings and Conclusion", styles["Heading2"])
    )

    findings = [
        f"The dataset contains {len(df)} rows and {len(df.columns)} columns.",
        f"It contains {int(df.duplicated().sum())} duplicate rows.",
        f"It contains {int(df.isna().sum().sum())} missing cells.",
        f"It has {len(numeric_columns)} numerical columns and {len(categorical_columns)} categorical columns."
    ]

    for finding in findings:
        story.append(
            Paragraph(escape(finding), styles["BodyText"])
        )
        story.append(Spacer(1, 6))

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            "End of Report",
            styles["Italic"]
        )
    )

    # Generate PDF
    doc.build(story)

    buffer.seek(0)

    return buffer.getvalue()


st.set_page_config(
    page_title="Personal Data Scientist",
    page_icon="📊",
    layout="wide"
)




# -------------------------
# LIGHT THEME STYLING
# -------------------------

st.markdown(""" 
<style> 
     /* Main application background */
    .stApp {
        background-color: #F4F7FB;
        color: #1E293B;
    }

    /* Main content spacing */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    /* Main headings */
    h1, h2, h3 {
        color: #172554 !important;
        font-weight: 700;
    }

    /* Paragraph and general text */
    p, label, .stMarkdown {
        color: #334155;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 20px;
        border-radius: 14px;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
    }

    div[data-testid="stMetricLabel"] {
        color: #64748B;
    }

    div[data-testid="stMetricValue"] {
        color: #2563EB;
        font-weight: 700;
    }

    /* Expanders */
    div[data-testid="stExpander"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        margin-bottom: 12px;
        overflow: hidden;
    }

    /* Buttons */
    .stButton > button {
        background-color: #2563EB;
        color: #FFFFFF;
        border: 1px solid #2563EB;
        border-radius: 9px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        background-color: #1D4ED8;
        border-color: #1D4ED8;
        color: #FFFFFF;
    }

    /* Dataframes and tables */
    div[data-testid="stDataFrame"] {
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        overflow: hidden;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }

    /* File uploader */
    div[data-testid="stFileUploader"] {
        background-color: #FFFFFF;
        border: 1px dashed #93C5FD;
        border-radius: 12px;
        padding: 12px;
    }

    /* Select boxes and input fields */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        border-radius: 8px;
    }

    /* Success messages */
    div[data-testid="stAlert"] {
        border-radius: 10px;
    }
    
    
/* Fix dropdown option hover colors for light theme */
div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #172554 !important;
    border-color: #CBD5E1 !important;
}

div[data-baseweb="popover"],
div[data-baseweb="menu"] {
    background-color: #FFFFFF !important;
}

ul[role="listbox"] {
    background-color: #FFFFFF !important;
}

li[role="option"] {
    background-color: #FFFFFF !important;
    color: #172554 !important;
}

li[role="option"]:hover {
    background-color: #DBEAFE !important;
    color: #1D4ED8 !important;
}

li[role="option"][aria-selected="true"] {
    background-color: #BFDBFE !important;
    color: #1E3A8A !important;
}

</style>
""", unsafe_allow_html=True)







# -------------------------
# APP HEADER
# -------------------------

st.markdown("""
<div style="
    background: linear-gradient(120deg, #FFFFFF, #EAF2FF);
    padding: 20px;
    border: 1px solid #DBEAFE;
    border-radius: 18px;
    margin-bottom: 20px;
    text-align: center;
">
</div>
""", unsafe_allow_html=True)

st.image("Logo.png", width=650)

st.divider()


# -------------------------
# Dataset Upload
# -------------------------

uploaded_file = st.file_uploader(
    "Upload your dataset",
    type=["csv", "xlsx", "xls", "json"]
)

if uploaded_file is not None:

    file_name = uploaded_file.name.lower()

    try:
        if file_name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)

        elif file_name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(uploaded_file)

        elif file_name.endswith(".json"):
            df = pd.read_json(uploaded_file)

        else:
            st.error("Unsupported file format.")
            st.stop()

        # Validate the uploaded dataset
        if df.empty:
            st.error(
                "The uploaded dataset is empty. "
                "Please upload a file containing data."
            )
            st.stop()

        if len(df.columns) == 0:
            st.error("The dataset does not contain any columns.")
            st.stop()

        if st.session_state.get("uploaded_file_name") != uploaded_file.name:
         st.success(
           f"Dataset '{uploaded_file.name}' uploaded successfully!"
         )
         st.session_state["uploaded_file_name"] = uploaded_file.name

    except Exception as e:
        st.error(
            f"Unable to read the uploaded file. "
            f"Please check the file format. Details: {e}"
        )
        st.stop()

    
    try:
        profile = profile_dataset(df)

        if profile is None:
            st.error("Unable to generate the dataset profile.")
            st.stop()

    except Exception as e:
        st.error(f"Data profiling failed: {e}")
        st.stop()
    
    
    
    
    
    # -------------------------
    # PROFESSIONAL SIDEBAR
    # -------------------------

    st.sidebar.markdown(
        """
        <style>
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
        }

        [data-testid="stSidebar"] h2 {
            color: #1E293B;
            font-size: 27px;
            font-weight: 700;
            padding: 10px 5px;
        }

        
           
        /* Sidebar navigation buttons */
        [data-testid="stSidebar"] .stButton > button {justify-content: flex-start !important;
            width: 100%;
            text-align: left;
            border-radius: 12px;
            padding: 8px 10px;
            margin-bottom: 2px;
            border: none;
            background-color: #FFFFFF;
            color: #475569;
            font-size: 16px;
        }
        
        [data-testid="stSidebar"] .stButton > button > div {
            width: 100%;
            justify-content: flex-start !important;
        }

        [data-testid="stSidebar"] .stButton > button p {
            text-align: left !important;
        }

        /* Selected navigation button */
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background-color: #3B82F6 !important;
            color: #FFFFFF !important;
            border: none !important;
        }

        /* Hover effect */
        [data-testid="stSidebar"] .stButton > button:hover {
            background-color: #EAF2FF;
            color: #1D4ED8;
            border: none;
        }

        </style>
        """,
        unsafe_allow_html=True
    )

    st.sidebar.markdown(
        """
        <h2>Dashboard</h2>
        """,
        unsafe_allow_html=True
    )

    
    # Sidebar Navigation Buttons

    pages = [
        "🏠 Dashboard",
        "🛡️ Data Quality",
        "📊 EDA",
        "📈 Visualizations",
        "🤖 Machine Learning",
        "🔮 Prediction",
        "📋 Model Evaluation",
        "⚠️ Automatic Warnings",
        "📄 Final Report"
    ]

    if "selected_page" not in st.session_state:
        st.session_state["selected_page"] = "🏠 Dashboard"

    for i, page in enumerate(pages):

        if st.sidebar.button(
            page,
            key=f"sidebar_nav_{i}",
            type=(
                "primary"
                if st.session_state["selected_page"] == page
                else "secondary"
            ),
            use_container_width=True
        ):
            st.session_state["selected_page"] = page
            st.rerun()

    selected_page = st.session_state["selected_page"]
    
    st.sidebar.divider()
    
    st.sidebar.markdown(
    """
    <div style="
        background-color: #EAF2FF;
        padding: 15px;
        border-radius: 12px;
        border: 1px solid #DBEAFE;
        margin-top: 15px;
    ">
        <b style="color: #1D4ED8;">💡 Workflow</b>
        <p style="
            color: #334155;
            font-size: 13px;
            line-height: 1.8;
            margin-top: 8px;
        ">
            Upload → Analyze → Visualize<br>
            Train → Evaluate → Predict
        </p>
    </div>
    """,
    unsafe_allow_html=True
)




    if selected_page == "🏠 Dashboard":

        # -------------------------
        # Dataset Overview
        # -------------------------
        st.markdown("## 📊 Analytics Overview")
        st.caption(
            "Your dataset, quality, and machine learning workflow in one place."
        )

        st.markdown("### Current Dataset")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                label="📁 Total Rows",
                value=f"{profile['rows']:,}",
                help="Total number of records in your dataset."
            )

        with col2:
            st.metric(
                label="📋 Total Columns",
                value=f"{profile['columns']:,}",
                help="Total number of features in your dataset."
            )

        with col3:
            st.metric(
                label="💾 Memory Usage",
                value=f"{profile['memory_usage_mb']} MB",
                help="Memory occupied by the dataset."
            )

        # Keep the remaining dataset analysis sections here too.


        
        # -------------------------
        # Data Quality Score
        # -------------------------

        quality_score = calculate_quality_score(df)

        if quality_score >= 90:
            quality_label = "Excellent"
            quality_color = "#16A34A"
            quality_message = "Your dataset has excellent overall quality."

        elif quality_score >= 75:
            quality_label = "Good"
            quality_color = "#2563EB"
            quality_message = "Your dataset has good overall quality."

        elif quality_score >= 50:
            quality_label = "Needs Improvement"
            quality_color = "#D97706"
            quality_message = "Some data-quality issues need attention."

        else:
            quality_label = "Poor"
            quality_color = "#DC2626"
            quality_message = "Your dataset needs significant cleaning."

        st.markdown("## ⭐ Data Quality Health")

        col1, col2 = st.columns([1, 2], gap="large")

        with col1:
            st.metric(
                label="Overall Quality Score",
                value=f"{quality_score}/100",
                delta=quality_label
            )

        with col2:
            st.markdown(
                f"""
                <div style="
                    background: #FFFFFF;
                    border: 1px solid #E2E8F0;
                    border-left: 5px solid {quality_color};
                    border-radius: 12px;
                    padding: 18px;
                    min-height: 105px;
                ">
                    <div style="
                        color: {quality_color};
                        font-size: 20px;
                        font-weight: 700;
                    ">
                        {quality_label}
                    </div>
                    <div style="
                        color: #475569;
                        margin-top: 8px;
                    ">
                        {quality_message}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.progress(
            max(0.0, min(1.0, float(quality_score) / 100.0))
        )


        
        # -------------------------
        # Column Types
        # -------------------------

        st.markdown("## 🔎 Dataset Profile")
        st.caption("Understand the types of features in your dataset.")

        col1, col2, col3 = st.columns(3, gap="large")

        with col1:
            st.metric(
                label="🔢 Numerical Features",
                value=len(profile["numeric_columns"])
            )

        with col2:
            st.metric(
                label="🔤 Categorical Features",
                value=len(profile["categorical_columns"])
            )

        with col3:
            st.metric(
                label="📅 Date/Time Features",
                value=len(profile["datetime_columns"])
            )


   
    if selected_page == "🛡️ Data Quality":
     # -------------------------
     # Data Quality
     # -------------------------

     st.markdown("## 🛡️ Data Quality")
     st.caption("Check for duplicate records and missing information.")

     col1, col2 = st.columns(2)

     with col1:
        st.metric(
            label="🔁 Duplicate Rows",
            value=f"{profile['duplicate_rows']:,}"
        )

     with col2:
        st.metric(
            label="⚠️ Columns With Missing Data",
            value=len(profile["missing_columns"])
        )

     if profile["duplicate_rows"] > 0:
        st.warning(
            f"{profile['duplicate_rows']:,} duplicate rows detected."
        )
     else:
        st.success("No duplicate rows detected.")

     if profile["missing_columns"]:
        st.warning(
            f"{len(profile['missing_columns'])} columns contain missing values."
        )
     else:
        st.success("No columns with missing values detected.")



   
    
     # -------------------------
     # Column Analysis
     # -------------------------

     with st.container():

        st.markdown("### Dataset Column Details")
        st.caption(
            "Review the structure and characteristics of each column."
        )

        st.dataframe(
            profile["column_summary"],
            use_container_width=True,
            hide_index=True
        )


    
     # -------------------------
     # Missing Value Analysis
     # -------------------------

    
     with st.container():

        st.markdown("### Missing Data Report")
        st.caption(
            "Identify columns that contain missing or incomplete values."
        )

        try:
            missing_results = analyze_missing_values(df)
            missing_df = pd.DataFrame(missing_results)

            if not missing_df.empty:
                st.dataframe(
                    missing_df,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.success("No missing-value issues found.")

        except Exception as e:
            st.error(f"Missing value analysis failed: {e}")


    
    
     # -------------------------
     # Outlier Analysis
     # -------------------------

   
     with st.container():

        st.markdown("### Outlier Detection Report")
        st.caption(
            "Review potential extreme values in numerical columns."
        )

        try:
            outlier_results = detect_outliers(df)

            if outlier_results:
                outlier_df = pd.DataFrame(outlier_results)

                st.dataframe(
                    outlier_df,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.success(
                    "No outliers detected, or no numerical columns "
                    "are available for outlier analysis."
                )

        except Exception as e:
            st.error(f"Outlier analysis failed: {e}")




    if selected_page == "📊 EDA":
     # -------------------------
     # Exploratory Data Analysis
     # -------------------------

   
     with st.container():

        st.markdown("### Exploratory Data Report")
        st.caption(
            "Explore summary statistics for numerical and categorical columns."
        )

        try:
            eda_results = get_eda_data(df)

            st.markdown("#### 🔢 Numerical Summary")

            if not eda_results["numeric_summary"].empty:
                st.dataframe(
                    eda_results["numeric_summary"],
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("No numerical columns available for summary.")

            st.divider()

            st.markdown("#### 🔤 Categorical Summary")

            if not eda_results["categorical_summary"].empty:
                st.dataframe(
                    eda_results["categorical_summary"],
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("No categorical columns available for summary.")

        except Exception as e:
            st.error(f"EDA analysis failed: {e}")


   
    if selected_page == "📈 Visualizations": 
     # -------------------------
     # Automatic Visualizations
     # -------------------------

   
     numeric_columns = df.select_dtypes(
        include="number"
     ).columns.tolist()

     with st.container():

        st.markdown("### Numerical Data Insights")
        st.caption(
            "Explore distributions, outliers, correlations, and missing values."
        )

        if numeric_columns:

            selected_column = st.selectbox(
                "Select a numerical column",
                numeric_columns,
                key="histogram_column"
            )

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### 📊 Distribution")
                try:
                    histogram = plot_histogram(df, selected_column)
                    if histogram is not None:
                        st.pyplot(histogram)
                    else:
                        st.info("Histogram is unavailable.")
                except Exception as e:
                    st.error(f"Histogram failed: {e}")

            with col2:
                st.markdown("#### 📦 Outlier Visualization")
                try:
                    boxplot = plot_boxplot(df, selected_column)
                    if boxplot is not None:
                        st.pyplot(boxplot)
                    else:
                        st.info("Boxplot is unavailable.")
                except Exception as e:
                    st.error(f"Boxplot failed: {e}")

            st.divider()
            st.markdown("#### 🔗 Correlation Heatmap")

            try:
                correlation = plot_correlation(df)

                if correlation is not None:
                    st.pyplot(correlation)
                else:
                    st.info(
                        "At least two numerical columns are required "
                        "for correlation analysis."
                    )
            except Exception as e:
                st.error(f"Correlation visualization failed: {e}")

            st.divider()
            st.markdown("#### ⚠️ Missing Values Visualization")

            try:
                missing_chart = plot_missing_values(df)

                if missing_chart is not None:
                    st.pyplot(missing_chart)
                else:
                    st.success("No missing values found in the dataset.")
            except Exception as e:
                st.error(f"Missing values chart failed: {e}")

        else:
            st.info(
                "No numerical columns available for numerical visualizations."
            )



    
    
     # -------------------------
     # Categorical Visualizations
     # -------------------------

    
     categorical_columns = df.select_dtypes(
        include=["object", "category"]
     ).columns.tolist()

     with st.container():

        st.markdown("### Category Insights")
        st.caption(
            "Compare category frequencies and explore their distribution."
        )

        if categorical_columns:

            selected_category = st.selectbox(
                "Select a categorical column",
                categorical_columns,
                key="category_column"
            )

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### 📊 Category Bar Chart")

                try:
                    category_bar = plot_category_bar(
                        df, selected_category
                    )

                    if category_bar is not None:
                        st.pyplot(category_bar)
                    else:
                        st.info("Category bar chart is unavailable.")

                except Exception as e:
                    st.error(f"Category bar chart failed: {e}")

            with col2:
                st.markdown("#### 🥧 Category Pie Chart")

                try:
                    category_pie = plot_category_pie(
                        df, selected_category
                    )

                    if category_pie is not None:
                        st.pyplot(category_pie)
                    else:
                        st.info("Category pie chart is unavailable.")

                except Exception as e:
                    st.error(f"Category pie chart failed: {e}")

        else:
            st.info(
                "No categorical columns available for categorical visualizations."
            )


   
     # -------------------------
     # Numerical Relationship
     # -------------------------

    
     numeric_columns = df.select_dtypes(
        include="number"
     ).columns.tolist()

     with st.container():

        st.markdown("### Explore Feature Relationships")
        st.caption(
            "Compare two numerical columns to identify patterns and relationships."
        )

        if len(numeric_columns) >= 2:

            col1, col2 = st.columns(2)

            with col1:
                x_column = st.selectbox(
                    "Select X-axis",
                    numeric_columns,
                    key="scatter_x"
                )

            with col2:
                y_column = st.selectbox(
                    "Select Y-axis",
                    numeric_columns,
                    index=1,
                    key="scatter_y"
                )

            if x_column == y_column:
                st.info(
                    "Choose different columns for the X-axis and Y-axis."
                )

            else:
                try:
                    scatter = plot_scatter(
                        df,
                        x_column,
                        y_column
                    )

                    if scatter is not None:
                        st.pyplot(scatter)
                    else:
                        st.info("Scatter plot is unavailable.")

                except Exception as e:
                    st.error(f"Scatter plot failed: {e}")

        else:
            st.info(
                "At least two numerical columns are required for a scatter plot."
            )



        
    if selected_page == "🤖 Machine Learning": 
     # -------------------------
     # Machine Learning Problem Detection
     # -------------------------

    
     with st.container():

        st.markdown("### Identify Your ML Task")
        st.caption(
            "Select the target column your machine learning model should predict."
        )

        if len(df.columns) == 0:
            st.warning("No columns are available for ML problem detection.")

        else:
            target_column = st.selectbox(
                "Select Target Column",
                df.columns,
                key="target_column"
            )

            if st.button(
                "🔍 Detect ML Problem",
                key="detect_ml_problem_button"
            ):

                try:
                    result = detect_problem_type(df, target_column)

                    if not result or "Problem Type" not in result:
                        st.error("Unable to detect the ML problem type.")

                    else:
                        st.session_state["ml_problem_type"] = result["Problem Type"]
                        st.session_state["ml_problem_reason"] = result.get(
                            "Reason", "No explanation available."
                        )
                        st.session_state["ml_target_column"] = target_column

                except Exception as e:
                    st.error(f"ML problem detection failed: {e}")

            if (
                "ml_problem_type" in st.session_state
                and st.session_state.get("ml_target_column") == target_column
            ):
                st.success(
                    f"Problem Type: {st.session_state['ml_problem_type']}"
                )
                st.info(
                    f"Reason: {st.session_state['ml_problem_reason']}"
                )




    
    
     # -------------------------
     # Model Recommendation
     # -------------------------

    
     with st.container():
        st.markdown("### Recommended Machine Learning Models")
        st.caption(
            "Explore algorithms suited to your detected machine learning task."
        )

        if "ml_problem_type" in st.session_state:

            problem_type = st.session_state["ml_problem_type"]

            st.info(f"Detected ML Problem: {problem_type}")

            if st.button(
                "🤖 Recommend ML Models",
                key="recommend_ml_models_button"
            ):

                try:
                    recommendations = recommend_models(problem_type)

                    if recommendations:
                        st.session_state["ml_recommendations"] = recommendations
                    else:
                        st.session_state.pop("ml_recommendations", None)
                        st.warning("No suitable models were recommended.")

                except Exception as e:
                    st.error(f"Model recommendation failed: {e}")

            if "ml_recommendations" in st.session_state:

                for recommendation in st.session_state["ml_recommendations"]:

                    with st.container(border=True):
                        st.markdown(
                            f"#### 🧠 {recommendation['Model']}"
                        )
                        st.write(recommendation["Reason"])

        else:
            st.info(
                "First detect the ML problem type, then request model recommendations."
            )

    
     # -------------------------
     # Model Training & Comparison
     # -------------------------

   
     with st.container():

        st.markdown("### Train and Compare Models")
        st.caption(
            "Train suitable algorithms and compare their performance on your dataset."
        )

        if "ml_problem_type" in st.session_state:

            problem_type = st.session_state["ml_problem_type"]
            selected_target = st.session_state.get("ml_target_column")

            st.info(f"Detected ML Problem: {problem_type}")

            if st.button(
                "🚀 Train & Compare Models",
                key="train_models_button"
            ):

                try:
                    if selected_target not in df.columns:
                        st.error("Please detect the ML problem again and select a valid target column.")

                    elif df[selected_target].isna().all():
                        st.error("The selected target column contains only missing values.")

                    elif len(df) < 5:
                        st.error("At least 5 rows are recommended for model training.")

                    else:
                        with st.spinner("Training machine learning models..."):

                            (
                                results_df,
                                trained_models,
                                feature_columns
                            ) = train_models(
                                df,
                                selected_target,
                                problem_type
                            )

                        if results_df is None or results_df.empty:
                            st.warning("No model results were generated.")

                        elif not trained_models:
                            st.warning("No models were successfully trained.")

                        else:
                            st.session_state["trained_models"] = trained_models
                            st.session_state["feature_columns"] = feature_columns
                            st.session_state["model_results"] = results_df

                            st.success("Model training completed successfully!")

                except Exception as e:
                    st.error(f"Model training failed: {e}")

            if "model_results" in st.session_state:

                st.markdown("#### 📊 Model Comparison")

                st.dataframe(
                    st.session_state["model_results"],
                    use_container_width=True,
                    hide_index=True
                )

        else:
            st.info(
                "Detect the ML problem type before training models."
            )
            
            
    if selected_page ==  "🔮 Prediction":
     # -------------------------
     # Prediction
     # -------------------------

     with st.container():

        st.markdown("### Generate a Prediction")
        st.caption(
            "Choose a trained model and enter feature values to generate a prediction."
        )

        if "trained_models" in st.session_state:

            trained_models = st.session_state["trained_models"]
            feature_columns = st.session_state["feature_columns"]

            if trained_models:

                selected_model = st.selectbox(
                    "Select Trained Model",
                    list(trained_models.keys()),
                    key="prediction_model"
                )

                st.markdown("#### 📝 Input Feature Values")

                input_data = {}
                col1, col2 = st.columns(2)

                for i, feature in enumerate(feature_columns):

                    target_col = col1 if i % 2 == 0 else col2

                    with target_col:

                        if feature in df.columns:

                            if pd.api.types.is_numeric_dtype(df[feature]):

                                default_value = df[feature].median()

                                if pd.isna(default_value):
                                    default_value = 0.0

                                input_data[feature] = st.number_input(
                                    feature,
                                    value=float(default_value),
                                    key=f"input_{feature}"
                                )

                            else:
                                categories = (
                                    df[feature]
                                    .dropna()
                                    .unique()
                                    .tolist()
                                )

                                if categories:
                                    input_data[feature] = st.selectbox(
                                        feature,
                                        categories,
                                        key=f"input_{feature}"
                                    )
                                else:
                                    input_data[feature] = st.text_input(
                                        feature,
                                        key=f"input_{feature}"
                                    )

                        else:
                            input_data[feature] = st.number_input(
                                feature,
                                value=0.0,
                                key=f"input_{feature}"
                            )

               
                if st.button(
                    "🔮 Generate Prediction",
                    key="make_prediction_button"
                ):

                    try:
                        input_df = pd.DataFrame([input_data])

                        input_df = input_df.reindex(
                            columns=feature_columns,
                            fill_value=0
                        )

                        if input_df.isnull().any().any():
                            st.error(
                                "Please provide valid values for all input features."
                            )

                        else:
                            model = trained_models[selected_model]

                            prediction = model.predict(input_df)

                            if len(prediction) > 0:
                                st.success(
                                    f"Prediction Result: {prediction[0]}"
                                )
                            else:
                                st.warning("The model did not return a prediction.")

                    except Exception as e:
                        st.error(f"Prediction failed: {e}")
                        
                        
                        
    if selected_page == "📋 Model Evaluation": 
     # -------------------------
     # Model Evaluation
     # -------------------------

    
     with st.container():

        st.markdown("### Model Performance Dashboard")
        st.caption(
            "Compare trained models using the evaluation metrics available."
        )

        if "model_results" in st.session_state:

            try:
                model_results = st.session_state["model_results"]

                if model_results is None or model_results.empty:
                    st.warning("No model evaluation results are available.")

                else:
                    st.markdown("#### 📋 Performance Comparison")

                    st.dataframe(
                        model_results,
                        use_container_width=True,
                        hide_index=True
                    )

                    if "Model" in model_results.columns:

                        metrics = [
                            ("R2 Score", "📊 R² Score Comparison"),
                            ("RMSE", "📉 RMSE Comparison"),
                            ("MAE", "📉 MAE Comparison"),
                            ("Accuracy", "🎯 Accuracy Comparison")
                        ]

                        for metric, heading in metrics:

                            if metric in model_results.columns:
                                st.markdown(f"#### {heading}")

                                st.bar_chart(
                                    model_results.set_index("Model")[metric]
                                )

                    else:
                        st.info(
                            "Model names are unavailable for performance charts."
                        )

            except Exception as e:
                st.error(f"Model evaluation failed: {e}")

        else:
            st.info(
                "Train the models first to view evaluation results and performance charts."
            )
            
            
            
    if selected_page == "⚠️ Automatic Warnings":
     # -------------------------
     # Automatic Warnings
     # -------------------------
    
     with st.container():

        try:
            warnings_found = False

            duplicate_rows = profile.get("duplicate_rows", 0)
            missing_columns = profile.get("missing_columns", [])
            constant_columns = profile.get("constant_columns", [])

            if duplicate_rows > 0:
                st.warning(
                    f"{duplicate_rows:,} duplicate rows detected."
                )
                warnings_found = True

            if missing_columns:
                st.warning(
                    f"{len(missing_columns)} columns contain missing values."
                )
                warnings_found = True

            if constant_columns:
                st.warning(
                    "Constant columns detected: "
                    + ", ".join(constant_columns)
                )
                warnings_found = True

            if not warnings_found:
                st.success(
                    "No major basic data-quality problems detected."
                )

        except Exception as e:
            st.error(f"Automatic warning analysis failed: {e}")
            
            
    # -------------------------
    # FINAL DATASET REPORT
    # -------------------------

    if selected_page == "📄 Final Report":

        st.markdown("## 📄 Final Dataset Analysis Report")

        st.caption(
            "Review your dataset summary and download the complete analysis report as a PDF."
        )

        st.divider()

        # Report Overview
        st.markdown("### 📊 Report Overview")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Rows", f"{len(df):,}")

        with col2:
            st.metric("Total Columns", f"{len(df.columns):,}")

        with col3:
            st.metric(
                "Missing Cells",
                f"{int(df.isna().sum().sum()):,}"
            )

        st.divider()

        # Report Contents
        st.markdown("### 📋 Report Contents")

        st.write("Your PDF report includes:")

        st.markdown("""
        - Dataset overview and statistics
        - Duplicate records analysis
        - Missing values analysis
        - Numerical data summary
        - Categorical data summary
        - Data visualizations (histograms, boxplots, heatmaps, and category charts)
        - Final findings and conclusion
        """)

        st.divider()

        # PDF Download
        st.markdown("### 📥 Download Your Report")

        try:
            pdf_data = create_pdf_report(df)

            st.success("Your PDF report is ready!")

            st.download_button(
                label="⬇️ Download PDF Report",
                data=pdf_data,
                file_name="Personal_Data_Scientist_Report.pdf",
                mime="application/pdf",
                key="download_pdf_report",
                use_container_width=True
            )

        except Exception as e:
            st.error(f"PDF generation failed: {e}")

            
            
    
    