
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io

st.set_page_config(
    page_title="Benford Analysis Dashboard",
    layout="wide"
)

st.title("Benford Analysis Dashboard")
st.write("Upload a file to compare actual data to Benford's Law.")

# Upload CSV or Excel file
uploaded_file = st.file_uploader(
    "Upload a CSV or Excel file",
    type=["csv", "xlsx", "xls"]
)

if uploaded_file is not None:

    try:
        if uploaded_file.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
    except Exception as e:
        st.error(f"Unable to read file: {e}")
        st.stop()

    st.subheader("Original Data")
    st.dataframe(df.head(10))
    st.write("Total rows:", len(df))

    # Select column for Benford analysis
    column = st.selectbox(
        "Select the column to analyze",
        df.columns
    )

    # Three customizable filters
    st.sidebar.header("Data Filters")

    filtered_df = df.copy()

    for i in range(3):

        filter_column = st.sidebar.selectbox(
            f"Filter {i + 1} column",
            ["None"] + list(df.columns),
            key=f"column_{i}"
        )

        if filter_column != "None":

            if pd.api.types.is_numeric_dtype(df[filter_column]):

                minimum = st.sidebar.number_input(
                    f"Filter {i + 1} minimum",
                    value=float(df[filter_column].min()),
                    key=f"min_{i}"
                )

                maximum = st.sidebar.number_input(
                    f"Filter {i + 1} maximum",
                    value=float(df[filter_column].max()),
                    key=f"max_{i}"
                )

                filtered_df = filtered_df[
                    filtered_df[filter_column].between(
                        minimum, maximum
                    )
                ]

            else:

                search = st.sidebar.text_input(
                    f"Filter {i + 1} contains",
                    key=f"search_{i}"
                )

                if search:
                    filtered_df = filtered_df[
                        filtered_df[filter_column]
                        .astype(str)
                        .str.contains(
                            search,
                            case=False,
                            regex=False,
                            na=False
                        )
                    ]

    st.subheader("Filtered Data")
    st.dataframe(filtered_df.head(10))
    st.write("Rows after filtering:", len(filtered_df))

    # Clean selected numeric data
    values = pd.to_numeric(
        filtered_df[column].astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False),
        errors="coerce"
    ).dropna()

    values = values[np.isfinite(values)]
    values = values[values != 0].abs()

    if len(values) == 0:
        st.warning("No valid nonzero numeric data available.")
        st.stop()

    # Summary statistics
    st.subheader("Summary Statistics")

    summary = values.describe()
    st.dataframe(summary.to_frame("Value"))

    st.download_button(
        "Download Summary Statistics",
        summary.to_csv(),
        file_name="summary_statistics.csv",
        mime="text/csv"
    )

    # Extract significant digits
    mantissa = 10 ** (np.log10(values) % 1)

    first_digit = np.clip(
        np.floor(mantissa + 1e-10).astype(int),
        1, 9
    )

    first_two_digits = np.clip(
        np.floor(mantissa * 10 + 1e-10).astype(int),
        10, 99
    )

    # Benford analysis function
    def benford_analysis(digits, start, end, title):

        numbers = np.arange(start, end + 1)

        actual = (
            pd.Series(digits)
            .value_counts(normalize=True)
            .reindex(numbers, fill_value=0)
            .values
        )

        expected = np.log10(1 + 1 / numbers)

        results = pd.DataFrame({
            "Digit": numbers,
            "Actual": actual,
            "Benford": expected,
            "Difference": actual - expected
        })

        st.subheader(title)

        # Visualization
        fig, ax = plt.subplots(figsize=(12, 5))

        ax.bar(
            numbers - 0.2,
            actual * 100,
            width=0.4,
            label="Actual"
        )

        ax.bar(
            numbers + 0.2,
            expected * 100,
            width=0.4,
            label="Benford"
        )

        ax.set_xlabel("Digit")
        ax.set_ylabel("Percentage")
        ax.set_title(title)
        ax.legend()

        if start == 1:
            ax.set_xticks(numbers)
        else:
            ax.set_xticks(np.arange(10, 100, 5))

        fig.tight_layout()
        st.pyplot(fig)

        # KS statistic using NumPy
        actual_cdf = np.cumsum(actual)
        expected_cdf = np.cumsum(expected)

        ks_statistic = np.max(
            np.abs(actual_cdf - expected_cdf)
        )

        # Conservative 5% critical value
        critical_value = np.sqrt(
            np.log(2 / 0.05) / (2 * len(digits))
        )

        if ks_statistic > critical_value:
            conclusion = (
                "Reject the null hypothesis. "
                "The distribution is statistically "
                "different from Benford's Law."
            )
        else:
            conclusion = (
                "Fail to reject the null hypothesis. "
                "There is insufficient evidence of a "
                "difference from Benford's Law."
            )

        st.write("Sample size:", len(digits))
        st.write("KS Statistic:", round(ks_statistic, 6))
        st.write("Critical Value:", round(critical_value, 6))
        st.write("Significance Level: 5%")
        st.info(conclusion)

        st.dataframe(results)

        # Download statistical analysis
        results["KS Statistic"] = ks_statistic
        results["Critical Value"] = critical_value
        results["Conclusion"] = conclusion

        st.download_button(
            f"Download {title} Results",
            results.to_csv(index=False),
            file_name=f"benford_{start}_results.csv",
            mime="text/csv"
        )

        # Download visualization
        buffer = io.BytesIO()

        fig.savefig(
            buffer,
            format="png",
            dpi=300,
            bbox_inches="tight"
        )

        st.download_button(
            f"Download {title} Chart",
            buffer.getvalue(),
            file_name=f"benford_{start}_chart.png",
            mime="image/png"
        )

        plt.close(fig)

    # Run both Benford analyses
    benford_analysis(
        first_digit,
        1,
        9,
        "First Digit Analysis"
    )

    benford_analysis(
        first_two_digits,
        10,
        99,
        "First Two Digits Analysis"
    )

    st.caption(
        "Benford deviations do not automatically "
        "indicate fraud."
    )

else:
    st.info("Please upload a CSV or Excel file to begin.")
