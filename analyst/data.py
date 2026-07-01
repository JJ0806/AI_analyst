"""
CSV loading and dataframe summarisation.
Generates a compact schema string that gets injected into the Claude prompt.
"""
import pandas as pd
import io


def load_csv(uploaded_file) -> pd.DataFrame:
    """Read a Streamlit UploadedFile into a DataFrame."""
    return pd.read_csv(uploaded_file)


def summarise(df: pd.DataFrame, sample_rows: int = 3) -> str:
    """
    Return a concise text summary of the DataFrame for the LLM prompt.
    Includes shape, column types, null counts, numeric stats, and sample rows.
    """
    buf = io.StringIO()

    buf.write(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns\n\n")

    buf.write("Columns (name | dtype | nulls):\n")
    for col in df.columns:
        nulls = df[col].isna().sum()
        buf.write(f"  - {col} | {df[col].dtype} | {nulls} nulls\n")

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if numeric_cols:
        buf.write("\nNumeric column stats (min / mean / max):\n")
        for col in numeric_cols:
            mn, mu, mx = df[col].min(), df[col].mean(), df[col].max()
            buf.write(f"  - {col}: {mn:.2f} / {mu:.2f} / {mx:.2f}\n")

    buf.write(f"\nFirst {sample_rows} rows (CSV):\n")
    buf.write(df.head(sample_rows).to_csv(index=False))

    return buf.getvalue()