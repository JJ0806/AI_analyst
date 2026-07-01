"""
Renders a Plotly Express chart from a chart spec dict returned by the LLM.
Prefers `result_df` (the computed result) over the full `df` when available.
"""
import pandas as pd
import plotly.express as px

CHART_MAP = {
    "bar":       px.bar,
    "line":      px.line,
    "scatter":   px.scatter,
    "pie":       px.pie,
    "histogram": px.histogram,
}


def render(df: pd.DataFrame, spec: dict, raw_result=None):
    """
    Build and return a Plotly figure from a chart spec dict.
    Uses raw_result (computed DataFrame) when available; falls back to full df.
    Returns None if spec is missing, unsupported, or columns are invalid.
    """
    if not spec or spec.get("type") in (None, "none"):
        return None

    chart_type = spec.get("type", "").lower()
    fn = CHART_MAP.get(chart_type)
    if fn is None:
        return None

    # Prefer the computed result if it's a DataFrame/Series
    if isinstance(raw_result, pd.DataFrame) and not raw_result.empty:
        source = raw_result
    elif isinstance(raw_result, pd.Series):
        source = raw_result.reset_index()
        source.columns = [source.columns[0], "value"]
    else:
        source = df

    x     = spec.get("x")
    y     = spec.get("y")
    color = spec.get("color")
    title = spec.get("title", "")

    # Validate columns exist in the chosen source
    for col in [x, y, color]:
        if col and col not in source.columns:
            return None

    kwargs = {"data_frame": source, "title": title}

    if chart_type == "pie":
        kwargs["names"]  = x
        kwargs["values"] = y
    else:
        if x:     kwargs["x"]     = x
        if y:     kwargs["y"]     = y
        if color: kwargs["color"] = color

    try:
        return fn(**kwargs)
    except Exception:
        return None