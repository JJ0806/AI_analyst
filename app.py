import pandas as pd
import numpy as np
import streamlit as st
from analyst.data import load_csv, summarise
from analyst.llm import ask
from analyst.charts import render

"""
CSV Analyst — main Streamlit app.
Run with: streamlit run app.py
"""
# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="CSV Analyst", page_icon="📊", layout="wide")

st.title("CSV Analyst")
st.caption("Upload any dataset — ask questions like an analyst would. No SQL, no code.")

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [("df", None), ("schema", None), ("history", [])]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("1. Upload your CSV")
    uploaded = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded:
    # Only reprocess if it's a different file than what's already loaded
        if uploaded.name != st.session_state.get("uploaded_filename"):
            df = load_csv(uploaded)
            st.session_state.df = df
            st.session_state.schema = summarise(df)
            st.session_state.history = []
            st.session_state.uploaded_filename = uploaded.name
        st.success(f"Loaded: {st.session_state.df.shape[0]:,} rows × {st.session_state.df.shape[1]} columns")

    if st.session_state.df is not None:
        st.divider()
        st.subheader("Preview")
        st.dataframe(st.session_state.df.head(10), use_container_width=True)

        st.divider()
        if st.button("🗑 Clear conversation", use_container_width=True):
            st.session_state.history = []
            st.rerun()

# ── Guard ─────────────────────────────────────────────────────────────────────
if st.session_state.df is None:
    st.info("👈 Upload a CSV file to get started.")
    st.stop()

# ── Question input ────────────────────────────────────────────────────────────
st.header("2. Ask a question")

with st.form("question_form"):
    question = st.text_input(
        "question",
        placeholder="e.g. Which product category had the highest revenue?",
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)

print("submitted:", submitted, "question:", question)

if submitted and question:
    print("asking question")
    with st.spinner("Generating code & analysing..."):
        result = ask(
            question=question,
            schema=st.session_state.schema,
            df=st.session_state.df,
            history=st.session_state.history,
        )

    print("result", result)

    fig = render(st.session_state.df, result.get("chart"), result.get("raw_result"))

    # Prepend so newest is on top
    st.session_state.history.insert(0, {
        "question":    question,
        "answer":      result["answer"],
        "code":        result["code"],
        "result_repr": result["result_repr"],
        "raw_result":  result["raw_result"],
        "fig":         fig,
        "error":       result["error"],
    })
    st.rerun()

# ── Q&A history ───────────────────────────────────────────────────────────────
print("history length:", len(st.session_state.history))
if st.session_state.history:
    st.divider()
    st.header("Conversation")

    for i, item in enumerate(st.session_state.history):
        with st.expander(f"❓ {item['question']}", expanded=(i == 0)):
            st.markdown(item["answer"])

            if item["fig"]:
                st.plotly_chart(item["fig"], use_container_width=True)

            with st.expander("🔍 Show generated code", expanded=False):
                st.code(item["code"], language="python")

                if item["result_repr"]:
                    st.markdown("**Computed result:**")
                    # Render as dataframe if possible, else raw text
                    raw = item.get("raw_result")
                    if hasattr(raw, "to_string"):
                        st.dataframe(raw, use_container_width=True)
                    else:
                        st.text(item["result_repr"])