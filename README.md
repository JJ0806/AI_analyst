# AI_analyst

Builds pandas code that breaks down csv data user input to analyse and answer user query
Python, streamlit, pandas, numpy, plotly, 
Frontend entirely deployed using streamlit.

Tradeoff
1. Everytime user asks question, code builidng and interpretation both works even if the query only requires interpretation. This can be resolved by including routing prior to running _build_code but this will add third api call every query to just skip one stage api call. Made a decision that this is not worthy tradeoff especially for project using local model and for 1 user
