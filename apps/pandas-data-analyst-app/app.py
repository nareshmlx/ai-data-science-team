# BUSINESS SCIENCE
# Pandas Data Analyst App (Updated)
# -----------------------

from openai import OpenAI
import streamlit as st
import pandas as pd
import plotly.io as pio
import json

from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_openai import ChatOpenAI

from ai_data_science_team import (
    PandasDataAnalyst,
    DataWranglingAgent,
    DataVisualizationAgent,
)

# ---------------------------
# App Config
# ---------------------------

MODEL_LIST = ["gpt-4o-mini", "gpt-4o"]
TITLE = "Pandas Data Analyst AI Copilot"

st.set_page_config(page_title=TITLE, page_icon="📊")
st.title(TITLE)

st.markdown("""
Upload a CSV or Excel file and ask questions about your data.  
The AI agent will analyze your dataset and return either data tables or interactive charts.
""")

# Sidebar for API Key and Options
st.sidebar.header("Settings")
st.session_state["OPENAI_API_KEY"] = st.sidebar.text_input(
    "OpenAI API Key",
    type="password",
    help="Your OpenAI API key is required for the app to function.",
)

enable_starter_insights = st.sidebar.checkbox(
    "Enable Starter Insights (automatic plots)", value=True
)

model_option = st.sidebar.selectbox("Choose OpenAI model", MODEL_LIST, index=0)

# ---------------------------
# Validate API Key
# ---------------------------

if st.session_state["OPENAI_API_KEY"]:
    client = OpenAI(api_key=st.session_state["OPENAI_API_KEY"])
    try:
        client.models.list()
        st.success("API Key is valid!")
    except Exception as e:
        st.error(f"Invalid API Key: {e}")
        st.stop()
else:
    st.info("Please enter your OpenAI API Key to proceed.")
    st.stop()

llm = ChatOpenAI(model=model_option, api_key=st.session_state["OPENAI_API_KEY"])

# ---------------------------
# File Upload
# ---------------------------

uploaded_file = st.file_uploader(
    "Choose a CSV or Excel file", type=["csv", "xlsx", "xls"]
)
if uploaded_file is not None:
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.subheader("Data Preview")
    st.dataframe(df.head())
else:
    st.info("Please upload a CSV or Excel file to get started.")
    st.stop()

# ---------------------------
# Initialize Chat Message History and Storage
# ---------------------------

msgs = StreamlitChatMessageHistory(key="langchain_messages")
if len(msgs.messages) == 0:
    msgs.add_ai_message("How can I help you?")

if "plots" not in st.session_state:
    st.session_state.plots = []

if "dataframes" not in st.session_state:
    st.session_state.dataframes = []

def display_chat_history():
    for msg in msgs.messages:
        with st.chat_message(msg.type):
            if "PLOT_INDEX:" in msg.content:
                plot_index = int(msg.content.split("PLOT_INDEX:")[1])
                st.plotly_chart(st.session_state.plots[plot_index], key=f"history_plot_{plot_index}")
            elif "DATAFRAME_INDEX:" in msg.content:
                df_index = int(msg.content.split("DATAFRAME_INDEX:")[1])
                st.dataframe(st.session_state.dataframes[df_index], key=f"history_dataframe_{df_index}")
            else:
                st.write(msg.content)

display_chat_history()

# ---------------------------
# AI Agent Setup
# ---------------------------

LOG = False

pandas_data_analyst = PandasDataAnalyst(
    model=llm,
    data_wrangling_agent=DataWranglingAgent(
        model=llm,
        log=LOG,
        bypass_recommended_steps=True,
        n_samples=100,
    ),
    data_visualization_agent=DataVisualizationAgent(
        model=llm,
        n_samples=100,
        log=LOG,
    ),
)

# ---------------------------
# Starter Insights (Auto-generated)
# ---------------------------

if enable_starter_insights:
    st.subheader("Starter Insights")
    starter_prompt = f"""
    You are a data analyst AI. The dataset has the following columns: {', '.join(df.columns)}.

    Please generate exactly 3 distinct starter prompts for analyzing this dataset.
    Each prompt should be a dictionary with:

    - "prompt": a natural language instruction for analyzing the data
    - "chart_type": either "line", "bar", "pie", "scatter", or "table" (optional, default "auto")

    Return your output ONLY as valid JSON:
    [
    {{"prompt": "...", "chart_type": "..."}},
    {{"prompt": "...", "chart_type": "..."}},
    {{"prompt": "...", "chart_type": "..."}}
    ]

    Do not include any explanation or extra text.
    """


    try:
        starter_result = llm.invoke(starter_prompt)
        # Handle AIMessage object
        if hasattr(starter_result, "content"):
            starter_text = starter_result.content
        else:
            starter_text = str(starter_result)

        import re

        try:
            # Remove any code blocks or extra backticks
            starter_text_clean = re.sub(r"```.*?```", "", starter_text, flags=re.DOTALL).strip()
            starter_prompts = json.loads(starter_text_clean)
        except Exception as e:
            st.warning("Failed to parse starter insights as JSON, falling back to lines.")
            starter_prompts = [
                {"prompt": line.strip(), "chart_type": "auto"}
                for line in starter_text_clean.split("\n") if line.strip()
            ]


        # Generate plots for starter prompts
        for i, item in enumerate(starter_prompts):
            prompt_text = item.get("prompt")
            chart_type = item.get("chart_type", "auto")

            if not prompt_text:
                continue

            st.markdown(f"**Starter Prompt {i+1}:** {prompt_text}")
            pandas_data_analyst.invoke_agent(user_instructions=prompt_text, data_raw=df)
            result = pandas_data_analyst.get_response()

            routing = result.get("routing_preprocessor_decision")
            if routing == "chart" and not result.get("plotly_error", False):
                plot_data = result.get("plotly_graph")
                if plot_data:
                    plot_obj = pio.from_json(json.dumps(plot_data)) if isinstance(plot_data, dict) else plot_data
                    plot_index = len(st.session_state.plots)
                    st.session_state.plots.append(plot_obj)
                    msgs.add_ai_message(f"PLOT_INDEX:{plot_index}")
                    st.plotly_chart(plot_obj)
            elif routing == "table":
                data_wrangled = result.get("data_wrangled")
                if data_wrangled is not None:
                    if not isinstance(data_wrangled, pd.DataFrame):
                        data_wrangled = pd.DataFrame(data_wrangled)
                    df_index = len(st.session_state.dataframes)
                    st.session_state.dataframes.append(data_wrangled)
                    msgs.add_ai_message(f"DATAFRAME_INDEX:{df_index}")
                    st.dataframe(data_wrangled)

    except Exception as e:
        st.error(f"Starter insights generation failed: {e}")

# ---------------------------
# Chat Input for User Queries
# ---------------------------

if question := st.chat_input("Enter your question here:", key="query_input"):
    if not st.session_state["OPENAI_API_KEY"]:
        st.error("Please enter your OpenAI API Key to proceed.")
        st.stop()

    with st.spinner("Thinking..."):
        st.chat_message("human").write(question)
        msgs.add_user_message(question)

        try:
            pandas_data_analyst.invoke_agent(user_instructions=question, data_raw=df)
            result = pandas_data_analyst.get_response()
        except Exception as e:
            st.chat_message("ai").write(
                "An error occurred while processing your query. Please try again."
            )
            msgs.add_ai_message("An error occurred while processing your query. Please try again.")
            st.stop()

        routing = result.get("routing_preprocessor_decision")

        if routing == "chart" and not result.get("plotly_error", False):
            plot_data = result.get("plotly_graph")
            if plot_data:
                plot_obj = pio.from_json(json.dumps(plot_data)) if isinstance(plot_data, dict) else plot_data
                plot_index = len(st.session_state.plots)
                st.session_state.plots.append(plot_obj)
                msgs.add_ai_message(f"PLOT_INDEX:{plot_index}")
                st.plotly_chart(plot_obj)
            else:
                st.chat_message("ai").write("The agent did not return a valid chart.")
                msgs.add_ai_message("The agent did not return a valid chart.")

        elif routing == "table":
            data_wrangled = result.get("data_wrangled")
            if data_wrangled is not None:
                if not isinstance(data_wrangled, pd.DataFrame):
                    data_wrangled = pd.DataFrame(data_wrangled)
                df_index = len(st.session_state.dataframes)
                st.session_state.dataframes.append(data_wrangled)
                msgs.add_ai_message(f"DATAFRAME_INDEX:{df_index}")
                st.dataframe(data_wrangled)
            else:
                st.chat_message("ai").write("No table data was returned by the agent.")
                msgs.add_ai_message("No table data was returned by the agent.")
        else:
            data_wrangled = result.get("data_wrangled")
            if data_wrangled is not None:
                if not isinstance(data_wrangled, pd.DataFrame):
                    data_wrangled = pd.DataFrame(data_wrangled)
                df_index = len(st.session_state.dataframes)
                st.session_state.dataframes.append(data_wrangled)
                msgs.add_ai_message(f"DATAFRAME_INDEX:{df_index}")
                st.dataframe(data_wrangled)
            else:
                response_text = "An error occurred while processing your query. Please try again."
                msgs.add_ai_message(response_text)
                st.chat_message("ai").write(response_text)