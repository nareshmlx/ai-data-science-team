# BUSINESS SCIENCE
# Pandas Data Analyst App with OpenRouter
# -----------------------

# This app is designed to help you analyze data and create data visualizations from natural language requests.

# Imports
# !pip install git+https://github.com/business-science/ai-data-science-team.git --upgrade

import warnings
import os
import logging

# Suppress warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', message='.*torch.classes.*')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow warnings

# Suppress streamlit logger warnings
logging.getLogger('streamlit').setLevel(logging.ERROR)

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


# * APP INPUTS ----

# HARDCODED API KEY - Replace with your actual OpenRouter API key
OPENROUTER_API_KEY = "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"

MODEL_LIST = [
    "anthropic/claude-3.5-sonnet",
    "anthropic/claude-3-opus",
    "openai/gpt-4o",
    "openai/gpt-4o-mini",
    "google/gemini-pro-1.5",
    "meta-llama/llama-3.1-70b-instruct",
]
TITLE = "Pandas Data Analyst AI Copilot"

# ---------------------------
# Streamlit App Configuration
# ---------------------------

st.set_page_config(
    page_title=TITLE,
    page_icon="📊",
)
st.title(TITLE)

st.markdown("""
Welcome to the Pandas Data Analyst AI. Upload a CSV or Excel file and ask questions about the data.  
The AI agent will analyze your dataset and return either data tables or interactive charts.
""")

with st.expander("Example Questions", expanded=False):
    st.write(
        """
        ##### Bikes Data Set:
        
        -  Show the top 5 bike models by extended sales.
        -  Show the top 5 bike models by extended sales in a bar chart.
        -  Show the top 5 bike models by extended sales in a pie chart.
        -  Make a plot of extended sales by month for each bike model. Use a color to identify the bike models.
        """
    )

# ---------------------------
# Validate API Key
# ---------------------------

if not OPENROUTER_API_KEY or OPENROUTER_API_KEY == "your-openrouter-api-key-here":
    st.error("❌ Please set your OpenRouter API Key in the code (OPENROUTER_API_KEY variable)")
    st.info("Get your API key at https://openrouter.ai/keys")
    st.stop()

# Set the API key in session state
st.session_state["OPENROUTER_API_KEY"] = OPENROUTER_API_KEY

# Test OpenRouter API Key
client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1"
)

# # Test the API key
# try:
#     models = client.models.list()
#     st.sidebar.success("✓ API Key is valid!")
# except Exception as e:
#     st.sidebar.error(f"Invalid API Key: {e}")
#     st.stop()


# * OpenRouter Model Selection

model_option = st.sidebar.selectbox("Choose Model", MODEL_LIST, index=2)

# Display model info
st.sidebar.info(f"**Selected Model:** {model_option}")

llm = ChatOpenAI(
    model=model_option,
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/your-repo",  # Optional: Add your site URL
        "X-Title": "Pandas Data Analyst"  # Optional: Add your app name
    }
)


# ---------------------------
# Helper Functions
# ---------------------------

def analyze_data_and_suggest_visualizations(df, llm):
    """
    Analyze the dataset and suggest appropriate visualizations
    """
    # Get basic info about the dataset (limit to first 10 columns to reduce token usage)
    column_info = []
    for col in list(df.columns)[:10]:  # Limit to 10 columns
        dtype = str(df[col].dtype)
        nunique = min(df[col].nunique(), 100)  # Cap at 100
        
        col_info = {
            'name': col,
            'type': dtype,
            'unique_values': nunique
        }
        column_info.append(col_info)
    
    # Create a more concise prompt
    prompt = f"""Analyze this dataset and suggest 3 visualizations.

Dataset: {len(df)} rows, {len(df.columns)} columns

Columns: {json.dumps(column_info, default=str)}

Return JSON array with: title, chart_type, variables (list), insight, query

Example: {{"title":"Sales Trend","chart_type":"line","variables":["date","sales"],"insight":"Shows sales over time","query":"Show sales trend over time"}}

Return ONLY valid JSON array, no markdown."""
    
    try:
        # Create a new LLM instance with lower max_tokens for this specific request
        from langchain_openai import ChatOpenAI
        
        suggestion_llm = ChatOpenAI(
            model=llm.model_name,
            api_key=llm.openai_api_key,
            base_url=llm.openai_api_base,
            default_headers=llm.default_headers,
            max_tokens=1000,  # Limit response tokens
            temperature=0.7
        )
        
        response = suggestion_llm.invoke(prompt)
        content = response.content.strip()
        
        # Clean JSON from markdown
        if '```' in content:
            content = content.split('```')[1]
            if content.startswith('json'):
                content = content[4:]
            content = content.strip()
        
        suggestions = json.loads(content)
        return suggestions[:3]  # Return max 3 suggestions
    except Exception as e:
        st.warning(f"Could not generate AI suggestions: {str(e)}")
        return []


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

if "suggestions" not in st.session_state:
    st.session_state.suggestions = []

if "current_file" not in st.session_state:
    st.session_state.current_file = None

if "auto_query" not in st.session_state:
    st.session_state.auto_query = ""

# ---------------------------
# File Upload and Data Preview
# ---------------------------

st.markdown("""
Upload a CSV or Excel file and ask questions about your data.  
The AI agent will analyze your dataset and return either data tables or interactive charts.
""")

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
    
    # Display dataset info
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Rows", df.shape[0])
    with col2:
        st.metric("Columns", df.shape[1])
    with col3:
        st.metric("Memory", f"{df.memory_usage(deep=True).sum() / 1024:.1f} KB")
    
    # ---------------------------
    # Smart Visualization Suggestions
    # ---------------------------
    
    st.markdown("---")
    st.subheader("🎯 AI-Powered Visualization Suggestions")
    
    # Add a button to generate suggestions (instead of auto-generating)
    col_btn1, col_btn2 = st.columns([1, 3])
    with col_btn1:
        generate_suggestions = st.button("🔮 Get AI Suggestions", use_container_width=True)
    with col_btn2:
        st.markdown("*Click to analyze your data and get chart recommendations*")
    
    if generate_suggestions:
        with st.spinner("🤖 Analyzing your dataset..."):
            st.session_state.suggestions = analyze_data_and_suggest_visualizations(df, llm)
            st.session_state.current_file = uploaded_file.name
    
    if st.session_state.suggestions:
        # Display suggestions in expandable cards
        for idx, suggestion in enumerate(st.session_state.suggestions):
            with st.expander(f"📊 {suggestion.get('title', f'Suggestion {idx+1}')}", expanded=(idx==0)):
                col_a, col_b = st.columns([3, 1])
                
                with col_a:
                    st.markdown(f"**Chart Type:** `{suggestion.get('chart_type', 'N/A')}`")
                    st.markdown(f"**Variables:** {', '.join(suggestion.get('variables', []))}")
                    st.markdown(f"**Insight:** {suggestion.get('insight', 'N/A')}")
                    st.markdown(f"**Query:** *\"{suggestion.get('query', 'N/A')}\"*")
                
                with col_b:
                    if st.button(f"Generate", key=f"gen_{idx}", use_container_width=True):
                        # Auto-fill the query in the chat input
                        st.session_state.auto_query = suggestion.get('query', '')
                        st.rerun()
    else:
        st.info("Click 'Get AI Suggestions' to analyze your dataset.")
    
    st.markdown("---")
    
else:
    st.info("Please upload a CSV or Excel file to get started.")
    st.stop()


def display_chat_history():
    for msg in msgs.messages:
        with st.chat_message(msg.type):
            if "PLOT_INDEX:" in msg.content:
                plot_index = int(msg.content.split("PLOT_INDEX:")[1])
                st.plotly_chart(
                    st.session_state.plots[plot_index], key=f"history_plot_{plot_index}"
                )
            elif "DATAFRAME_INDEX:" in msg.content:
                df_index = int(msg.content.split("DATAFRAME_INDEX:")[1])
                st.dataframe(
                    st.session_state.dataframes[df_index],
                    key=f"history_dataframe_{df_index}",
                )
            else:
                st.write(msg.content)


# Render current messages from StreamlitChatMessageHistory
st.subheader("💬 Chat History")
display_chat_history()

# ---------------------------
# AI Agent Setup
# ---------------------------

LOG = False

# Suppress agent output if needed
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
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
# Chat Input and Agent Invocation
# ---------------------------

# Check if there's an auto-query from suggestion buttons
if "auto_query" in st.session_state and st.session_state.auto_query:
    question = st.session_state.auto_query
    st.session_state.auto_query = ""  # Clear it
else:
    question = st.chat_input("Enter your question here:", key="query_input")

if question:
    with st.spinner("🤖 Analyzing your data..."):
        st.chat_message("human").write(question)
        msgs.add_user_message(question)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pandas_data_analyst.invoke_agent(
                    user_instructions=question,
                    data_raw=df,
                )
                result = pandas_data_analyst.get_response()
        except Exception as e:
            error_msg = f"An error occurred: {str(e)[:100]}"
            st.chat_message("ai").write(
                "An error occurred while processing your query. Please try again."
            )
            msgs.add_ai_message(
                "An error occurred while processing your query. Please try again."
            )
            with st.expander("View Error Details"):
                st.error(error_msg)
            st.stop()

        routing = result.get("routing_preprocessor_decision")

        if routing == "chart" and not result.get("plotly_error", False):
            # Process chart result
            plot_data = result.get("plotly_graph")
            if plot_data:
                # Convert dictionary to JSON string if needed
                if isinstance(plot_data, dict):
                    plot_json = json.dumps(plot_data)
                else:
                    plot_json = plot_data
                plot_obj = pio.from_json(plot_json)
                response_text = "📊 Here's your chart:"
                # Store the chart
                plot_index = len(st.session_state.plots)
                st.session_state.plots.append(plot_obj)
                msgs.add_ai_message(response_text)
                msgs.add_ai_message(f"PLOT_INDEX:{plot_index}")
                st.chat_message("ai").write(response_text)
                st.plotly_chart(plot_obj, use_container_width=True)
            else:
                st.chat_message("ai").write("The agent did not return a valid chart.")
                msgs.add_ai_message("The agent did not return a valid chart.")

        elif routing == "table":
            # Process table result
            data_wrangled = result.get("data_wrangled")
            if data_wrangled is not None:
                response_text = "📋 Here's your data table:"
                # Ensure data_wrangled is a DataFrame
                if not isinstance(data_wrangled, pd.DataFrame):
                    data_wrangled = pd.DataFrame(data_wrangled)
                df_index = len(st.session_state.dataframes)
                st.session_state.dataframes.append(data_wrangled)
                msgs.add_ai_message(response_text)
                msgs.add_ai_message(f"DATAFRAME_INDEX:{df_index}")
                st.chat_message("ai").write(response_text)
                st.dataframe(data_wrangled, use_container_width=True)
            else:
                st.chat_message("ai").write("No table data was returned by the agent.")
                msgs.add_ai_message("No table data was returned by the agent.")
        else:
            # Fallback if routing decision is unclear or if chart error occurred
            data_wrangled = result.get("data_wrangled")
            if data_wrangled is not None:
                response_text = (
                    "⚠️ There was an issue with generating the chart. "
                    "Returning the data table instead:"
                )
                if not isinstance(data_wrangled, pd.DataFrame):
                    data_wrangled = pd.DataFrame(data_wrangled)
                df_index = len(st.session_state.dataframes)
                st.session_state.dataframes.append(data_wrangled)
                msgs.add_ai_message(response_text)
                msgs.add_ai_message(f"DATAFRAME_INDEX:{df_index}")
                st.chat_message("ai").write(response_text)
                st.dataframe(data_wrangled, use_container_width=True)
            else:
                response_text = (
                    "❌ An error occurred while processing your query. Please try again."
                )
                msgs.add_ai_message(response_text)
                st.chat_message("ai").write(response_text)

# ---------------------------
# Sidebar: Additional Controls
# ---------------------------

st.sidebar.markdown("---")

# Refresh suggestions button
if st.sidebar.button("🔄 Refresh Suggestions"):
    if "suggestions" in st.session_state:
        del st.session_state.suggestions
    st.rerun()

# Clear chat history button
if st.sidebar.button("🗑️ Clear Chat History"):
    msgs.clear()
    st.session_state.plots = []
    st.session_state.dataframes = []
    st.rerun()