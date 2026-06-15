import os
from typing import TypedDict

import streamlit as st
from dotenv import load_dotenv

from tavily import TavilyClient

from langgraph.graph import StateGraph, END

from langchain_openai import ChatOpenAI


# ==========================
# ENV
# ==========================

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# ==========================
# LLM
# ==========================

llm = ChatOpenAI(
    model="openai/gpt-4o-mini",
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
    temperature=0.3
)

tavily = TavilyClient(api_key=TAVILY_API_KEY)

# ==========================
# STATE
# ==========================

class ResearchState(TypedDict):
    query: str
    plan: str
    retrieved_docs: str
    analysis: str
    insights: str
    report: str


# ==========================
# AGENT 1
# Research Planner
# ==========================

def planner_agent(state):

    prompt = f"""
    Break the following research question
    into 5 research subtopics.

    Question:
    {state['query']}

    Return concise bullet points.
    """

    response = llm.invoke(prompt)

    return {
        "plan": response.content
    }


# ==========================
# AGENT 2
# Retriever
# ==========================

def retriever_agent(state):

    search_results = tavily.search(
        query=state["query"],
        max_results=5
    )

    docs = []

    for result in search_results["results"]:
        docs.append(
            f"""
TITLE: {result['title']}

CONTENT:
{result['content']}

URL:
{result['url']}
"""
        )

    combined = "\n\n".join(docs)

    return {
        "retrieved_docs": combined
    }


# ==========================
# AGENT 3
# Critical Analysis
# ==========================

def analysis_agent(state):

    prompt = f"""
    You are a critical research analyst.

    Research Plan:
    {state['plan']}

    Sources:
    {state['retrieved_docs']}

    Tasks:
    1. Summarize findings
    2. Highlight contradictions
    3. Evaluate credibility

    Produce detailed analysis.
    """

    response = llm.invoke(prompt)

    return {
        "analysis": response.content
    }


# ==========================
# AGENT 4
# Insight Generator
# ==========================

def insight_agent(state):

    prompt = f"""
    Based on the analysis below:

    {state['analysis']}

    Generate:

    - Key insights
    - Emerging trends
    - Risks
    - Opportunities
    - Future predictions

    Be evidence based.
    """

    response = llm.invoke(prompt)

    return {
        "insights": response.content
    }


# ==========================
# AGENT 5
# Report Builder
# ==========================

def report_agent(state):

    prompt = f"""
    Create a professional research report.

    QUESTION:
    {state['query']}

    ANALYSIS:
    {state['analysis']}

    INSIGHTS:
    {state['insights']}

    Format:

    # Executive Summary

    # Key Findings

    # Contradictions

    # Insights

    # Future Outlook

    # References
    """

    response = llm.invoke(prompt)

    return {
        "report": response.content
    }


# ==========================
# LANGGRAPH
# ==========================

graph = StateGraph(ResearchState)

graph.add_node("planner", planner_agent)
graph.add_node("retriever", retriever_agent)
graph.add_node("analysis", analysis_agent)
graph.add_node("insight", insight_agent)
graph.add_node("report", report_agent)

graph.set_entry_point("planner")

graph.add_edge("planner", "retriever")
graph.add_edge("retriever", "analysis")
graph.add_edge("analysis", "insight")
graph.add_edge("insight", "report")
graph.add_edge("report", END)

app = graph.compile()

# ==========================
# STREAMLIT UI
# ==========================

st.set_page_config(
    page_title="Multi-Agent Deep Researcher",
    layout="wide"
)

st.title("🔬 Multi-Agent AI Deep Researcher")

query = st.text_input(
    "Research Question",
    placeholder="Future of AI Agents in Healthcare"
)

if st.button("Run Research"):

    with st.spinner("Researching..."):

        result = app.invoke(
            {
                "query": query
            }
        )

    st.success("Research Complete")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Plan",
            "Sources",
            "Analysis",
            "Insights",
            "Final Report"
        ]
    )

    with tab1:
        st.markdown(result["plan"])

    with tab2:
        st.text(result["retrieved_docs"])

    with tab3:
        st.markdown(result["analysis"])

    with tab4:
        st.markdown(result["insights"])

    with tab5:
        st.markdown(result["report"])