import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from agent_orchestrator import run_multi_agent_workflow

st.set_page_config(
    page_title="Autonomous AI Agent Orchestrator & Router", page_icon="🤖", layout="wide"
)

st.title("🤖 Autonomous Multi-Agent Orchestrator & Semantic Tool Router")
st.markdown(
    "Production AI Engineering agentic gateway built with **Python**, **Scikit-Learn"
    " (Calibrated Semantic Intent Router)**, **NumPy**, and **Streamlit** to decompose"
    " complex requests, route subtasks across specialized deterministic agents, and audit"
    " execution traces."
)

SAMPLE_WORKFLOWS = [
    "Calculate 95% Monte Carlo VaR and CVaR for our portfolio and audit Solidity reentrancy compliance.",
    "Check Population Stability Index PSI covariate drift and summarize hybrid TF-IDF SVD RAG grounding.",
    "Simulate portfolio Sharpe ratio optimization, verify BFT finality slashing, and evaluate model retraining triggers.",
    "Explain how sliding-window document chunking improves citation-grounded retrieval accuracy.",
]

with st.sidebar:
  st.header("Orchestrator Control Plane")
  selected_workflow = st.selectbox("Sample Multi-Agent Prompts", SAMPLE_WORKFLOWS)
  conf_thresh = st.slider("Fallback Routing Confidence Threshold", 0.20, 0.70, 0.35, 0.05)
  st.caption(
      "Subtasks scoring below the confidence threshold automatically fall back to the "
      "RAG Knowledge Agent for grounded documentation lookup."
  )

user_prompt = st.text_area("Multi-Step Engineering Objective", value=selected_workflow, height=95)

res = run_multi_agent_workflow(user_prompt=user_prompt, confidence_threshold=conf_thresh)
trace_df = res["trace_df"]
dist_df = res["dist_df"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Decomposed Subtasks", f"{res['total_steps']}")
m2.metric("Agents Activated", f"{trace_df['routed_agent'].nunique()} / 4")
m3.metric("Simulated Tool Latency", f"{res['total_tool_latency_ms']:.1f} ms")
m4.metric("Total Token Budget", f"{res['total_tokens']:,} tokens")

st.subheader("1. Synthesized Multi-Agent Execution Output")
st.success(res["final_synthesis"])

st.divider()

c_left, c_right = st.columns([1.25, 1])

with c_left:
  st.subheader("2. Step-by-Step Agent Execution Trace")
  st.dataframe(trace_df, use_container_width=True, hide_index=True)

with c_right:
  st.subheader("3. Semantic Router Probability Distribution")
  agent_cols = [c for c in dist_df.columns if c != "step"]
  fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=150)

  x = np.arange(len(dist_df))
  bottom = np.zeros(len(dist_df))
  palette = ["#2563eb", "#10b981", "#f59e0b", "#7c3aed"]

  for idx, col in enumerate(agent_cols):
    vals = dist_df[col].to_numpy()
    ax.bar(x, vals, bottom=bottom, width=0.52, color=palette[idx % len(palette)], label=col)
    bottom += vals

  ax.set_xticks(x)
  ax.set_xticklabels(dist_df["step"], fontsize=9.0)
  ax.set_ylim(0, 1.08)
  ax.set_ylabel("Calibrated Routing Probability")
  ax.set_title("Subtask Intent Routing Confidence Breakdown", fontsize=10.6, fontweight="bold")
  ax.grid(axis="y", linestyle="--", alpha=0.35)
  ax.legend(fontsize=7.8, loc="upper right")
  plt.tight_layout()
  st.pyplot(fig)
