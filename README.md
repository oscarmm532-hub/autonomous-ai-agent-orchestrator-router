# Autonomous Multi-Agent Orchestrator & Semantic Tool Router

A production AI Engineering agentic gateway built with **Python**, **Scikit-Learn (Calibrated Semantic Intent Router)**, **NumPy**, **Matplotlib**, and **Streamlit** that decomposes compound engineering requests into atomic subtasks, dynamically routes execution across specialized deterministic agents, and logs step-by-step execution traces and token telemetry.

🚀 **Live Demo:** [Try the Autonomous Agent Orchestrator Here](https://oscar-agent-orchestrator.streamlit.app/)

## Multi-Agent Routing & Execution Architecture
```mermaid
flowchart LR
    A["Compound Engineering Objective"] --> B["Task Decomposer<br/>Atomic Subtask Splitter"]
    B --> C["Calibrated Semantic Router<br/>TF-IDF + Sigmoid Classifier"]
    C --> D1["Quant & Risk Agent<br/>Monte Carlo VaR / CVaR"]
    C --> D2["Web3 & Security Agent<br/>Solidity AST & AMM Audit"]
    C --> D3["MLOps & Drift Agent<br/>PSI & KS Governance"]
    C --> D4["RAG Knowledge Agent<br/>Citation-Grounded Lookup"]
    D1 & D2 & D3 & D4 --> E["Execution Trace & Telemetry<br/>Final Synthesized Response"]
```

## Project Structure
* `src/agent_orchestrator.py` — Decomposes multi-clause user objectives into subtasks, computes calibrated routing probabilities across four specialized agents (`Quant & Risk`, `Web3 & Security`, `MLOps & Drift`, `RAG Knowledge`), enforces confidence-based fallback routing, executes deterministic domain tools, and records latency and token telemetry.
* `app.py` — Interactive Streamlit control plane displaying synthesized multi-agent responses, step-by-step tool invocation traces, and stacked routing probability charts.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Calibrated Semantic Intent Routing:** Uses cross-validated sigmoid probability calibration over n-gram TF-IDF features to assign confidence scores across domain-specific agents rather than relying on brittle keyword matching.
* **Confidence-Gated Fallback Safety:** Automatically reroutes ambiguous subtasks scoring below the confidence threshold to the `RAG Knowledge Agent` for grounded documentation retrieval.
* **End-to-End Agent Observability:** Tracks per-step latency (`ms`), token consumption, and deterministic tool invocation signatures for production auditability.

<img width="938" height="391" alt="image" src="https://github.com/user-attachments/assets/8ff01bf0-1454-470a-b2e7-1f49bc4e3841" />
