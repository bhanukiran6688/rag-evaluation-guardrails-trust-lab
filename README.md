# RAG Evaluation, Guardrails & Trust Lab

> A practical Python framework for evaluating adaptive RAG and agentic AI systems across retrieval quality, groundedness, citation validity, refusal behavior, regression stability, and trust guardrails.

---

## 📌 1. Project Description

This project is a modular Python 3.12 evaluation framework for RAG-enabled and agentic AI applications. It is designed to help teams measure whether a system is:

- retrieving the right evidence,
- grounding responses in retrieved context,
- attaching valid citations,
- refusing when it should,
- maintaining answer quality over time,
- and avoiding regressions across model or prompt changes.

The framework supports offline evaluation, regression-style comparison, lightweight online evaluation hooks, and configurable guardrail checks for trust-oriented validation.

It is intentionally lightweight and implementation-focused:
- Pydantic v2 for typed models,
- `requirements.txt`-based dependency management,
- Azure OpenAI and Gemini Flash Lite as swappable LLM providers,
- no orchestration stack,
- no production observability platform,
- no ingestion pipeline.

---

## 🎯 2. Goal and Scope

### Goal
Build a practical, extensible evaluation layer for adaptive RAG / agentic AI systems that can assess both retrieval effectiveness and response trustworthiness.

### Scope
This project includes:

- retrieval effectiveness evaluation,
- groundedness / faithfulness checks,
- citation correctness validation,
- refusal correctness evaluation,
- answer-quality scoring,
- regression-style comparison,
- retrieval diagnostics,
- guardrail-based answer validation,
- lightweight online evaluation hooks,
- agent decision evaluation for adaptive RAG flows.

### Out of Scope
This project does not include:

- full document ingestion pipelines,
- vector database setup,
- orchestration frameworks,
- production tracing/observability platforms,
- frontend UI,
- deployment infrastructure,
- benchmark-scale distributed evaluation.

---

## 🔄 3. Execution Flow

Below is the end-to-end execution flow from request input to final response scoring.

### End-to-End Flow

1. **User / test case input arrives**
   - A request prompt is provided through an offline dataset or online hook.

2. **Evaluation case is constructed**
   - The framework creates an `EvalCase` containing:
     - prompt,
     - expected answer,
     - expected refusal behavior,
     - expected evidence.

3. **Retrieval output is attached**
   - Retrieved chunks are stored in `RetrievalResult`.
   - Each chunk includes:
     - `document_id`
     - `chunk_id`
     - rank
     - score
     - chunk text
     - optional metadata

4. **Model answer is captured**
   - Final system output is stored in `AnswerOutput`.
   - This includes:
     - answer text,
     - citations,
     - refusal flag,
     - refusal reason.

5. **Core evaluations are executed**
   - Retrieval metrics are computed:
     - Precision@k
     - Recall@k
     - MRR
   - Citation checks are computed.
   - Groundedness checks are computed.
   - Refusal checks are computed.
   - Trait-based answer scoring is computed.

6. **Diagnostics are generated**
   - Missing expected evidence is detected.
   - First relevant rank is measured.
   - Retrieval coverage gaps are highlighted.

7. **Guardrails are applied**
   - Missing citations
   - Unsupported citations
   - Weak grounding
   - Refusal quality mismatch

8. **Evaluation result is assembled**
   - The framework returns an `EvalResult` containing:
     - metrics,
     - notes,
     - retrieval result,
     - answer output,
     - guardrail report.

9. **Optional regression comparison runs**
   - A candidate run is compared against a baseline run.
   - Metric deltas and regressions are reported.

10. **Final trust/eval output is written**
    - Results are serialized to JSON under `data/evals/results/`.

### Visual Flow

```text
🧾 Input Prompt / Eval Case
          ↓
📚 Retrieved Evidence
          ↓
🤖 Model Answer + Citations / Refusal
          ↓
📏 Retrieval Metrics
          ↓
🧠 Groundedness + Citation + Refusal Checks
          ↓
🛡️ Guardrail Validation
          ↓
📊 Eval Result / Regression Report
          ↓
💾 JSON Output
````

---

## 🤖 4. List of RAG / Agentic AI Features

### RAG Features Used

* **Retrieval effectiveness evaluation**

  * Precision@k
  * Recall@k
  * Mean Reciprocal Rank (MRR)

* **Retrieval diagnostics**

  * missing expected evidence detection
  * first relevant rank tracking
  * retrieved vs expected evidence counts

* **Groundedness / faithfulness checking**

  * evidence coverage score
  * groundedness score
  * weak grounding flag

* **Citation validation**

  * citation presence scoring
  * citation support scoring
  * unsupported citation rate

* **Offline evaluation workflow**

  * batch evaluation from stored JSON cases

* **Online evaluation hooks**

  * helper utilities for plugging production-style records into the eval pipeline

* **Regression-style evaluation**

  * baseline vs candidate metric comparison
  * per-case deltas
  * regression summary

### Agentic AI Features Used

* **Refusal correctness evaluation**

  * correct refusal
  * over-answering detection
  * missed answer / unnecessary refusal detection

* **Guardrail-driven answer validation**

  * missing citations
  * unsupported citations
  * weak grounding
  * refusal quality validation

* **Agent decision evaluation**

  * expected vs actual action matching
  * unnecessary retrieval detection
  * premature answer detection
  * missed clarification detection

* **Provider abstraction**

  * swappable LLM backend layer for Azure OpenAI and Gemini

---

## 🧰 5. Tech Stack

### Core Stack

* Python 3.12
* Pydantic v2
* pydantic-settings
* `requirements.txt` dependency management

### LLM Providers

* Azure OpenAI
* Google Gemini Flash Lite

### Supporting Libraries

* openai
* google-genai
* httpx
* python-dotenv
* FastAPI *(included for future lightweight service hooks if needed)*

### Project Structure Highlights

* `app/core` → config and logging
* `app/domain` → typed models
* `app/evals` → evaluation logic
* `app/guardrails` → trust checks
* `app/providers` → provider abstraction
* `app/utils` → IO and text utilities
* `scripts` → runnable entry points
* `data/evals` → datasets and outputs

---

## ⚙️ 6. Setup Instructions

### 1. Clone the repository

Clone the repository and move into the project root folder.

### 2. Create and activate a virtual environment

Create a Python 3.12 virtual environment and activate it.

### 3. Install dependencies

Install project dependencies using `requirements.txt`.

### 4. Create local environment file

Copy `.env.example` to `.env`.

### 5. Update environment variables

Set the provider and credentials you want to use.

Example provider options:

* `LLM_PROVIDER=azure_openai`
* `LLM_PROVIDER=gemini`

Required Azure variables:

* `AZURE_OPENAI_API_KEY`
* `AZURE_OPENAI_ENDPOINT`
* `AZURE_OPENAI_CHAT_DEPLOYMENT`

Required Gemini variables:

* `GEMINI_API_KEY`
* `GEMINI_MODEL`

---

## ▶️ 7. Detailed Steps on How to Run & Test

## A. Run Offline Evaluation

This project includes a starter evaluation dataset at:

```text
data/evals/sample_eval_cases.json
```

Run the offline evaluation script from the project root.

### What happens

* loads sample evaluation cases,
* builds retrieval and answer records,
* runs retrieval, groundedness, citation, refusal, trait, and guardrail checks,
* writes results to:

```text
data/evals/results/offline_eval_results.json
```

---

## B. Run Regression Evaluation

To run regression comparison, prepare two files:

```text
data/evals/results/baseline_eval_results.json
data/evals/results/candidate_eval_results.json
```

Then run the regression evaluation script.

### Output

A regression report is written to:

```text
data/evals/results/regression_report.json
```

---

## C. Test Provider Selection

The provider layer is selected by the `.env` file through:

* `LLM_PROVIDER=azure_openai`
* `LLM_PROVIDER=gemini`

The provider factory resolves the correct implementation through:

* `app/providers/factory.py`

This allows the same evaluation flow to run with different underlying LLMs.

---

## D. Test Online Hook Construction

You can construct an evaluation record programmatically using:

* `app/evals/online_hooks.py`

This is useful for integrating production-like traces or request/response payloads into the same evaluation pipeline without building a full online evaluation platform.

---

## E. Programmatic Offline Evaluation

The framework supports programmatic evaluation by:

* loading evaluation cases from JSON,
* building retrieval results,
* building answer outputs,
* executing the offline runner,
* and collecting structured evaluation results.

This is useful for embedding the evaluator inside notebooks, scripts, or internal test harnesses.

---

## F. Recommended Validation Checklist

Before considering a run valid, check:

* ✅ environment variables are set correctly
* ✅ provider credentials are valid
* ✅ sample dataset exists
* ✅ output directory is writable
* ✅ offline results JSON is generated
* ✅ regression report JSON is generated when comparison inputs exist
* ✅ guardrail failures are visible in `notes` and `guardrail_report`

---

## ⚠️ 8. Limitations

This project is intentionally practical and lightweight, so there are known limitations:

* **Heuristic groundedness scoring**

  * Current groundedness checks rely on token overlap rather than deep semantic judgment.

* **Simple correctness/completeness scoring**

  * Trait scoring is token-overlap-based and does not yet perform structured fact matching.

* **No live retrieval pipeline**

  * Retrieval results are expected to be supplied externally or simulated.

* **No vector database integration**

  * This framework evaluates retrieval outputs but does not implement retrieval infrastructure.

* **No built-in test framework yet**

  * Scripts are runnable, but formal `pytest` coverage is not yet added.

* **No production observability**

  * Online hooks exist, but there is no tracing dashboard or telemetry backend.

* **No full multi-step tool execution traces**

  * Agent decision evaluation exists, but full trajectory-level execution analysis is not yet implemented.

* **Citation validation is structural**

  * The current citation validator checks whether citations map to retrieved chunks, not whether quoted claims are semantically exact.

---

## 📄 9. License

MIT