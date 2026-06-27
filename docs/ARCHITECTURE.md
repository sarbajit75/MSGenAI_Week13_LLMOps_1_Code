# High-Level Architecture

## Purpose

This project is a Streamlit-based supply chain analytics assistant. It lets users ask natural language questions about the DataCo supply chain dataset, generates either Python/Pandas or DuckDB SQL to answer the question, validates generated code with an LLM judge, executes the approved code, optionally retrieves domain context from a vector store, and synthesizes a final analyst-style response.

## System Context

```mermaid
flowchart LR
    User[Business user] --> UI[Streamlit chat UI]
    UI --> Assistant[SupplyChainAssistant]
    Assistant --> Prompts[Prompty prompt templates]
    Assistant --> LLM[Main LLM]
    Assistant --> Judge[Judge LLM]
    Assistant --> Data[DataCo CSV dataset]
    Assistant --> SQL[DuckDB in-memory engine]
    Assistant --> Python[Python/Pandas execution]
    Assistant --> Vector[Vector store]
    Vector --> Chroma[Local ChromaDB]
    Vector --> AzureSearch[Azure AI Search]
    LLM --> OpenAI[OpenAI or Azure OpenAI]
    Judge --> OpenAI
```

## Main Components

| Component | File | Responsibility |
| --- | --- | --- |
| Streamlit UI | `src/app.py` | Chat interface, sidebar model/API configuration, conversation state, display of responses, generated code, raw results, and plots. |
| Orchestrator | `src/chain.py` | Implements `SupplyChainAssistant`, initializes data, LLMs, tools, prompt chains, and coordinates the full query pipeline. |
| Data ingestion | `src/ingestion.py` | Loads the CSV dataset, normalizes column names, converts date columns, creates schema context, and indexes domain documents when present. |
| SQL execution | `src/sql_tools.py` | Registers the dataframe as an in-memory DuckDB table named `supply_chain` and executes generated SQL. |
| Vector store abstraction | `src/vector_store.py` | Provides a common interface for local ChromaDB and Azure AI Search retrieval. |
| Configuration | `src/config.py` | Loads `.env` values, centralizes OpenAI/Azure/vector-store settings, and configures logging/tracing. |
| Prompt templates | `prompts/*.prompty` | Versioned prompts for intent routing, Python generation, SQL generation, code judging, and response synthesis. |
| Evaluation | `evaluations/eval_script.py` | Runs golden questions through the assistant and evaluates responses with Ragas metrics. |

## Runtime Query Flow

```mermaid
sequenceDiagram
    participant U as User
    participant UI as Streamlit UI
    participant A as SupplyChainAssistant
    participant I as Intent LLM
    participant G as Generation LLM
    participant J as Judge LLM
    participant E as Execution Tool
    participant V as Vector Store
    participant R as Response LLM

    U->>UI: Ask supply chain question
    UI->>A: execute_query(user_query)
    A->>I: Classify validity and route
    I-->>A: JSON: valid + python/sql
    A->>G: Generate Python or SQL using schema
    G-->>A: Code/query
    A->>J: Evaluate safety and correctness
    J-->>A: JSON verdict
    alt approved Python
        A->>E: Execute against dataframe with pd/plt/sns
    else approved SQL
        A->>E: Execute in DuckDB against supply_chain table
    else rejected
        A-->>UI: Rejection or retry result
    end
    E-->>A: Result dataframe/scalar/plot
    A->>V: similarity_search(user_query)
    V-->>A: Relevant domain context
    A->>R: Synthesize answer from query, result, context
    R-->>A: Final response
    A-->>UI: Response + code + data/plot
    UI-->>U: Display answer
```

## Data Architecture

- Primary structured data lives in `data/DataCoSupplyChainDataset.csv`.
- `DataIngestion.load_data()` reads the CSV with `latin-1` encoding.
- Column names are normalized to lowercase snake-style names.
- `order_date_dateorders` and `shipping_date_dateorders` are converted to datetime when present.
- A convenience `order_date` column is added when `order_date_dateorders` exists.
- Schema and a three-row sample are passed into generation prompts so the model can use real column names.
- Optional unstructured domain knowledge is expected at `data/domain_knowledge.txt`; when present, it is chunked and indexed into the configured vector store.

## LLM and Prompt Architecture

The assistant uses a prompt-per-stage pipeline:

1. `intent_classification.prompty` validates whether a query belongs to the supply chain domain and chooses `python` or `sql`.
2. `code_generation.prompty` creates Pandas code for analysis, calculations, and plots.
3. `sql_generation.prompty` creates DuckDB-compatible SQL for retrieval and aggregation.
4. `code_evaluation.prompty` acts as the LLM judge and returns a JSON safety/correctness verdict.
5. `response_synthesis.prompty` turns raw execution results and retrieved context into a concise answer.

The main model defaults to `gpt-5-mini` through Azure OpenAI deployment settings. The judge defaults to `gpt-4.1`. If Azure credentials are absent, the code falls back to standard OpenAI LangChain clients.

## Execution Architecture

The system supports two execution paths:

- Python path: Generated Python is executed with `exec()` against a limited global context containing `df`, `pd`, `plt`, and `sns`. The generated code must assign its answer to `result`; plots should assign a matplotlib figure to `fig`.
- SQL path: Generated SQL runs through DuckDB against an in-memory registered dataframe table called `supply_chain`.

The LLM judge is the main guardrail before execution. It checks for file manipulation, system calls, infinite loops, basic syntax, and whether the generated code answers the user query.

## Retrieval Architecture

`src/vector_store.py` defines a small vector-store interface with:

- `add_documents(documents)`
- `similarity_search(query, k)`

Two backends are supported:

- `ChromaVectorStore`: local persistent ChromaDB under `chroma_db/`.
- `AzureVectorStore`: Azure AI Search using `AZURE_SEARCH_ENDPOINT`, `AZURE_SEARCH_KEY`, and `AZURE_SEARCH_INDEX`.

Embeddings use Azure OpenAI embeddings when Azure configuration is present, otherwise OpenAI embeddings.

## Evaluation Architecture

The evaluation script:

1. Loads `data/golden_dataset.json`.
2. Runs each golden question through `SupplyChainAssistant`.
3. Builds a Hugging Face `Dataset`.
4. Runs Ragas metrics:
   - `faithfulness`
   - `answer_relevancy`

The script currently uses the assistant's returned `data` field as evaluation context, which is useful as a lightweight baseline but does not fully separate retrieved context from computed tabular results.

## Configuration

Environment variables are defined in `.env.example`:

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | Standard OpenAI fallback API key. |
| `AZURE_OPENAI_API_KEY` | Azure OpenAI API key. |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI endpoint URL. |
| `AZURE_OPENAI_API_VERSION` | Azure OpenAI API version. |
| `AZURE_DEPLOYMENT` | Main chat model deployment. |
| `AZURE_JUDGE_DEPLOYMENT` | Judge model deployment. |
| `AZURE_EMBEDDING_DEPLOYMENT` | Embedding model deployment. |
| `VECTOR_STORE_TYPE` | `chroma` or `azure`. |
| `AZURE_SEARCH_ENDPOINT` | Azure AI Search endpoint for production retrieval. |
| `AZURE_SEARCH_KEY` | Azure AI Search key. |
| `AZURE_SEARCH_INDEX` | Azure AI Search index name. |

The Streamlit sidebar can override Azure OpenAI key, endpoint, API version, main model deployment, and judge model deployment at runtime.

## Deployment View

The `Dockerfile` packages the Streamlit app:

- Base image: `python:3.10-slim`
- Installs dependencies from `requirements.txt`
- Copies `src/`, `data/`, and `prompts/`
- Exposes port `8501`
- Starts Streamlit at `0.0.0.0:8501`

The app can run locally with:

```bash
streamlit run src/app.py
```

## Key Quality Attributes

- Modularity: UI, orchestration, ingestion, execution, vector store, prompts, and evaluation are separated.
- Configurability: Model deployments and vector-store backend are environment-driven.
- Explainability: Generated code and raw results are visible in the UI.
- Evaluation readiness: Golden dataset and Ragas script provide a starting point for regression measurement.
- Deployment portability: The Dockerfile supports local container execution and cloud app hosting.

## Review Observations and Improvement Opportunities

1. Code execution is still high risk because generated Python is ultimately passed to `exec()`. The judge reduces risk, but stronger sandboxing, AST validation, or a restricted execution service would be safer for production.
2. SQL guardrails rely mostly on prompting and judge review. Adding deterministic SQL validation, such as allowing only `SELECT` statements, would reduce accidental or malicious operations.
3. `README.md` references `api.py`, `tests/`, and `infra/`, but the current repository does not include those files/directories. The docs should be aligned with the actual project structure.
4. `data/domain_knowledge.txt` is referenced by ingestion but is not present in the repository. Retrieval will be skipped unless this file is added.
5. Evaluation context currently comes from the assistant's `data` output, not the vector retrieval output. Capturing retrieved documents separately would make Ragas faithfulness evaluation more meaningful.
6. The retry loop regenerates code after judge rejection but does not pass judge feedback back into the generator. Feeding `feedback` and `suggestion` into the next generation attempt would improve recovery.
7. Some configured versions differ across files, for example prompt docs mention `gpt-4.2` for judging while code and `.env.example` use `gpt-4.1`.
8. Tests are referenced in configuration and docs, but no `tests/` directory is currently present. Adding focused tests around ingestion, SQL execution, routing mocks, and output parsing would improve maintainability.

