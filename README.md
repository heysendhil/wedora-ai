# Wedora

**Your Intelligent Wedding Planning Assistant**

A GenAI capstone project: a conversational assistant that combines retrieval-augmented
generation, deterministic calculation tools, a LangChain agent, and a LangGraph
orchestration workflow with session memory to help plan a wedding — grounded in
curated cultural/planning knowledge, backed by real arithmetic, not guesswork.

> **Capstone status:** this is a demo/educational project, not a production
> service. See [Limitations](#limitations) and [SECURITY.md](SECURITY.md)
> before considering any real-world deployment.

---

## Table of contents

1. [Problem statement](#problem-statement)
2. [Solution](#solution)
3. [Features](#features)
4. [Architecture](#architecture)
5. [Technology stack](#technology-stack)
6. [LLM architecture](#llm-architecture)
7. [RAG architecture](#rag-architecture)
8. [Vector database](#vector-database)
9. [Tool calling](#tool-calling)
10. [Agent architecture](#agent-architecture)
11. [LangGraph workflow](#langgraph-workflow)
12. [Conversation memory](#conversation-memory)
13. [Evaluation](#evaluation)
14. [Project structure](#project-structure)
15. [Installation](#installation)
16. [Environment variables](#environment-variables)
17. [How to run](#how-to-run)
18. [Example prompts](#example-prompts)
19. [Screenshots](#screenshots)
20. [Demo instructions](#demo-instructions)
21. [Limitations](#limitations)
22. [Future improvements](#future-improvements)

---

## Problem statement

Planning a wedding — especially a multi-day, tradition-rich wedding like a
South Indian one — means juggling two very different kinds of decisions at
once:

- **Cultural/contextual decisions**: which ceremonies to include, how a
  muhurtham (auspicious timing) constrains the whole schedule, what a
  regional tradition actually involves, what to look for in a venue or
  caterer. This knowledge is scattered across articles, family knowledge,
  and vendor conversations, and it's easy to miss something important.
- **Numeric/logistical decisions**: does the budget actually cover catering
  for this many guests? Does the venue fit everyone in one sitting? What
  does a two-day schedule look like once the muhurtham time is fixed? These
  need real arithmetic, not a rough guess — and they change every time a
  single input (guest count, budget) changes.

Generic chatbots handle the first kind of question reasonably (with the risk
of confidently inventing details) and are unreliable at the second — LLMs are
not dependable calculators, and a wrong budget or headcount number is exactly
the kind of mistake that's expensive to discover late. Existing point tools
(spreadsheets, calculators, search engines) each solve one piece, but nothing
combines both, remembers what you've already told it, and tells you clearly
which parts of the answer are sourced knowledge versus calculated numbers
versus the assistant's own suggestion.

## Solution

Wedora is a conversational assistant that routes each request through
whichever combination of capabilities it actually needs:

- If the question is about **traditions, ceremonies, or planning knowledge**,
  it retrieves grounded, cited context from a curated knowledge base (RAG).
- If the question needs **numbers** (budget, catering cost, guest capacity,
  a schedule, a shopping list, venue comparison, travel cost, weather), it
  calls a deterministic, validated calculation tool rather than asking the
  LLM to do arithmetic.
- If it's a **full wedding plan**, it does both, and if the numbers come out
  over budget, it automatically adjusts and recalculates — up to a bounded
  number of attempts — before presenting a final answer that clearly labels
  what came from the knowledge base, what was calculated, and what's the
  assistant's own recommendation.
- Requirements mentioned earlier in the conversation (budget, guest count,
  location, date, style, food preference, duration, previously chosen
  options) are **remembered for the session**, so later messages don't need
  to repeat them.

The result is presented through a Streamlit interface with both a
plain-language chat and structured result panels (budget breakdown, venue
comparison, schedule, shopping list), plus a technical-details view exposing
exactly what was retrieved, what tools ran, and how the underlying LangGraph
workflow routed the request — built for a capstone reviewer to inspect, not
just a wedding to plan.

## Features

- 💬 **Conversational planning** — plain-language chat, no rigid command syntax.
- 📚 **Grounded knowledge retrieval (RAG)** — answers about ceremonies, traditions, venues, catering style, etc. are cited back to a specific knowledge-base document.
- 🧮 **8 deterministic calculation tools** — budget allocation, catering cost, guest capacity, schedule creation, shopping lists, venue comparison, travel cost, and weather — validated and safely dispatched, never LLM-guessed arithmetic.
- 🤖 **Automatic tool/knowledge selection** — the LLM decides per-request whether RAG, tools, both, or neither are needed.
- 🕸️ **LangGraph-orchestrated workflow** — an explicit, typed state graph with conditional routing and a self-correcting budget-optimization loop (bounded, never infinite).
- 🧠 **Session memory** — mention your budget once; later messages ("increase the guest count to 400") are understood against everything already established.
- 🖥️ **Streamlit UI** — chat, an overview dashboard, per-topic result panels, and an expandable technical-details tab (RAG sources, tools executed, agent decisions, graph execution path, budget-optimization iterations) built specifically for demonstrating the system's internals.
- ✅ **Built-in evaluation suite** — 40 test cases across RAG, tool calling, the agent, LangGraph, and calculations, with a pass/fail/weakness report.
- 🔒 **Security-reviewed** — see [SECURITY.md](SECURITY.md) for the full review, fixes made, and honestly-documented limitations.

## Architecture

```mermaid
flowchart TB
    User(["User"]) -->|chat message| UI["Streamlit UI<br/>main.py"]
    UI <--> Memory[("Session Memory<br/>WeddingRequirementsMemory<br/>in-process, not persisted")]
    UI --> Graph["LangGraph Workflow<br/>WedoraPlanningGraph"]

    Graph --> LLM["Gemini LLM<br/>gemini-3.1-flash-lite by default"]
    Graph --> Retriever["RAG Retriever"]
    Graph --> Tools["8 Wedding-Planning Tools<br/>budget, catering, capacity,<br/>schedule, shopping list,<br/>venues, travel, weather"]

    Retriever --> Embeddings["Gemini Embeddings<br/>models/gemini-embedding-001"]
    Retriever --> VectorDB[("ChromaDB<br/>Vector Store")]
    KB[("Knowledge Base<br/>data/knowledge/*.md")] -.->|chunk + embed, offline| VectorDB

    Graph -->|final answer, sources, tool trace| UI
    UI -->|response| User
```

Everything downstream of the Streamlit UI is also independently reachable:
`cli.py` and `scripts/*_cli.py` exercise the LLM layer, RAG pipeline, tool
calling, the LangChain agent, and the LangGraph workflow individually from
the command line — useful for debugging a specific layer without the UI.

## Technology stack

| Technology | Role | Why this one |
|---|---|---|
| **Python 3.11+** | Implementation language | Modern typing (`X \| None`, generics), the ecosystem every other tool here targets. |
| **Google Gemini API** (chat + embeddings) | LLM reasoning, structured extraction, and text embeddings | Reliable structured-output/function-calling support, which the whole tool-calling and typed-requirement-extraction design depends on; broadly supported by LangChain. |
| **LangChain** (`langchain-core`, `langchain-google-genai`) | Chat-model abstraction, message/tool types, structured output | A stable interface over the LLM so tool schemas, message history, and structured extraction aren't hand-rolled against a single provider's raw API. |
| **LangGraph** | Explicit workflow orchestration | Typed state, native support for conditional branches and cycles (needed for the budget-optimization loop) — more inspectable and testable than an implicit while-loop agent. |
| **ChromaDB** | Vector database for RAG | Embeddable, local, persistent-on-disk, zero external server to run — appropriate for a demo/capstone deployment, with a simple Python API. |
| **Streamlit** | Web UI | Fast to build a real, interactive multi-tab app in pure Python — no separate frontend stack needed for a capstone demo. |
| **Pydantic** (via LangChain) | Structured tool argument schemas | Type-checked, self-describing tool inputs the LLM can reliably target, and that reject bad arguments before any calculation runs. |
| **pytest** | Testing | The de facto Python testing standard; used throughout with mocked LLM/HTTP calls so the suite is fast, free, and deterministic. |
| **python-dotenv** | Environment configuration | Keeps secrets in `.env` (gitignored) instead of source code. |

## LLM architecture

The LLM (Google Gemini, `gemini-3.1-flash-lite` by default, configurable) is used
at four distinct points, each with a narrow, specific job rather than one
giant freeform prompt:

1. **Requirement extraction** (`analyze_requirements`) — structured output
   (`ChatGoogleGenerativeAI.with_structured_output`) turns a natural-language
   message into a typed `RequirementAnalysis` (guest count, budget, location,
   style, dates, and two routing flags: `needs_rag`, `needs_tools`).
2. **Tool selection** — given the current requirements, the LLM decides
   which of the 8 calculation tools (if any) to call and with what
   arguments, via Gemini's native function-calling.
3. **Response generation** — given retrieved knowledge and/or tool results,
   the LLM writes the final answer, following a structured prompt that
   enforces section structure (for full plans) and provenance labeling
   (see [LangGraph workflow](#langgraph-workflow)).
4. **Evaluation judging** (optional, live-API only) — a separate LLM call
   grades whether a generated response stays grounded in its retrieved
   context, for the one evaluation criterion that has no exact-match proxy.

**Why an LLM at all, rather than rules/templates?** Wedding requests arrive
in arbitrary phrasing ("we're thinking maybe 300-ish people, budget's
flexible but around 10 lakh") — an LLM's job here is exclusively
*interpretation and routing*; every number that ends up in the final answer
either came from a cited knowledge-base document or a deterministic tool
calculation, never from the LLM doing arithmetic itself.

## RAG architecture

```mermaid
flowchart LR
    subgraph Offline["Offline: build_knowledge_base.py"]
        KB["data/knowledge/*.md<br/>10 categories"] --> Loader["Loader"]
        Loader --> Chunker["Chunker<br/>paragraph-aligned, overlapping"]
        Chunker --> Embed["EmbeddingService<br/>Gemini"]
        Embed --> Store[("ChromaDB<br/>collection")]
    end

    subgraph Online["Online: every request"]
        Query(["User question"]) --> QEmbed["Embed the question"]
        QEmbed --> Store
        Store -->|top-k chunks + source paths| Context["Retrieved context<br/>+ citations"]
        Context --> Gen["LLM generates an answer<br/>grounded in this context"]
    end
```

**Why RAG?** Wedding traditions and ceremony details are exactly the kind of
specific, checkable facts an LLM can confidently hallucinate. RAG grounds
the answer in a fixed, inspectable set of documents and lets Wedora **cite
its source** — every knowledge-base document opens with a "sample/demo
content" disclaimer, and the final answer must cite the specific document
title it drew from, so a reviewer (or user) can verify or dismiss any claim.
It also means the knowledge base can be edited or expanded without
retraining anything — just re-run the ingestion script.

## Vector database

**ChromaDB**, run as an embedded, on-disk `PersistentClient` — no separate
database server. Chosen for a capstone/demo context specifically because:

- **Zero infrastructure** — no server to provision, configure, or secure;
  the whole vector store is a folder on disk (`data/chroma_db/`, gitignored
  as regenerable derived data).
- **Simple, direct API** — `add`/`query` on a collection, with pre-computed
  embeddings always supplied explicitly (the store never generates its own
  embeddings), keeping the embedding step swappable and easy to test without
  any network calls.
- **Good enough at this scale** — the knowledge base is ~14 short documents
  chunked into a few dozen vectors; nothing here needs a distributed or
  managed vector database.

## Tool calling

Wedora exposes exactly **8 calculation tools** to the LLM as structured
schemas (OpenAI-style tool-calling format at the Stage 7 layer, reshaped into
Gemini `FunctionDeclaration`s; Pydantic
`args_schema` via LangChain `StructuredTool` at the agent/graph layer):

| Tool | Computes |
|---|---|
| `calculate_wedding_budget` | Splits a total budget across categories (caller-configurable percentages, not one hard-coded split) |
| `calculate_catering_cost` | guest count × cost-per-guest × number of meal events |
| `calculate_guest_capacity` | Whether a guest count fits a venue in one sitting, and how many sittings if not |
| `create_wedding_schedule` | A day-by-day schedule from events, durations, and preferred start times |
| `create_shopping_list` | (event, item, quantity) entries, grouped and totalled |
| `compare_venue_options` | Ranks structured venue data by cost/capacity |
| `calculate_travel_cost` | distance × cost-per-km × traveler count (demo distance data, clearly labeled) |
| `check_weather` | A forecast lookup (demo weather data, clearly labeled) |

**Why tools instead of LLM arithmetic?** LLMs are unreliable calculators —
a wrong budget number is a real-world costly mistake. Delegating every
calculation to plain, tested Python functions makes the numbers exactly
correct, every time, independent of the model's mood that day.

**Why this is safe:** tool dispatch is a fixed dictionary lookup by name
(`app/tools/registry.py`) — never `eval`, `exec`, or dynamic attribute
resolution on an LLM-provided string. An unrecognized tool name fails
cleanly rather than executing anything. Every argument is validated twice
(schema-level type/shape checks, then business-rule checks like "budget
percentages must sum to 100") before any calculation runs. Full detail in
[SECURITY.md](SECURITY.md).

## Agent architecture

`WedoraPlanningAgent` (LangChain, `app/agents/planning_agent.py`) is a
tool-calling loop built directly on `ChatGoogleGenerativeAI.bind_tools()` rather than
LangChain's higher-level agent executor (which, in the LangChain version
this project uses, is itself implemented on top of LangGraph — see the
[LangGraph workflow](#langgraph-workflow) section for where that's used
instead, deliberately, as a separate stage of the build).

Per request, the agent decides — with **no hardcoded decision tree** — which
of its 9 tools (the 8 calculation tools plus a knowledge-base search tool)
to call, in what order, and how many times, before producing a final answer:

- A pure knowledge question calls only `search_wedding_knowledge_base`.
- A pure calculation question calls only the relevant calculation tool(s).
- A full-plan question chains both — e.g., ceremony knowledge *and* a
  budget calculation — combined into one coherent answer.

**Why an agent pattern instead of a fixed pipeline?** A fixed "always RAG,
then always tools" pipeline wastes a call when the user asked something
narrow, and can't handle a request needing three tools in sequence. Letting
the model decide, bounded by a hard round limit (default 5, never infinite;
see [SECURITY.md](SECURITY.md)), adapts to the actual request instead of the
shape the developer guessed it would have.

## LangGraph workflow

`WedoraPlanningGraph` (`app/graph/`) is the workflow the Streamlit app
actually runs — the same capabilities as the agent above, rebuilt as an
explicit **LangGraph** `StateGraph` with typed state and visible routing,
because a capstone reviewer (and a developer debugging a bad answer) can
inspect exactly which nodes ran and why, rather than reading a nested loop.

```mermaid
flowchart TD
    Start(["User request"]) --> Analyze["analyze_requirements<br/>structured LLM extraction"]
    Analyze -->|needs_rag| RAG["rag_research"]
    Analyze -->|needs_tools only| ToolExec["tool_execution"]
    Analyze -->|neither| Plan["generate_wedding_plan"]
    RAG -->|needs_tools| ToolExec
    RAG -->|no tools needed| Plan
    ToolExec --> Plan
    Plan --> Validate["validate_budget"]
    Validate -->|over budget, under cap| Optimize["optimize_plan"]
    Validate -->|within budget, or cap reached| Final["final_response"]
    Optimize -->|recalculate| ToolExec
    Final --> End(["Response + sources<br/>+ tool trace + node path"])
```

**Why LangGraph specifically:**
- **Typed state** (`WedoraGraphState`, a `TypedDict`) makes every field a
  node can read/write explicit and reviewable, instead of implicit
  variables threaded through a loop.
- **Real conditional routing** — `rag_research`/`tool_execution` are
  structurally skipped (not just no-op'd) when not needed; the graph takes
  a genuinely different path per request type.
- **Native cycle support** for the budget-optimization loop: if the
  catering cost exceeds its budget allocation, `optimize_plan` reduces the
  assumed cost-per-guest and loops back into `tool_execution` to
  recalculate — bounded by `max_optimization_iterations` (default 3). At
  the cap, the graph **terminates gracefully** with a note that the budget
  couldn't be fully resolved, rather than looping forever or crashing.
- **Concrete budget validation** — over/under budget is decided by comparing
  two already-computed tool results (actual catering cost vs. its budget
  allocation), not a fuzzy LLM judgment call.
- Every node logs its own execution, and the full node path
  (`node_log`) is exposed to the UI's "Technical details" tab for exactly
  this kind of inspection.

The final answer follows a structured prompt (`PLAN_GENERATION_PROMPT`) that,
for a full plan, uses **11 fixed sections** (Wedding Overview, Planning
Strategy, Budget Breakdown, Venue Requirements, Catering Plan, Ceremony/Event
Schedule, Photography & Decoration, Guest Management, Shopping List, Risks
and Considerations, Next Steps) and enforces three provenance rules on every
claim: knowledge-base facts are **cited by title**, tool-calculated values
are labeled **`(calculated)`**, and the LLM's own suggestions are labeled
**`(Wedora recommendation)`** — with demo/estimated figures explicitly
flagged as such, and no fabricated vendor names ever. Narrow, single-topic
questions get a direct, concise answer instead of the full structure.

## Conversation memory

`WeddingRequirementsMemory` (`app/memory/requirements.py`) remembers, for the
current session only: total budget, guest count, location, wedding date,
style, food preference, duration, and previously selected options (e.g. a
confirmed venue). Example:

```
You: My wedding budget is ₹10 lakh.
  ... later in the same conversation ...
You: Increase the guest count to 400.
```

Wedora still knows the budget is ₹10 lakh and recalculates against it — you
never have to repeat what you've already said.

**Why this design:**
- **Merge, don't overwrite** — a message that doesn't mention the budget
  never erases a remembered one; only an explicit new value overrides.
- **Session-scoped, not persistent** — it's a plain Python object living in
  the Streamlit session (or the CLI process); nothing is written to disk or
  a database. Closing the app discards it, by design — see
  [Limitations](#limitations).
- **Separate from per-turn signals** — whether *this* message needs RAG or a
  tool is decided fresh every time; only durable facts are remembered.

## Evaluation

A 40-case evaluation suite (`data/evaluation/wedora_evaluation_cases.json`,
`app/evaluation/`, `scripts/run_evaluation.py`) covers every required area:

| Area | Subcategories | Cases |
|---|---|---|
| RAG | retrieval relevance, source correctness, grounded responses | 9 |
| Tool calling | correct tool selection, correct arguments, correct execution | 9 |
| Agent | appropriate reasoning path, correct RAG usage, correct tool usage | 6 |
| LangGraph | routing, optimization loop, termination | 7 |
| Calculations | budget, catering, guest capacity, travel cost | 9 |

**Deterministic first, LLM-judged only where necessary:** most cases —
calculations, tool execution, and all LangGraph/agent control-flow — run
with the LLM's decision **scripted** (mocked), so the check is 100%
reproducible and needs no API key. A live call is used only where the
LLM's *own* judgment is what's being tested (tool selection from natural
language, live reasoning, RAG retrieval quality), and a genuine
LLM-as-judge is used for exactly one criterion — response groundedness —
because "does this text stay faithful to its retrieved context" has no
exact-match proxy.

```bash
python scripts/run_evaluation.py                # print the report
python scripts/run_evaluation.py --save-json data/evaluation/latest_report.json
```

The report gives **total tests, passed, failed, skipped, failure reasons per
case, and major weaknesses** ranked by failure count. Without a real API key,
the 23 fully-offline cases still run (and currently all pass); the remaining
17 live-API cases are **skipped, not failed**, so the report stays honest
about what it could actually check.

## Project structure

```
wedora-ai/
├── app/
│   ├── config/        # environment variable loading & typed Settings
│   ├── llm/            # LLMService + ToolCallingLLMService
│   ├── rag/             # loading, chunking, embeddings, vector store, retrieval
│   ├── tools/            # 8 typed wedding-planning tools + schemas/registry
│   ├── agents/            # LangChain planning agent + its tool adapters
│   ├── graph/              # LangGraph workflow: typed state, nodes, routing
│   ├── memory/              # chat history + structured requirements memory
│   ├── evaluation/           # retrieval test dataset + full evaluation suite
│   └── ui/                    # Streamlit-supporting display helpers
├── data/
│   ├── knowledge/      # sample/demo wedding-planning knowledge base (10 categories)
│   ├── chroma_db/       # persisted vector store (generated, gitignored)
│   └── evaluation/       # RAG test questions + the 40-case evaluation dataset
├── docs/
│   └── BUILD_NOTES.md   # detailed stage-by-stage technical build log
├── tests/                # pytest suite — 225 tests, no real network calls
├── scripts/
│   ├── build_knowledge_base.py   # ingestion: load → chunk → embed → store
│   ├── rag_cli.py                 # command-line RAG test harness
│   ├── run_retrieval_tests.py     # runs the retrieval test dataset
│   ├── tool_calling_cli.py        # command-line tool-calling demo
│   ├── planning_agent_cli.py      # command-line LangChain agent demo
│   ├── planning_graph_cli.py      # command-line LangGraph workflow demo
│   └── run_evaluation.py          # runs the evaluation suite, prints/saves a report
├── .streamlit/config.toml   # hardened error-detail visibility (see SECURITY.md)
├── .env.example
├── .gitignore
├── requirements.txt
├── main.py            # Streamlit application entry point
├── cli.py             # command-line chat interface (direct LLM only, no RAG/tools)
├── SECURITY.md        # full security & quality review
└── README.md
```

## Installation

```bash
git clone <this-repository-url>
cd wedora-ai

python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Requires **Python 3.11+** and a **Google Gemini API key** (free to generate at
[aistudio.google.com/apikey](https://aistudio.google.com/apikey)).

## Environment variables

Copy the template and fill in your key:

```bash
cp .env.example .env
```

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GOOGLE_API_KEY` | **Yes** | — | Your Gemini API key. Never commit this file — `.env` is gitignored. |
| `GOOGLE_MODEL` | No | `gemini-3.1-flash-lite` | Chat model used for reasoning, tool calling, and response generation. |
| `GOOGLE_EMBEDDING_MODEL` | No | `models/gemini-embedding-001` | Embedding model used for the RAG vector store. |
| `CHROMA_PERSIST_DIR` | No | `data/chroma_db` | Where the vector store is persisted on disk. |
| `CHROMA_COLLECTION_NAME` | No | `wedora_knowledge` | ChromaDB collection name. |
| `KNOWLEDGE_BASE_DIR` | No | `data/knowledge` | Where the source knowledge-base Markdown files live. |

No API key is ever displayed in the UI or logged — see [SECURITY.md](SECURITY.md).

## How to run

**1. Build the RAG index** (once, and again whenever `data/knowledge/` changes):
```bash
python scripts/build_knowledge_base.py
```

**2. Run the full app (recommended for a demo):**
```bash
streamlit run main.py
```
Opens at `http://localhost:8501` — chat, an overview dashboard, per-topic
result panels, and the technical-details tab.

**3. Or run the FastAPI backend + Next.js frontend (ChatGPT-style UI):**
```bash
# Terminal 1 — backend (same graph/RAG stack as the Streamlit app, over HTTP)
uvicorn app.api.server:app --reload --port 8000

# Terminal 2 — frontend
cd frontend
cp .env.local.example .env.local   # NEXT_PUBLIC_API_URL, defaults to localhost:8000
npm install
npm run dev
```
Opens at `http://localhost:3000` — chat with conversation history, streaming
responses, and budget/schedule/recommendation cards alongside the
conversation. See [frontend/README.md](frontend/README.md) for details.
Conversation history is in-memory on the backend (resets on restart), the
same "nothing persisted to disk" design as the Streamlit app's session memory.

**4. Or exercise a single layer from the command line:**
```bash
python cli.py                          # plain LLM chat, no RAG/tools
python scripts/rag_cli.py "<question>"           # RAG only
python scripts/tool_calling_cli.py "<question>"  # raw tool calling
python scripts/planning_agent_cli.py "<question>" # LangChain agent
python scripts/planning_graph_cli.py "<question>" # LangGraph workflow (same as the UI)
```

**5. Run the tests:**
```bash
pytest
```

**6. Run the evaluation suite:**
```bash
python scripts/run_evaluation.py
```

## Example prompts

Try these in the Streamlit chat (or any of the CLI scripts above):

```
Plan a traditional South Indian wedding in Bangalore for 300 guests with a ₹10 lakh budget.

What ceremonies are normally included in a traditional Tamil wedding?

How much will catering cost for 400 guests at ₹500 per guest?

Create a two-day wedding schedule.

Compare a Grand Hall (capacity 400, cost ₹200,000) against a Community Hall
(capacity 200, cost ₹80,000) for 300 guests.

My wedding budget is ₹10 lakh.
  … then, later in the same conversation …
Increase the guest count to 400.
```

The last pair demonstrates session memory: the budget is remembered without
being restated.

## Screenshots

*Screenshots aren't checked into this repository — this section is a guide
for capturing your own after running the app locally (`streamlit run main.py`).*
Suggested captures for a demo write-up or slide deck:

| Screenshot | What to capture |
|---|---|
| Chat tab | A full conversation, including at least one multi-turn exchange showing memory recall |
| Overview tab | Session memory populated (budget, guest count, location, etc.) |
| Budget tab | A `calculate_wedding_budget` result rendered as per-category progress bars |
| Technical details tab | All 5 expandable panels open — RAG sources, tools executed, agent decisions, LangGraph execution path, budget-optimization iterations |
| Terminal | `scripts/run_evaluation.py` output showing the pass/fail/skip report |

Save images under `docs/screenshots/` and reference them here, e.g.:
`![Chat tab](docs/screenshots/chat.png)`.

## Demo instructions

For a precise, minute-by-minute 7-minute script — exact prompts, what to
show on screen, what's happening internally, and a backup plan if the
Gemini API is unavailable during the demo — see
[docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md). Short version:

1. **Start the app** — `streamlit run main.py`. Point out the sidebar
   (structured inputs) and the 9 tabs.
2. **Ask a full-plan question** (see [Example prompts](#example-prompts)) —
   show the structured, section-based answer, then open the **Technical
   details** tab and walk through all 5 panels: what was retrieved, which
   tools ran with what arguments, the agent's requirement analysis, the
   exact LangGraph node path, and the budget-optimization outcome.
3. **Show session memory** — state a budget, then in a later message change
   only the guest count; show that the budget carried forward (Overview tab
   or the recalculated answer).
4. **Trigger the optimization loop** — ask for a plan with a low budget and
   a high guest count so catering exceeds its allocation; show the
   `optimize_plan` iterations in the Technical details tab and the
   "optimized N time(s)" note in the final answer.
5. **Ask a narrow question** — e.g. just a catering cost — to show Wedora
   doesn't force the full 11-section structure when it isn't warranted.
6. **Run the evaluation suite** in a terminal (`python scripts/run_evaluation.py`)
   to show the pass/fail/skip report and explain the deterministic-vs-live
   split.
7. **Mention `SECURITY.md`** — what was checked, what was fixed, and the
   explicit "not production-ready" limitations.

## Limitations

Wedora is a capstone/demo project. Documented explicitly (not buried):

- **Not production-ready** — no authentication, no authorization, no rate
  limiting. Anyone with access to a running instance can use it and see that
  session's data. See [SECURITY.md](SECURITY.md) for the full review.
- **No persistent storage, by design** — session memory and chat history
  live only in-process; restarting the app loses them. There is no audit
  trail.
- **The knowledge base is sample/demo content**, explicitly marked as such
  in every document — not vetted, comprehensive, real-world wedding-planning
  guidance. Every document says so in its own header.
- **Prices and estimates from the calculation tools are illustrative**, not
  real market rates — `calculate_travel_cost` and `check_weather` use
  clearly-labeled mock/demo data since no real routing or weather API is
  configured; the LLM is instructed to label these and any of its own
  cost assumptions as estimates, not facts.
- **Prompt injection is not eliminated**, only limited in impact — no tool
  has a side effect beyond a calculation or a read-only search, so the
  practical blast radius of a successful injection is small, but this is an
  open problem for any LLM-based system, not something fully solved here.
- **No upper-bound validation on tool inputs** (e.g. an absurd guest count
  won't be rejected) — bounded in practice by the LLM's own output size, not
  by an explicit check.
- **Single LLM provider (Google Gemini)** — no fallback if the API is
  unavailable; failures are caught and surfaced gracefully but the app
  cannot route around an outage.
- **The automated test suite validates logic, not live output quality** —
  all 225 tests use mocked LLM/embedding responses for reproducibility;
  actual answer quality can only be judged by running the evaluation
  suite's live-API cases or by manual review, with a real `GOOGLE_API_KEY`.
- **17 of the 40 evaluation cases need a real API key** to run at all
  (they're skipped, not failed, without one).

## Future improvements

- **Real vendor/venue integrations** behind the existing `DistanceProvider`/
  `WeatherProvider`-style swappable interfaces, replacing demo data with
  real routing and weather APIs (and, longer-term, real venue/catering
  marketplaces) without changing the tools' public signatures.
- **Optional persistent accounts** with explicit user consent and a clear
  data-retention policy, for users who want their wedding plan to survive
  across sessions — a deliberate privacy trade-off Stage 10 chose not to make.
- **Deployment hardening** — authentication, per-user rate limiting, TLS,
  and dependency-vulnerability scanning before any real, network-reachable
  deployment (see [SECURITY.md](SECURITY.md)'s limitations for the full list).
- **Deeper LLM-graded evaluation** — expand beyond the single groundedness
  judge to cover answer helpfulness, tone, and completeness for full-plan
  responses.
- **Multi-language support** for non-English wedding planning conversations.
- **Human-in-the-loop confirmation** before finalizing a plan or recording a
  "selected option," rather than the assistant inferring a confirmed choice
  from conversational phrasing alone.
- **Cost/usage tracking** — a running tally of Gemini API calls and
  estimated cost per session, surfaced in the Technical details tab.
- **Multi-agent specialization** (e.g. a dedicated budget-optimization agent,
  a dedicated ceremony-planning agent) coordinated by the existing LangGraph
  workflow, if the single-agent design starts to strain under more complex
  requests.

---

For the detailed, stage-by-stage technical build log (exact module
responsibilities, design rationale, and per-stage test inventories), see
[docs/BUILD_NOTES.md](docs/BUILD_NOTES.md). For the full security and
quality review, see [SECURITY.md](SECURITY.md).
