# Wedora — build notes (stage-by-stage technical log)

This document is the detailed, stage-by-stage implementation record built up
while developing Wedora. It's the right place to look for exact module
responsibilities, design rationale for specific decisions, and per-stage test
inventories. For a reviewer-facing overview, architecture diagrams, and "how
do I run this," see the top-level [README.md](../README.md) instead.

**Provider note:** Stages 1–13 below were originally built and evaluated
against the OpenAI API (`gpt-4o-mini` chat, `text-embedding-3-small`
embeddings). The project has since fully migrated to the Google Gemini API
(`gemini-3.1-flash-lite` chat, `models/gemini-embedding-001` embeddings) — same
architecture, same stage boundaries, only the LLM/embedding provider
changed. References below to `ChatOpenAI`, `openai.OpenAI`, and
`OPENAI_API_KEY` describe the equivalent `ChatGoogleGenerativeAI`,
`google.genai.Client`, and `GOOGLE_API_KEY` in the current codebase.

The project was built incrementally, stage by stage:
- **Stage 1: Foundation** — project structure, configuration, a minimal Streamlit
  chat UI, and basic in-memory session history.
- **Stage 2: LLM layer** — a reusable `LLMService` (config separated from business
  logic), a command-line chat interface, logging, error handling, and unit tests
  using mocks.
- **Stage 3: Knowledge base** — sample domain documents under `data/knowledge/`.
- **Stage 4: RAG pipeline** — loads, chunks, and embeds the knowledge base into
  ChromaDB, retrieves relevant chunks for a question, and generates answers
  grounded in that context, with source attribution. See "RAG pipeline" below.
- **Stage 5: Retrieval test dataset** — 15 hand-written test questions covering
  every knowledge-base category, plus a script that runs them through the
  retriever and reports hit/miss per question. See "Retrieval test dataset" below.
- **Stage 6: Wedding-planning tools** — 8 typed, independently callable
  functions (budget, catering, capacity, schedule, shopping list, venue
  comparison, travel cost, weather) with input validation and structured
  output. See "Wedding-planning tools" below.
- **Stage 7: LLM tool calling** — the LLM itself decides when a tool is
  needed, requests it via structured OpenAI tool-calling schemas, gets the
  (validated, safely executed) result back, and can call more tools before
  giving a final answer. See "LLM tool calling" below.
- **Stage 8: Wedora Planning Agent (LangChain)** — a LangChain-based agent
  that decides whether the knowledge base (RAG), the wedding-planning tools,
  both, or neither are needed for a question, and combines what it retrieves
  and computes into one final wedding plan. See "Wedora Planning Agent" below.
- **Stage 9: Wedora Planning Graph (LangGraph)** — the same planning workflow
  rebuilt as an explicit LangGraph state graph with typed state, dedicated
  nodes per step, conditional routing, and a bounded budget-optimization loop
  with a hard iteration cap. See "Wedora Planning Graph" below.
- **Stage 10: Session memory** — a session-scoped `WeddingRequirementsMemory`
  remembers budget, guest count, location, date, style, food preference,
  duration, and previously selected options across turns, integrated into the
  Stage 9 graph's state so later messages ("increase the guest count to 400")
  are understood against what's already known. See "Session memory" below.
- **Stage 11: Streamlit UI** — a polished multi-tab interface wiring every
  prior stage together: a sidebar for structured wedding details, a chat tab
  backed by the Stage 9/10 graph+memory, result panels (overview, budget,
  venues, catering, schedule, shopping list, recommendations), and an
  expandable technical-details tab for the capstone demonstration. See
  "Streamlit UI" below.
- **Stage 13: Evaluation** — a 40-case evaluation suite covering RAG, tool
  calling, the agent, LangGraph, and the calculation tools, with a report of
  totals/failures/weaknesses. Deterministic wherever possible (calculations,
  tool execution, and LangGraph/agent control-flow tested with a scripted
  LLM); a live LLM judge only for response groundedness, where no
  deterministic proxy applies. See "Evaluation" below.

## Knowledge base

`data/knowledge/` holds the sample content that the RAG pipeline (see below)
indexes and searches.

The documents are organised into 10 categories, each a subdirectory containing
one or more Markdown files:

| Category | Contents |
|---|---|
| `wedding_planning/` | General planning phases and an illustrative budget allocation guide |
| `south_indian_traditions/` | Overview of South Indian wedding customs and regional variations (Tamil, Telugu, Kannada, Malayali) |
| `tamil_wedding/` | Pre-wedding and wedding-day ritual sequences specific to Tamil weddings |
| `venues/` | Venue types (kalyana mandapam, banquet hall, resort, temple, community hall) and a selection checklist |
| `catering/` | Traditional banana-leaf meal structure and menu planning for large guest counts |
| `decoration/` | Traditional vs. contemporary decor themes and practical considerations |
| `photography/` | Coverage styles and a must-capture ritual shot list |
| `guest_management/` | RSVP tracking, outstation guest logistics, and seating planning at scale |
| `wedding_schedule/` | A muhurtham-anchored two-day schedule template |
| `wedding_checklist/` | A timeline-based master planning checklist |

**Important:** every document is explicitly marked as sample/demo content in
its own header. None of it describes real vendors or businesses, and any
prices or costs shown are illustrative examples only — never real, current
market data. This is intentional: the goal of this stage is to produce content
realistic and detailed enough to demonstrate semantic retrieval later, not to
be a factual reference.

## RAG pipeline

Stage 4 adds retrieval-augmented generation on top of the Stage 3 knowledge
base. It's built as six small, independently testable modules under `app/rag/`
rather than one monolithic pipeline:

| Module | Responsibility |
|---|---|
| `loader.py` | Reads every `.md` file under `data/knowledge/`, parses its frontmatter (title/category), and returns `Document` objects |
| `chunker.py` | Splits each document into overlapping, paragraph-aligned chunks sized for embedding |
| `embeddings.py` | `EmbeddingService` — wraps the OpenAI embeddings API (`text-embedding-3-small` by default) |
| `vector_store.py` | `VectorStore` — wraps a persistent ChromaDB collection; always takes pre-computed embeddings, never generates its own |
| `retriever.py` | `Retriever` — embeds a question and queries the vector store for the top-k most relevant chunks |
| `rag_service.py` | `RAGService` — formats retrieved chunks as context, asks the LLM to answer grounded only in that context, and returns the answer plus de-duplicated source metadata |

**Two scripts drive it:**

1. **Build the index** (run once, and again whenever `data/knowledge/` changes):
   ```bash
   python scripts/build_knowledge_base.py
   ```
   This loads all knowledge documents, chunks them, embeds the chunks, and
   stores them in `data/chroma_db/` (gitignored — it's regenerable derived data).

2. **Query it:**
   ```bash
   python scripts/rag_cli.py "What ceremonies are normally included in a traditional Tamil wedding?"
   # or, interactively:
   python scripts/rag_cli.py
   ```
   This retrieves the most relevant chunks, generates an answer grounded in
   them, and prints the source documents used.

Note: RAG is **not** wired into `cli.py` — that remains direct-LLM-only from
Stage 2. `scripts/rag_cli.py` is the dedicated way to exercise the RAG
pipeline in isolation; `main.py` (the Streamlit app) exercises it through the
full LangGraph workflow instead (see "Wedora Planning Graph" below).

## Retrieval test dataset

`data/evaluation/rag_test_questions.json` holds 15 hand-written test questions
covering all 10 knowledge-base categories (Tamil wedding ceremonies, South
Indian traditions, wedding planning, catering, decoration, photography, guest
management, wedding schedules, wedding checklist, and venue requirements).
Each entry defines:

- `question` — the test question
- `expected_category` — which knowledge-base category should answer it
- `expected_information` — a short description of what a good answer should cover
- `relevant_source_documents` — the specific file(s) under `data/knowledge/` the answer should be grounded in

This dataset is loaded via `app/evaluation/dataset.py`, and run against the
retriever via `app/evaluation/retrieval_test.py`, which checks only whether
the expected source document(s) show up among the retrieved chunks — a
retrieval sanity check, not an LLM-graded evaluation (see Stage 13 for that).

**Run it:**
```bash
python scripts/run_retrieval_tests.py
```
For each question this prints the top retrieved chunks (ranked, with source,
category, and a content preview, marked `✓` when they match an expected
source), followed by a HIT/MISS verdict per question and a final summary line
(e.g. `Summary: 13/15 questions retrieved at least one expected source`).

## Wedding-planning tools

`app/tools/` holds 8 independently callable, typed Python functions — plain
functions with dataclass inputs/outputs. Each validates its inputs and raises
a typed error on bad input, so failures are explicit rather than silent:

| Tool | Module | Purpose |
|---|---|---|
| `calculate_wedding_budget` | `budget.py` | Splits a total budget across **caller-supplied** categories/percentages (a default split is provided for convenience, but nothing is hard-coded as the only option) |
| `calculate_catering_cost` | `catering.py` | Cost from guest count × cost-per-guest × number of meal events |
| `calculate_guest_capacity` | `guest_capacity.py` | Whether a guest count fits a venue in one sitting, and sittings needed if not |
| `create_wedding_schedule` | `schedule.py` | Builds a day-by-day schedule from events with durations and optional preferred start times, detecting time conflicts |
| `create_shopping_list` | `shopping_list.py` | Structures (event, item, quantity) entries, grouped by event and totalled by item |
| `compare_venue_options` | `venue_comparison.py` | Ranks structured venue data by cost/capacity and flags which meet a required capacity |
| `calculate_travel_cost` | `travel.py` | Distance × cost-per-km × traveler count, via a swappable `DistanceProvider` |
| `check_weather` | `weather.py` | Forecast lookup via a swappable `WeatherProvider` |

**Two tools use a provider interface** (`calculate_travel_cost`, `check_weather`):
since no real maps/weather API is configured, each defaults to a `Mock*Provider`
that returns deterministic, clearly-labeled demo data (`source`/`data_source`
fields say `mock_demo_lookup`/`mock_demo_estimate`/`mock_demo_data`). A real
provider can be substituted later by passing `provider=...` — the tool
function's signature doesn't change.

Errors are typed via `app/tools/errors.py`: `ToolInputError` for invalid
input, `ToolExecutionError` for a failure during execution (e.g. a provider
failure). Every tool has a dedicated `tests/test_tool_*.py` file covering
both correct output and validation errors.

## LLM tool calling

Stage 7 lets the LLM itself decide when one of the 8 tools above is needed,
using OpenAI's structured tool-calling API — no LangChain/LangGraph agent
framework yet, just a plain request/response loop.

**How it works** (`app/llm/tool_calling.py`, `ToolCallingLLMService`):

1. The user's message is sent to the LLM along with `TOOL_SCHEMAS` (from
   `app/tools/schemas.py`) — one structured JSON-schema definition per tool,
   each with a clear name, description, and typed parameters.
2. If the LLM's response includes one or more tool calls (it can request
   several in one turn, or the same tool more than once), each is:
   - **Validated** — arguments are type-checked and shape-checked against
     the tool's expected inputs in `app/tools/registry.py` before anything
     runs; bad input raises `ToolInputError` rather than crashing.
   - **Executed safely** — dispatch is a fixed-dictionary lookup by tool
     name (`TOOL_HANDLERS`), never `eval`/`exec`/dynamic attribute lookup on
     an LLM-provided string, so an unrecognized or unexpected tool name just
     fails cleanly with `ToolInputError` instead of running anything.
   - **Logged** — every tool selected and every execution outcome
     (succeeded/failed, with arguments) is logged via the standard `logging`
     module.
3. The tool's result (or error message, if it failed) is fed back to the LLM
   as a `tool` role message, and the loop repeats — so the LLM can chain
   multiple tool calls (e.g. compute a budget, then a shopping list) before
   answering.
4. Once the LLM responds without requesting further tools, that's the final
   answer. A `max_tool_call_rounds` safety limit (default 5) prevents runaway
   loops if the LLM keeps requesting tools indefinitely.

The result (`ToolCallingResult`) includes both the final `answer` text and a
full `tool_calls` trace (`ToolExecutionLogEntry` per call: tool name,
arguments, result or error) — useful for showing users or graders exactly
which tools ran.

**Try it:**
```bash
python scripts/tool_calling_cli.py "I have 300 guests and ₹10 lakh. Create a wedding budget."
# or, interactively:
python scripts/tool_calling_cli.py
```
This prints which tool(s) were selected and their results, then the LLM's
final answer.

**Tests:** `tests/test_tool_registry.py` covers argument validation and safe
dispatch for every tool through the registry. `tests/test_tool_calling.py`
covers the orchestration loop end-to-end using **mocked LLM responses** (no
real API calls) — single and multiple tool calls per round, invalid
arguments, an unknown tool name, malformed JSON, the max-rounds safety limit,
and OpenAI API failures.

Note: this is request/response tool calling, not an autonomous agent — there's
no planning loop or LangGraph state machine yet, per the current stage's scope.

## Wedora Planning Agent

Stage 8 introduces LangChain and builds a genuine agent on top of Stages 4–7:
it decides for itself whether the knowledge base (RAG), the wedding-planning
tools, both, or neither are needed, then combines whatever it retrieves and
computes into one coherent final plan — rather than a fixed pipeline that
always does RAG-then-tools or always answers directly.

**Design note — why not `langchain.agents`/LangGraph:** the LangChain version
this project uses (`langchain-core`/`langchain-openai` 1.x) ships its
higher-level agent executor (`create_agent`) implemented on top of LangGraph.
Since this stage explicitly does not implement LangGraph yet (that's a
separate later stage), `app/agents/` instead uses LangChain's chat-model
tool-calling directly — `ChatOpenAI.bind_tools()` plus `langchain_core`
message/tool types — with a small hand-written loop (`WedoraPlanningAgent.plan()`
in `app/agents/planning_agent.py`), structurally similar to Stage 7's loop but
expressed in LangChain's abstractions instead of raw OpenAI calls.

**Modularity — nothing was rewritten to build this:**
- `app/agents/tools.py` wraps the *existing* pieces as LangChain tools:
  - `search_wedding_knowledge_base` wraps `app/rag/retriever.py`'s
    `Retriever.retrieve()` directly — it returns the raw retrieved chunks
    (with sources) as text for the agent to read and reason over itself,
    rather than calling `RAGService` (which would trigger a second, redundant
    LLM call — the agent's own LLM is what should do the synthesizing).
  - The 8 wedding-planning tools are wrapped as `StructuredTool`s with
    Pydantic `args_schema` models, but each wrapper's body just builds a
    plain dict and calls `app/tools/registry.py`'s `execute_tool()` — the
    exact same validated, safely-dispatched execution path Stage 7 uses. Two
    validation layers now sit in front of the tool logic (Pydantic for
    LangChain's structured schema, then the registry's business-rule
    validation), but the tool logic itself is untouched.
- `app/agents/planning_agent.py` is the only new orchestration code; RAG and
  tools remain fully independent, framework-agnostic modules.

**How the loop works** (`WedoraPlanningAgent.plan()`):
1. The user's message goes to `ChatOpenAI` with all 9 tools bound
   (`search_wedding_knowledge_base` + the 8 wedding-planning tools).
2. If the model requests tool calls (one or several, and it can request the
   knowledge-base search more than once for different sub-topics), each is
   executed and its result (or a graceful error string, never a crash) is fed
   back as a `ToolMessage`.
3. This repeats — so a full plan can chain, e.g., a knowledge-base lookup for
   ceremony information followed by a budget calculation — until the model
   answers without requesting further tools, or a `max_tool_call_rounds`
   safety limit (default 5) is hit.
4. `AgentResult` carries the final `answer` plus a full `tool_calls` trace
   (`AgentToolCall`: tool name, arguments, output) for transparency/logging.

**Try it:**
```bash
python scripts/planning_agent_cli.py "Plan a traditional South Indian wedding in Bangalore for 300 guests with a ₹10 lakh budget."
# or, interactively:
python scripts/planning_agent_cli.py
```

**Tests:** `tests/test_agent_tools.py` covers the tool adapters (RAG
formatting, JSON output, error passthrough) in isolation. `tests/test_planning_agent.py`
covers the full agent loop with **mocked LangChain LLM responses** (no real
API calls), organized around the three required scenarios:
- **RAG-only** — e.g. "What ceremonies should I include?" calls only
  `search_wedding_knowledge_base`.
- **Tool-only** — e.g. "How much will catering cost for 400 guests?" and
  "Create a two-day wedding schedule." call only a calculation tool.
- **Mixed RAG + tool** — e.g. the full South Indian wedding planning example,
  and a multi-round case ("Is my budget enough?") that chains a knowledge-base
  lookup into a budget calculation.

Plus safety/error-handling tests: no-tool-needed passthrough, an unknown tool
name, invalid tool arguments, the max-rounds limit, and an LLM provider
failure — none of which crash the agent.

## Wedora Planning Graph

Stage 9 rebuilds the same planning workflow as an explicit **LangGraph**
`StateGraph`, rather than the hand-written while-loop the Stage 8 agent uses.
The behavior available to the LLM is unchanged (same knowledge base, same 8
tools) — RAG, tools, and Stage 8's agent are untouched and still fully
functional; this stage is an additional way to run the same workflow with a
graph engine handling state, routing, and cycles explicitly. This is the
workflow `main.py` (the Streamlit app) actually runs.

**Required workflow, and how it's implemented:**

```
user request
  → analyze_requirements                    [structured LLM extraction]
  → rag_research           (conditional: only if needs_rag)
  → tool_execution         (conditional: only if needs_tools)
  → generate_wedding_plan
  → validate_budget
  → [over budget & under iteration cap] → optimize_plan → tool_execution ("recalculate")
                                          → generate_wedding_plan → validate_budget  (loop)
  → final_response
```

- **Typed state** (`app/graph/state.py`): `WedoraGraphState` is a `TypedDict`
  covering `user_request`, `requirements`, `retrieved_knowledge`,
  `tool_call_log`, `wedding_plan`, `budget_status`, `budget_details`,
  `optimization_count`, `final_response`, and `node_log`. `tool_call_log` and
  `node_log` use LangGraph's `Annotated[list, operator.add]` reducer so
  values accumulate across nodes (and across loop iterations) instead of
  being overwritten. `RequirementAnalysis` is a Pydantic model the LLM fills
  in via structured output (`ChatOpenAI.with_structured_output`).
- **Seven nodes** (`app/graph/nodes.py`, `WedoraGraphNodes`), one per required
  step: `analyze_requirements`, `rag_research`, `tool_execution`,
  `generate_wedding_plan`, `validate_budget`, `optimize_plan`,
  `final_response`. `rag_research` reuses `Retriever.retrieve()` directly;
  `tool_execution` reuses `build_wedding_planning_tools()` + the same
  Pydantic-validated `StructuredTool`s from Stage 8 — no RAG/tool logic is
  reimplemented.
- **Conditional routing** (`app/graph/wedora_graph.py`, via
  `add_conditional_edges`): after `analyze_requirements`, the graph actually
  skips `rag_research` and/or `tool_execution` when the extracted
  `needs_rag`/`needs_tools` flags are false — these aren't always-visited
  no-op nodes, the graph structurally takes a different path (this is what
  the RAG-only/tool-only/mixed tests below verify via `node_log`).
- **"Recalculate" = loop back into `tool_execution`**: rather than a
  duplicate node, `optimize_plan → tool_execution` re-runs the same
  tool-selection-and-execution step with adjusted requirements (currently:
  reduce the estimated cost-per-guest by 15%), then `generate_wedding_plan`
  and `validate_budget` run again — a real cycle in the graph.
- **Budget validation is concrete, not LLM-guessed**: it compares the actual
  `calculate_catering_cost` result against the `catering` category amount
  from `calculate_wedding_budget`'s allocation (both already-executed tool
  results pulled from `tool_call_log`) — over budget means catering alone
  would cost more than its allocated share, not a fuzzy LLM judgment call.
- **Infinite-loop safeguard**: `route_after_budget_validation` only routes to
  `optimize_plan` while `budget_status == "over_budget"` **and**
  `optimization_count < max_optimization_iterations` (default 3, configurable
  per `WedoraPlanningGraph(...)` instance). Once the cap is hit, the graph
  still routes to `final_response` — it terminates gracefully with a note
  that the budget couldn't be fully resolved, rather than looping forever or
  raising an error.
- **Logging**: every node logs its own name on entry; `tool_execution` logs
  each tool selected and its outcome; `optimize_plan` logs the iteration
  number and the adjustment made; `final_response` logs the final
  `budget_status` and `optimization_count`. `WedoraGraphResult.node_log` gives
  a full, inspectable record of every node visited, in order (including
  repeats from the optimization loop) — useful for both debugging and tests.

**Final response format** (`generate_wedding_plan`'s `PLAN_GENERATION_PROMPT`
in `app/graph/nodes.py`, and `_build_plan_context`): for a full/complete
wedding plan, the LLM is instructed to use 11 fixed sections — Wedding
Overview, Planning Strategy, Budget Breakdown, Venue Requirements, Catering
Plan, Ceremony/Event Schedule, Photography & Decoration, Guest Management,
Shopping List, Risks and Considerations, Next Steps — omitting any section it
has nothing grounded to put in rather than fabricating content. A narrow,
single-topic question (e.g. just a catering cost) gets a direct, concise
answer instead of the full structure. Three further rules are enforced via
the prompt (and reinforced inline, next to the actual data, in
`_build_plan_context`):
- **Provenance**: knowledge-base facts must be cited by title in brackets
  (e.g. `[Tamil Wedding Day Rituals]`); tool-calculated values are labeled
  `(calculated)`; the LLM's own suggestions are labeled `(Wedora
  recommendation)`.
- **Pricing**: any figure from demo/mock tool data (a `data_source` starting
  with `mock_demo` — see `calculate_travel_cost`/`check_weather` in Stage 6)
  or from the LLM's own assumption (e.g. an estimated cost-per-guest the user
  never gave) must be labeled `(estimated — not a real quote)`, never
  presented as a real market rate.
- **No invented vendors**: the LLM must never name a specific factual venue,
  vendor, or business — only generic types (e.g. "a kalyana mandapam"),
  unless the user themselves named one.

The Stage 8 agent's `SYSTEM_PROMPT` carries the same three rules, so both
response-generation paths stay consistent.

**Try it:**
```bash
python scripts/planning_graph_cli.py "Plan a traditional South Indian wedding in Bangalore for 300 guests with a ₹10 lakh budget."
# or, interactively:
python scripts/planning_graph_cli.py
```
This prints the node path taken, every tool executed, the budget status and
optimization count, and the final answer.

**Tests** (`tests/test_wedora_graph.py`), all using **mocked LangChain LLM
responses** (no real API calls), covering every required scenario:
- **RAG path** — knowledge-only question; asserts `rag_research` runs and
  `tool_execution` is skipped entirely.
- **Tool path** — calculation-only question; asserts the reverse.
- **Mixed path** — the full South Indian wedding example; asserts both run,
  in order.
- **Normal workflow / successful termination** — a straightforward in-budget
  plan; asserts it ends at `final_response` with `optimization_count == 0`.
- **Over-budget optimisation** — asserts `optimize_plan` fires, `tool_execution`
  and `generate_wedding_plan` re-run ("recalculate"), and the second
  `validate_budget` pass resolves to `within_budget`.
- **Maximum iteration protection** — a scenario that's over budget no matter
  how much the cost-per-guest is reduced; asserts `optimize_plan` runs
  exactly `max_optimization_iterations` times and the graph still terminates
  with a final response (not an exception, not an unbounded loop), plus a
  variant asserting a custom lower cap is respected.

`tests/test_plan_generation_prompt.py` covers the response-format rules above
directly (no LLM call needed, since these are prompt-content and
context-formatting checks): all 11 section headings are present and in
order; the provenance/pricing/vendor rules and the "narrow question" carve-out
appear in both the graph's and the Stage 8 agent's prompts; and
`_build_plan_context` correctly attaches the citation reminder to knowledge-base
findings and the `mock_demo` → "(estimated — not a real quote)" reminder to
tool results, while omitting sections entirely when there's no data for them.

## Session memory

Stage 10 adds session-scoped memory of a user's wedding requirements, so a
later message doesn't need to repeat everything already established. Example:

```
User: "My wedding budget is ₹10 lakh."
  ... later in the same session ...
User: "Increase the guest count to 400."
```

Wedora still knows the budget is ₹10 lakh and recalculates the plan with the
new guest count against it — it doesn't need the budget restated.

**Clear state model** (`app/memory/requirements.py`, `WeddingRequirementsMemory`):
a plain dataclass holding exactly the fields Stage 10 asks for — `total_budget`,
`guest_count`, `location`, `wedding_date`, `style`, `food_preference`,
`duration_days`, plus `cost_per_guest_estimate`/`meal_events` (needed for the
budget/catering tools) and `selected_options: dict[str, str]` for previously
chosen items (e.g. `{"venue": "Grand Kalyana Mandapam"}`). It has four
operations: `update(**fields)` (merge in newly-known fields — a `None` never
erases a remembered value, and unknown keys like `needs_rag` are ignored so
per-turn decisions don't pollute durable memory), `record_selection(category,
value)`, `to_dict()` (a plain-dict snapshot for seeding graph state), and
`clear()`.

**No persistent storage:** `WeddingRequirementsMemory` is a plain in-process
Python object — nothing is written to disk, a database, or any external
store. It lives exactly as long as whatever holds a reference to it (a
variable in the CLI's interactive loop, or a Streamlit `st.session_state`
entry); closing the session discards it, same as `ConversationMemory` from
Stage 1.

**Integration with the LangGraph state:** `WedoraPlanningGraph.run()` gained
an optional `memory` parameter (`app/graph/wedora_graph.py`):
1. Before invoking the graph, `memory.to_dict()` seeds a new `known_requirements`
   field on `WedoraGraphState` (`app/graph/state.py`) — a snapshot of what's
   remembered, kept separate from `requirements` (this turn's *working* state).
2. The `analyze_requirements` node's structured extraction now only reports
   what the **current** message mentions (its prompt was updated accordingly);
   `_merge_requirements()` (`app/graph/nodes.py`) then overlays those fields
   onto `known_requirements` — a field is only overwritten when this message
   actually mentions it, otherwise the remembered value carries forward.
   `needs_rag`/`needs_tools`/`rag_query` are always taken fresh, since those
   describe this turn's message, not a durable fact.
3. After the graph finishes, `memory.update(**final_requirements)` writes the
   merged, current requirements back into memory, ready for the next turn.

(Note: fixed a latent bug while wiring this up — `meal_events` previously
defaulted to `1` inside the extraction schema itself, which would have
silently overwritten a remembered value like `2` on any turn that didn't
mention meal events. It's now `None` by default, like every other optional
field, so "not mentioned" and "explicitly 1" aren't conflated.)

**Try it:** run `python scripts/planning_graph_cli.py` (no arguments) — the
interactive loop keeps one `WeddingRequirementsMemory` for the whole session
and passes it into every `graph.run()` call, so you can reproduce the example
above directly.

**Tests:**
- `tests/test_requirements_memory.py` — unit tests for `WeddingRequirementsMemory`:
  setting fields, not letting `None` erase a remembered value, ignoring unknown
  keys, merging (not replacing) `selected_options`, `to_dict()`, and `clear()`.
- `tests/test_wedora_graph.py` (Stage 10 section) — graph integration with
  **mocked LangChain LLM responses**: the exact budget-then-guest-count
  example above (asserting the recalculation actually used the remembered
  ₹10 lakh budget, not a guessed one), `selected_options` accumulating across
  two separate turns, and a control test confirming `graph.run()` without a
  `memory` argument behaves as a fresh, stateless call.

## Streamlit UI

Stage 11 is the user-facing app (`main.py`) — everything from Stages 1–10
wired into one interface, run with:

```bash
streamlit run main.py
```

**Sidebar** — explicit structured wedding details (wedding date, location,
guest count, total budget, wedding style, food preference, wedding duration),
in an `st.form` so nothing is applied until you click **Apply details**. This
deliberately avoids a two-way sync bug: without a form, a stale sidebar value
could silently overwrite a budget you'd just updated via chat on the very
next rerun. A **Reset session** button clears memory, chat history, and every
result panel.

**Main area — 9 tabs:**

| Tab | Shows |
|---|---|
| Chat | The Stage 9/10 graph+memory-backed conversation, with clickable example questions before the first message |
| Overview | Everything in session memory (budget, guest count, location, date, style, food preference, duration, selected options) as metrics |
| Budget | The latest `calculate_wedding_budget` result, as a progress bar per category |
| Venues | The latest `compare_venue_options` result — best value, ranked table |
| Catering | The latest `calculate_catering_cost` result |
| Schedule | The latest `create_wedding_schedule` result, as a table |
| Shopping list | The latest `create_shopping_list` result, as a table |
| Recommendations | The latest free-text answer, with its RAG sources if any |
| Technical details | 5 expandable panels — see below |

Each result panel is a **running summary across the whole session**, not
just the last turn: `app/ui/plan_state.py`'s `extract_latest_tool_results()`
picks the most recent successful result per tool out of every graph run's
`tool_call_log`, and `main.py` merges each turn's results into
`st.session_state.plan_state` — so asking about catering, then later asking
an unrelated ceremony question, doesn't make the Catering tab disappear.

**Technical details tab** — the 5 expandable sections requested for the
capstone demonstration, all reading directly off the latest `WedoraGraphResult`:
1. **Retrieved RAG sources** — `result.retrieved_knowledge`
2. **Tools executed** — `result.tool_call_log` (arguments + output, as JSON)
3. **Agent decisions** — `result.requirements` (the merged structured
   requirements plus `needs_rag`/`needs_tools`/`rag_query` for that turn)
4. **LangGraph execution** — `result.node_log`, the actual path taken through
   the graph (e.g. `analyze_requirements → tool_execution → generate_wedding_plan
   → validate_budget → final_response`)
5. **Budget optimisation iterations** — `result.optimization_count`,
   `result.budget_status`, and `result.budget_details`

(`retrieved_knowledge` and `budget_details` were added to `WedoraGraphResult`
in this stage — the graph already computed them internally but didn't
previously expose them to callers.)

**No API keys exposed:** the sidebar only ever shows a boolean
"configured"/"not configured" status (`app.config.settings.load_settings()`
succeeding or not) — never the key value. As defense in depth, `_sanitize_error_message()`
strips anything matching an API-key-like pattern from error text before it
reaches the chat or an `st.error()` banner, since a provider's own error
response can echo back a partially-masked key (verified directly: an invalid
key produces OpenAI's `"Incorrect API key provided: sk-***...`" message,
which the sanitizer redacts before it's ever displayed).

**Verification:** no headless browser was available in this environment, so
the app was verified with Streamlit's own `AppTest` headless test framework
(`streamlit.testing.v1.AppTest`), which executes the real script — this is
`tests/test_streamlit_app.py`, run alongside manual `AppTest`-driven checks
during development (initial render, sidebar form → memory → Overview tab,
reset button, and a live call against an invalid key to confirm the failure
path degrades to a chat message rather than crashing the app). Covers:
- The app loads with zero exceptions; all 9 tabs, all 7 sidebar fields, and
  the chat input render; no API key string appears anywhere on the page.
- Submitting the sidebar form updates memory and the Overview tab's metrics.
- The reset button clears memory and chat history.
- A simulated LLM failure (**mocked**, no real API calls) is shown as a chat
  message, not an app crash.
- A simulated successful run (**mocked**) populates `plan_state` and is
  visible in both the Budget tab and the Technical details tab's execution path.

## Evaluation

Stage 13 adds a 40-case evaluation suite (`data/evaluation/wedora_evaluation_cases.json`)
covering every required area — RAG, tool calling, the agent, LangGraph, and the
calculation tools — plus a runner and report generator.

**Design principle — deterministic first:** most cases need no live LLM call
at all. Wherever a case's pass/fail criterion can be checked by exact/structural
comparison, it is — even when the code path under test involves an LLM
decision, that decision is scripted (mocked) so the check is 100% reproducible.
A live API call is used only where the thing being tested *is* the LLM's own
judgment, and even then the grading is usually still exact-match; a genuine
LLM-as-judge is used for exactly one criterion — response groundedness —
because "does this text stay faithful to retrieved context" has no
deterministic proxy.

| Category | Subcategory | Cases | How it's run | Needs a live key? |
|---|---|---|---|---|
| Calculations | budget, catering, guest_capacity, travel_cost | 9 | Direct call to `execute_tool()` with given arguments; exact output comparison | No |
| Tool calling | correct_execution | 3 | Same direct `execute_tool()` mechanism (incl. an unknown-tool-name safety case) | No |
| Tool calling | correct_tool_selection, correct_arguments | 6 | Real `ToolCallingLLMService.run()` (Stage 7); check the tool/arguments it actually chose | **Yes** |
| Agent | correct_rag_usage, correct_tool_usage | 4 | Real `WedoraPlanningAgent.plan()` (Stage 8) with `ChatOpenAI` mocked to a scripted tool-call sequence; check the retriever/tools were (or weren't) actually invoked | No |
| Agent | appropriate_reasoning_path | 2 | Real `WedoraPlanningAgent.plan()`; check which tools it chose to use for a real message | **Yes** |
| LangGraph | routing, optimization_loop, termination | 7 | Real `WedoraPlanningGraph.run()` (Stage 9) with `ChatOpenAI` mocked to a scripted requirement-analysis/tool-call/answer sequence (including multi-round sequences for the optimization loop); check `node_log`, `optimization_count`, `budget_status` | No |
| RAG | retrieval_relevance, source_correctness | 6 | Real `Retriever.retrieve()` (needs real embeddings); check expected source membership, adapting Stage 5's approach | **Yes** |
| RAG | grounded_responses | 3 | Real `WedoraPlanningGraph.run()`, then a **second, real LLM call** as judge, scoring a structured `{grounded: bool, reasoning: str}` verdict | **Yes** (2 live calls per case) |

23 of the 40 cases need no API key at all and always run; the remaining 17
(tool selection/arguments, live agent reasoning, all of RAG) need a real
`OPENAI_API_KEY` and are **skipped, not failed,** without one — the report
stays honest about what it could check rather than reporting false failures.

Each case (`app/evaluation/eval_case.py`, `EvalCase`) documents exactly the
fields the stage asked for: `input`, `expected_behavior`, `expected_tool`,
`expected_source` (RAG cases), and `evaluation_criteria` — plus
`evaluation_method` (`deterministic`/`llm_judge`) and `requires_live_api`.

**Try it:**
```bash
python scripts/run_evaluation.py                                    # print the report
python scripts/run_evaluation.py --quiet                            # report only, skip the per-case list
python scripts/run_evaluation.py --save-json data/evaluation/latest_report.json
```

**The report** (`app/evaluation/eval_report.py`) gives:
- **Total tests, passed, failed, skipped**
- **Failure reasons** — one line per failed case, prefixed with its id
- **Major weaknesses** — subcategories ranked by failure count (or, when
  nothing failed but cases were skipped, a note that live-API categories
  weren't evaluated) — a synthesis, not just a raw list

Run today (no `OPENAI_API_KEY` configured yet): **23/23 runnable cases pass,
0 failures**, 17 skipped pending a real key — i.e. calculations, tool
execution, and all LangGraph/mocked-agent control-flow are fully verified
right now; RAG quality and live tool-selection/reasoning remain unverified
until a key is added.

**Tests** (`tests/test_eval_case.py`, `tests/test_eval_report.py`,
`tests/test_eval_runner.py` — 38 tests, no real network calls): dataset
validation (≥25 cases, every required subcategory present, no duplicate
ids), the report's aggregation/ranking logic, every deterministic/mocked
handler run against its real dataset case, and the *live* handlers
(tool-selection, agent-reasoning, RAG retrieval, the groundedness judge)
exercised with mocked LLM/retriever responses to verify their checking logic
without needing a real key.

## Security review

See [SECURITY.md](../SECURITY.md) for a full security and quality review:
hard-coded secrets, safe tool execution, prompt injection posture, input
validation, bounded agent loops, API call limits, error handling, file
handling, test coverage, and dependency hygiene — including what was fixed
during the review and, importantly, what remains a limitation.
