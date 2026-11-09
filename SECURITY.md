# Security review — Wedora

**This document is honest, not reassuring.** Wedora is a GenAI capstone
project intended for local, single-operator use and demonstration. It has
**not** been penetration tested, has **no** authentication/authorization
layer, and **must not be treated as production-ready** or deployed publicly
without the additional hardening described in [Known limitations](#known-limitations-and-residual-risks)
below.

This review covers: hard-coded secrets, secrets in git, unsafe/arbitrary
tool or code execution, prompt injection, unvalidated tool inputs, excessive
LLM permissions, infinite agent loops, excessive API calls, error handling,
file handling, test coverage, and dependency hygiene.

## Fixes made during this review

| Issue | Where | Fix |
|---|---|---|
| `Settings` (which holds the real Gemini API key) leaked the key via its default dataclass `__repr__`/`__str__` — any accidental `print(settings)`, `logger.info("%s", settings)`, or `st.write(settings)` would print the raw key | `app/config/settings.py` | `google_api_key` field now has `repr=False`; verified the key is fully excluded from `repr()`/`str()` while remaining usable as an attribute. Regression test added (`tests/test_config.py`). |
| Streamlit's default `showErrorDetails = "full"` shows full tracebacks (file paths, internals) in the browser for any exception that escapes the app's own try/except blocks | `.streamlit/config.toml` (new) | Set `showErrorDetails = "none"` — generic message in the browser, full details still logged server-side. Defense-in-depth on top of the app's existing error handling. |
| `.gitignore` blanket-excluded `.streamlit/`, which would also have silently excluded the new (non-secret) `config.toml` from version control | `.gitignore` | Narrowed to `.streamlit/secrets.toml` specifically — the actual secret-bearing file stays ignored; `config.toml` is now tracked. |
| Failure to initialize the graph/vector store/embedding client was shown to the user but never logged server-side, making it hard to diagnose | `main.py` | Added `logger.exception(...)` alongside the existing `st.error(...)`. |
| Unused dependency: the bare `langchain` package was listed in `requirements.txt` but never imported anywhere (only `langchain-core` and `langchain-google-genai` are used directly) | `requirements.txt` | Removed. Verified by uninstalling it and running the full test suite (225/225 passing) and an `AppTest` load of the Streamlit app — both succeeded with it absent. |
| `app/rag/embeddings.py` (`EmbeddingService`) had no dedicated unit test | `tests/test_embeddings.py` (new) | Added 4 tests: batch embedding, empty-input short-circuit, single-query embedding, and Gemini-error wrapping. |
| `cli.py` (the Stage 2 command-line chat) had zero test coverage | `tests/test_cli.py` (new) | Added 5 tests: exit command, EOF, blank-input handling, a full question/answer round trip, and graceful handling of an `LLMServiceError`. |

No other issues in the checklist below required a code change — the
sections marked "Already safe" describe an existing safeguard verified
during this review, not a new fix.

## Hard-coded secrets / secrets in git — already safe

- No API key, password, or credential is hard-coded anywhere in the source
  (verified by pattern-matching for `AIza...`, `sk-...`, `api_key=`,
  `password=`, `secret=` across all `.py`/`.md`/`.toml`/`.json`/`.txt` files).
- The only `AIza...`/`sk-...`-shaped strings in the codebase are fixture
  placeholders used exclusively with **mocked** clients in tests/evaluation
  code (`"test-key"`, `"AIza-test-key"`, `"eval-runner-test-key"`, etc.) —
  these are never sent to a real API and grant no access to anything.
- `git log` shows **zero commits** — nothing has ever been committed, so
  nothing has ever been pushed to a remote either.
- `.env` (the only file that ever holds the real key) is gitignored and
  verified via `git check-ignore`. `.env.example` (the tracked template)
  contains no real value, only empty placeholders.
- `.streamlit/secrets.toml` (Streamlit's own secrets mechanism, unused by
  this project — it uses `python-dotenv` + `.env` instead) is explicitly
  gitignored in case it's ever created locally.
- The Gemini SDK client (`google.genai.Client`) and LangChain's
  `ChatGoogleGenerativeAI` were both checked directly — neither exposes the
  API key via `repr()`.

## Unsafe tool execution / arbitrary code execution — already safe

- Whole-codebase search confirms **no** `eval`, `exec`, `os.system`,
  `subprocess`, `pickle.load(s)`, `__import__`, `compile()`, or
  `shell=True` anywhere in `app/`, `main.py`, `cli.py`, or `scripts/`.
- Every place the LLM's chosen tool name is turned into actual code is a
  **fixed dictionary lookup** (`TOOL_HANDLERS.get(name)` in
  `app/tools/registry.py`), never `getattr`/dynamic import/`eval` on an
  LLM-provided string. An unrecognized tool name fails cleanly with
  `ToolInputError("Unknown tool: ...")` — it cannot execute anything.
- The two `setattr()` calls in the codebase (`app/memory/requirements.py`)
  are both restricted to a hard-coded allowlist of dataclass field names
  checked *before* the call — a value can never set an arbitrary attribute,
  even though the data ultimately originates from LLM-extracted JSON.
- No tool, RAG path, or LLM-driven code path performs a filesystem write, a
  shell command, or an outbound network call other than to Google Gemini or
  the local (on-disk, no-network) ChromaDB — verified by searching for
  `open(..., "w")`, `requests.*`, `httpx.*`, `urllib.request`, and
  `shutil.rmtree/copy`.

## Excessive LLM permissions — already safe

The LLM's entire action surface is exactly **9 tools**: 8 pure calculation
tools (budget, catering, guest capacity, schedule, shopping list, venue
comparison, travel cost, weather — all deterministic, no side effects) plus
one read-only knowledge-base search. It cannot read or write arbitrary
files, run shell commands, make arbitrary HTTP requests, or access anything
beyond what those 9 tools expose. This was confirmed by directly enumerating
the schemas/tools passed to the model at both the Stage 7 (raw tool-calling)
and Stage 8 (LangChain agent) layers.

## Prompt injection — residual risk, not eliminated (inherent to LLM apps)

Prompt injection (a user's message trying to override system instructions,
or trying to convince the model to misuse a tool) **cannot be fully
eliminated** in any LLM-based system — this is a known, open problem, not
something unique to Wedora. What limits its impact here:

- **No privileged or destructive action is gated solely on trusting LLM
  output.** Every tool is a pure, side-effect-free calculation or a
  read-only search over a static local knowledge base — there is nothing
  for a successful injection to "do" beyond producing an unwanted text
  response or a validated (if unexpected) tool call.
- **The RAG knowledge base is static, developer-authored demo content**
  (`data/knowledge/`) — not live web content, not user-uploaded, not
  editable at runtime. There is no vector for injecting instructions via
  "poisoned" retrieved documents.
- **Tool arguments are still validated** even if an injection succeeds in
  getting a tool called (see next section) — the worst case is a
  nonsensical but harmless calculation (e.g., an absurd guest count),
  not an out-of-bounds or unsafe operation.
- System prompts (`app/graph/nodes.py`, `app/agents/planning_agent.py`)
  never instruct the model to treat retrieved content or tool output as
  authoritative instructions to follow.

**Not mitigated:** a user can still try to make the model reveal its system
prompt, go off-topic, or produce misleading wedding-planning advice. None of
the system prompts contain secrets, so prompt disclosure is a minor
information leak (of non-sensitive prompt engineering text) at most, not a
security breach.

## Unvalidated tool inputs — already safe, with one documented gap

Every tool call goes through **two independent validation layers** before
any calculation runs:
1. **Structured schema validation** — Pydantic models (LangChain
   `StructuredTool.args_schema` at the agent layer) or JSON-schema-driven
   type/shape checks (`app/tools/registry.py`) reject wrong types, missing
   required fields, and malformed `HH:MM`/`YYYY-MM-DD` strings.
2. **Business-rule validation** inside each tool function
   (`app/tools/*.py`) — e.g., budgets must be positive, category
   percentages must sum to 100, guest counts must be positive integers.

**Documented gap:** neither layer enforces an *upper* bound (e.g., nothing
stops a guest count of 10,000,000 or a 500-day wedding). This isn't
currently exploitable as a crash or resource-exhaustion vector — all tool
operations are O(n) on the size of the arguments themselves, and the
arguments' size is naturally bounded by the LLM's own output-token limit —
but it means a wildly out-of-range value could produce a wildly out-of-range
(if arithmetically correct) result that a human should sanity-check rather
than trust blindly.

## Infinite agent loops — already safe

All three agentic loops in the codebase have a hard, configurable iteration
cap, verified by direct inspection and by tests that specifically assert
the cap is respected:

| Loop | Cap | Default | Behavior at cap |
|---|---|---|---|
| Stage 7 `ToolCallingLLMService` | `max_tool_call_rounds` | 5 | Raises `ToolCallingServiceError` |
| Stage 8 `WedoraPlanningAgent` | `max_tool_call_rounds` | 5 | Raises `AgentServiceError` |
| Stage 9 `WedoraPlanningGraph` (budget optimization loop) | `max_optimization_iterations` | 3 | Terminates **gracefully** with a "couldn't fully resolve" note — no exception, no infinite loop |

`max_optimization_iterations` is a **constructor parameter set only by
developer/operator code** (`main.py`, scripts, tests) — it is never derived
from user chat input, so a user cannot manipulate it. Note: if a developer
configured it to a very large number, LangGraph's own default
`recursion_limit` (25) would trip first, raising `GraphRecursionError`
rather than our intended graceful termination — `main.py`'s broad
exception handler around `graph.run()` still prevents an app crash, but the
user-facing message would be the generic error text instead of the graceful
over-budget note. This is a configuration footgun, not a security issue
(not attacker-reachable).

## Excessive API calls — already safe

- No custom retry/backoff logic exists anywhere in the codebase (verified
  by search) — Wedora never configures `HttpRetryOptions`, so the Gemini SDK
  makes a single attempt per call and raises immediately on failure (its
  own documented behavior when retry options are left unset), never a
  custom multiplier.
- The Streamlit UI caches expensive resource construction
  (`@st.cache_resource` on graph/client setup) so clients aren't rebuilt on
  every rerun — only genuinely new chat messages trigger new API calls.
- Worst-case API calls for a single chat turn are bounded and enumerable:
  1 requirement-analysis call + 1 embedding call (if RAG is needed) +
  up to `(max_optimization_iterations + 1)` rounds of (1 tool-selection
  call + 1 plan-generation call) — with the default cap of 3, that's at
  most **~10 Gemini API calls per user message**, not unbounded.
- The evaluation suite's `grounded_responses` cases make **2** live calls
  each (the system under test, then a separate judge call) — documented in
  `README.md`'s Evaluation section so this cost is expected, not a
  surprise, when running `scripts/run_evaluation.py` with a real key.

## Poor error handling — already safe (one gap fixed, see table above)

- **No bare `except:` clauses exist anywhere** in the codebase (verified by
  search) — bare excepts are a classic anti-pattern that can hide
  `KeyboardInterrupt`/`SystemExit` and make debugging much harder.
- Every broad `except Exception` is a deliberate, commented defensive
  boundary (wrapping a third-party library's failure into a typed
  exception, or converting a failure into a graceful user-facing message)
  — never a silent swallow. Each either re-raises as a typed exception
  (`ToolExecutionError`, `LLMServiceError`, `AgentServiceError`,
  `ToolCallingServiceError`) or logs via `logger.warning`/`.error`/
  `.exception` before continuing.
- The one gap found (graph initialization failure not logged server-side)
  is fixed — see the table above.

## Insecure file handling — already safe

- **No file upload or arbitrary file path ever comes from user input.**
  There is no `st.file_uploader`/`accept_file` anywhere in the UI.
- Every file path in the system (`data/knowledge/`, `data/chroma_db/`,
  `data/evaluation/*.json`) is either a fixed relative path resolved
  against the project root, or comes from an environment variable that
  only the deploying operator sets (`.env`) — never from a chat message or
  any other request-time input.
- `scripts/run_evaluation.py --save-json <path>` takes a path from the
  command line, which is fine: it's a local developer tool invoked by a
  trusted operator, not a remote-facing input.

## Missing tests — two real gaps found and fixed, one documented

- `app/rag/embeddings.py` and `cli.py` had no dedicated tests — both fixed
  (see table above). The full suite is now **225 tests**, all using mocked
  LLM/HTTP responses — **no test makes a real network call.**
- **Documented gap:** not every individual Streamlit result tab
  (Venues/Catering/Schedule/Shopping list) has its own populated-state
  render test; `tests/test_streamlit_app.py` explicitly proves the pattern
  once (via the Budget tab) and proves every tab's empty state on initial
  load. The underlying data-population logic (`extract_latest_tool_results`)
  is separately fully tested in `tests/test_ui_plan_state.py`. Given the
  render functions are thin `.get()` + `st.dataframe()` calls with no
  independent logic, this is judged an acceptable, low-risk gap rather than
  one requiring near-duplicate tests for each tab.
- No dependency-vulnerability scan (e.g. `pip-audit`, `safety`) has been
  run as part of this review — see limitations below.

## Unnecessary dependencies — one found and removed

`requirements.txt` was reviewed dependency-by-dependency. The bare
`langchain` package was found unused (removed; see table above). Every
remaining dependency (`streamlit`, `google-genai`, `python-dotenv`, `pytest`,
`chromadb`, `langchain-google-genai`, `langgraph`) is directly imported and used.

## Known limitations and residual risks

**Wedora is not production-ready. Do not deploy it publicly without
addressing the items below.**

- **No authentication or authorization.** Anyone with network access to a
  running instance can use it and see whatever is in that session's memory.
  There is no login, no per-user isolation beyond Streamlit's own
  per-browser-tab session state, and no access control of any kind.
- **No rate limiting.** If exposed beyond `localhost`, one user could
  exhaust the configured Gemini budget for everyone with no built-in cap
  on total requests, cost, or concurrent sessions.
- **No persistent storage, by design** (Stage 10's explicit requirement) —
  this means no audit trail either. If you need to know who asked what and
  when, this system does not provide it.
- **Prompt injection is not eliminated**, only limited in impact (see
  above) — treat any LLM-based system's text output as untrusted content,
  not as ground truth.
- **No upper-bound validation on tool inputs** (see above) — extreme
  values produce extreme but "correct" arithmetic, not a crash, but also
  not a sanity-checked result.
- **The knowledge base is demo/sample content**, explicitly marked as such
  in every document — it must never be presented to end users as vetted,
  factual wedding-planning guidance, and prices/estimates from the
  calculation tools are illustrative, not real market rates (both are
  already labeled as such in the app's own responses per the Stage 12
  prompt rules, but this is worth restating here as a hard limitation of
  what this system can respectably claim to know).
- **`showErrorDetails = "none"` hides tracebacks from the browser, not from
  the server.** Whoever operates the server still has full tracebacks (and
  potentially sensitive data) in their console/log output — securing that
  log storage is the operator's responsibility, not something this app
  manages.
- **No dependency-vulnerability scanning has been performed.** Before any
  real deployment, run `pip-audit` (or equivalent) against the exact pinned
  versions in use and address any known CVEs.
- **No HTTPS/network-security posture is defined**, because this app is
  designed to run locally (`streamlit run main.py` on `localhost`). Running
  it anywhere network-reachable requires TLS termination, a reverse proxy,
  and the authentication/rate-limiting called out above at minimum.
- **The test suite validates logic, not live LLM quality.** All 225 tests
  use mocked LLM/embedding responses for reproducibility and to avoid
  real API costs in CI — they prove the code does the right thing *given* a
  particular model response, not that the model will reliably produce that
  response. Actual output quality can only be assessed by running the
  Stage 13 evaluation suite's live-API cases (`scripts/run_evaluation.py`)
  with a real `GOOGLE_API_KEY`, and by manual review.
