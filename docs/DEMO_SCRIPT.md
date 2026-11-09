# Wedora — 7-minute capstone demo script

**Scenario (fixed throughout the demo):** a traditional South Indian wedding
in Bangalore, 300 guests, ₹10 lakh total budget, 2 days — introduced in turn 1
and refined (not restated) in later turns, so the same conversation also
demonstrates session memory.

**Format:** one continuous Streamlit chat session (`streamlit run main.py`),
with the **Technical details** tab opened after each response to point at
the specific evidence for that step. Keep that tab's browser window/tab
ready to switch to instantly — don't waste demo seconds finding it live.

**Total run time:** ~6:40 of scripted content + buffer to 7:00. Step 3 has
built-in timing risk (see its note) — if you're behind schedule, Step 5
(evaluation) is the easiest to compress to a 10-second mention instead of a
live run.

## Before you start (do this before the audience arrives)

- [ ] `python scripts/build_knowledge_base.py` has been run at least once (RAG needs an index).
- [ ] `.env` has a real, working `GOOGLE_API_KEY`.
- [ ] `streamlit run main.py` is already running in a browser tab, reloaded fresh (empty chat, empty tabs).
- [ ] A terminal tab is ready, `cd`'d into the project, for Step 5.
- [ ] **Record a backup screen capture of a full successful run**, in advance — see [Backup plan](#backup-plan-if-the-gemini-api-is-unavailable). This is the single most effective insurance against a live-demo API outage.

## Step-by-step map

| Step | Time | Live prompt | Demonstrates |
|---|---|---|---|
| 1 | 0:00–1:10 | Opening planning question | (1) LLM conversation, (2) RAG retrieval, (3) Vector database |
| 2 | 1:10–3:00 | Ask for budget + catering cost | (4) Tool calling, (5) Agent decision-making, (6) LangGraph workflow, (7) Budget optimization |
| 3 | 3:00–4:10 | "Increase the guest count to 400" | (8) Conversation memory |
| 4 | 4:10–5:20 | "Give me the complete wedding plan" | (9) Final wedding plan |
| 5 | 5:20–6:00 | Terminal: run the evaluation suite | (10) Evaluation results |
| — | 6:00–7:00 | Wrap-up talking points | Security posture, limitations, Q&A buffer |

All 10 required capabilities are covered; several are grouped into the same
live interaction because that's how the system actually behaves in one
turn — narrating them as one coherent moment is more convincing than
artificially splitting a single response into separate demo beats.

---

## Step 1 — LLM conversation, RAG retrieval, vector database (≈70s)

**Type this exact prompt into the Chat tab:**

> I'm planning a traditional South Indian wedding in Bangalore for 300 guests, with a total budget of ₹10 lakh, over 2 days. What ceremonies are normally included in a traditional South Indian wedding?

**What to show on screen:**
1. Type the prompt, hit enter — narrate while it's thinking: "Wedora is reading this as natural language, not a form."
2. When the answer appears, point out it's a normal conversational reply — cites specific ceremonies, not a bulleted dump.
3. Switch to **Technical details → 1. Retrieved RAG sources**. Show the retrieved chunks and their source document titles/paths (e.g. `south_indian_traditions/south_indian_wedding_traditions_overview.md`, `tamil_wedding/tamil_wedding_day_rituals.md`).
4. Point at one sentence in the chat answer and the matching content in the retrieved chunk — "the answer is grounded in this specific document, not invented."

**What's happening internally:**
- The message goes to the LLM for **structured requirement extraction** — it pulls out guest count (300), budget (₹10L), location (Bangalore), style (traditional South Indian), duration (2 days), and — because the question asks about ceremonies — sets `needs_rag = true`.
- Because `needs_tools` is false this turn (no calculation was asked for), the graph **skips tool execution entirely** — a structural routing decision, not a no-op.
- The RAG retriever embeds the question (Gemini embeddings) and queries **ChromaDB**, the vector database, for the most similar chunks from the pre-embedded knowledge base.
- The LLM writes the final answer using only that retrieved context, citing the source document by title per the response-generation prompt rules.

**Technology demonstrated:** Gemini LLM (conversational reasoning + structured extraction) · RAG retrieval pipeline · ChromaDB vector database.

---

## Step 2 — Tool calling, agent decisions, LangGraph workflow, budget optimization (≈110s)

**Type this exact prompt:**

> Now create a full budget breakdown, and calculate the catering cost for 300 guests at ₹600 per guest across 2 meal events.

**What to show on screen:**
1. While it's processing, narrate: "This is going to trigger two calculations, and — watch — it's going to notice a problem with one of them."
2. When the answer comes back, it should mention the catering cost is being adjusted / optimized (₹600/guest → ~₹510/guest) to fit the budget. Read that line out loud.
3. Switch to **Technical details → 2. Tools executed** — show `calculate_wedding_budget` and `calculate_catering_cost` both ran, with their exact arguments and JSON output.
4. Switch to **3. Agent decisions** — show `needs_tools: true`, `needs_rag: false` for this turn, and the extracted requirements.
5. Switch to **4. LangGraph execution** — show the node path. It should read something like:
   `analyze_requirements → tool_execution → generate_wedding_plan → validate_budget → optimize_plan → tool_execution → generate_wedding_plan → validate_budget → final_response`
   Trace it with your cursor: "It calculated, checked the budget, found catering too expensive, adjusted, and recalculated — automatically, in one turn."
6. Switch to **5. Budget optimisation iterations** — show `optimization_count: 1`, `budget_status: within_budget`.

**What's happening internally (the numbers, verified in advance):**
- Default budget split allocates **32% of ₹10L = ₹3,20,000** to catering.
- 300 guests × ₹600 × 2 meal events = **₹3,60,000** — over the ₹3,20,000 allocation.
- `validate_budget` compares these two already-computed tool results directly (not an LLM guess) and flags `over_budget`.
- `optimize_plan` reduces the assumed cost-per-guest by 15% (₹600 → ₹510) and the graph **loops back** into `tool_execution` to recalculate — this is a real cycle in the LangGraph state graph, not a retry hack.
- 300 × ₹510 × 2 = **₹3,06,000** — now within the ₹3,20,000 allocation, so the loop exits after exactly **1** optimization pass. (It's capped at 3 passes by default and always terminates — see Step 2's graph diagram in the README if asked "what if it never resolves?")

**Technology demonstrated:** Gemini tool calling (structured function calls, validated arguments) · Agent decision-making (which tools, given the extracted requirements) · LangGraph workflow (typed state, conditional routing, the optimization cycle) · automatic budget optimization.

---

## Step 3 — Conversation memory (≈70s, includes a timing note)

**Type this exact prompt:**

> Increase the guest count to 400 — keep everything else the same.

**What to show on screen:**
1. Before it responds, ask the audience: "Notice I didn't repeat the ₹10 lakh budget, the location, or the style. Watch what it does."
2. When the answer returns, point out it recalculates using the **same budget, location, and style** from turn 1 — only the guest count changed.
3. Open **Overview** tab — show guest count now reads 400, while budget/location/style/duration are unchanged from what was set in Step 1.
4. Optionally reopen **Technical details → 5. Budget optimisation iterations** — this turn needs **2** optimization passes (not 1) because the larger guest count pushed catering further over budget: 400 × ₹510 × 2 = ₹4,08,000 is over ₹3,20,000, and even one 15%-cut pass (₹433.50/guest → ₹3,46,800) isn't quite enough — it takes a second pass (₹368.47/guest → ₹2,94,776) to land within budget.

**Timing note:** this turn does more work than Step 2 (two optimization passes instead of one), so it will take visibly longer. Use the wait time for the narration in point 4 above rather than standing in silence.

**What's happening internally:**
- `WeddingRequirementsMemory` merges this turn's extraction on top of what's already remembered: `guest_count` is overwritten (400), everything else (`total_budget`, `location`, `style`, `duration_days`, and even the previously-adjusted `cost_per_guest_estimate` of ₹510) carries forward untouched.
- This is a plain in-process Python object, not a database — it lives only for this session (see [Limitations](../README.md#limitations)).

**Technology demonstrated:** session-scoped conversation memory (`WeddingRequirementsMemory`), and — as a bonus — a second, real demonstration of the bounded optimization loop handling a larger discrepancy.

---

## Step 4 — Final wedding plan (≈70s)

**Type this exact prompt:**

> Now put together the complete wedding plan.

**What to show on screen:**
1. Let the full response render, then **scroll through it slowly**, calling out the section headings as they pass: Wedding Overview, Planning Strategy, Budget Breakdown, Venue Requirements, Catering Plan, Ceremony/Event Schedule, Photography & Decoration, Guest Management, Shopping List, Risks and Considerations, Next Steps.
2. Pause on one line that's labeled **`(calculated)`** and one labeled **`(Wedora recommendation)`** — "it tells you which parts are hard numbers and which are its own suggestion."
3. If any demo/estimated figure appears (e.g. from `check_weather` or `calculate_travel_cost` if the model happens to call them), point out the **"(estimated — not a real quote)"** label.
4. Switch to the **Budget**, **Catering**, and (if populated) **Schedule**/**Shopping list** tabs — show the same numbers rendered as structured panels, not just prose.

**What's happening internally:**
- This request needs both RAG (ceremony/venue/schedule guidance) and tools (recalculating with the now-remembered 400 guests) — `needs_rag` and `needs_tools` are both true, so the graph runs the full path: requirements → RAG → tools → plan generation → budget validation.
- The response-generation prompt enforces the 11-section structure **only** for a request like this one that's asking for a complete plan — a narrower question (like Step 2 or Step 3) gets a direct answer instead, which you've already shown.

**Technology demonstrated:** the full pipeline working together — this is the "so what" moment that ties Steps 1–3 into one coherent deliverable.

---

## Step 5 — Evaluation results (≈40s)

**Switch to the terminal and run:**

```bash
python scripts/run_evaluation.py --quiet
```

**What to show on screen:**
- Let it run (a few seconds), then point at the summary block: total tests, passed, failed, skipped, and the "major weaknesses" line.
- Say explicitly: "This is 40 automated test cases across RAG, tool calling, the agent, the LangGraph workflow, and every calculation — 23 of them need no live API call at all because the LLM's decision is scripted for reproducibility; the rest need a real key and are correctly marked *skipped*, not failed, if one isn't available."

**What's happening internally:**
- The 23 offline cases run the real LangGraph/agent code with `ChatGoogleGenerativeAI` mocked to a scripted decision sequence — proving the routing, tool dispatch, and optimization-loop logic is correct independent of what any specific LLM call returns.
- The remaining cases (tool selection from real language, RAG retrieval quality, response groundedness judged by a second LLM call) need a live key.

**Technology demonstrated:** the evaluation framework — deterministic-first testing philosophy, with LLM-as-judge reserved for the one criterion (response groundedness) that has no exact-match proxy.

*If you're short on time:* skip running it live and just say the numbers ("23 of 40 cases pass fully offline; the rest need a live key") while showing the `README.md` Evaluation table instead.

---

## Wrap-up talking points (fill remaining time / Q&A)

- "Every number in that plan came from a validated calculation, never LLM arithmetic."
- "Tool dispatch is a fixed allow-list — the model can never execute arbitrary code, only one of these 9 specific tools."
- "This is a capstone/demo project, not production software — see `SECURITY.md` for the full review, including what's *not* solved (no auth, no rate limiting, demo pricing data)."
- Offer to take a question by asking it directly in the chat live, if time allows.

---

## Backup plan if the Gemini API is unavailable

**Do this in advance, always:** record a short screen capture (video or a
sequence of screenshots) of a full successful run through Steps 1–4 and the
Step 5 terminal output, *before* the actual demo. If the API is down or slow
on the day, narrate over the recording instead of pretending it's live — this
is a completely normal and professional way to handle it.

If you'd rather demonstrate something live without the Gemini API, these
don't need any network call at all:

**1. Deterministic tools, live in a Python REPL** (instant, no API, no mocking):
```bash
python -c "
from app.tools.budget import calculate_wedding_budget
from app.tools.catering import calculate_catering_cost
print(calculate_wedding_budget(1_000_000))
print(calculate_catering_cost(guest_count=300, cost_per_guest=600, number_of_meal_events=2))
"
```
Narrate: "These are the same functions the agent calls — deterministic,
tested, and they don't need any LLM to run correctly."

**2. The offline half of the evaluation suite** (no API key needed at all):
```bash
python scripts/run_evaluation.py --quiet
```
23 of the 40 cases (calculations, tool execution, and all LangGraph/agent
control-flow) run with the LLM scripted/mocked — they'll still pass with no
network access whatsoever. The other 17 will show as `SKIP`, which is itself
worth narrating: "the system is designed to degrade honestly, not silently
pretend it checked something it couldn't."

**3. The full automated test suite** (also fully offline):
```bash
pytest -q
```
225 tests passing, zero real network calls — a strong, fast, visual proof of
correctness that needs nothing external.

**4. Walk the architecture diagrams instead of running the app:**
Open `README.md` on GitHub (rendered Mermaid diagrams) and narrate the
[Architecture](../README.md#architecture) and
[LangGraph workflow](../README.md#langgraph-workflow) diagrams as "here's
exactly what would happen" — point to the same node names
(`analyze_requirements`, `tool_execution`, `optimize_plan`, etc.) you would
have shown live in Step 2.

**5. If the app itself won't start** (not just the API): show the Streamlit
UI's own graceful failure — a fresh `streamlit run main.py` with no API key
configured shows a clear "Configuration error" message rather than crashing,
which is itself a legitimate (if less exciting) thing to point out about the
system's error handling.
