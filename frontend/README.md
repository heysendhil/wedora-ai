# Wedora frontend

A ChatGPT-style Next.js (App Router, TypeScript, Tailwind) chat UI for Wedora,
talking to the FastAPI backend in `app/api/` over HTTP + SSE.

> **Status: verified except for visual/interactive checks.** The build
> machine has no Node.js/npm by default; a local Node 20 was installed to
> verify this. `npm install`, `npx tsc --noEmit`, and `npm run build` all
> pass clean. The full chat flow (create conversation → send message → SSE
> stream → persisted history) was replayed against the real backend using
> Node's native `fetch`/`ReadableStream` (the same APIs a browser exposes),
> exercising the exact parsing code in `src/lib/api.ts` — tokens streamed,
> reassembled text matched the final message, and plan-card data came back
> correctly. What's **not** verified: actually opening the page in a browser
> and clicking through it (no headless browser available here) — so layout,
> CSS, and UI interactions haven't been visually confirmed. Please do a
> visual pass and report anything that looks off.

## Setup

```bash
# from repo root, start the backend first
uvicorn app.api.server:app --reload --port 8000

# then, in this directory
cp .env.local.example .env.local
npm install
npm run dev
```

Opens at `http://localhost:3000`.

## What's here

- `src/app/` — root layout + the single chat page (`page.tsx`).
- `src/components/` — `Sidebar` (conversation list + new/delete), `ChatWindow`
  (message list + empty-state suggestions), `MessageBubble` (markdown via
  `react-markdown`/`remark-gfm`), `MessageInput`, `TypingIndicator`,
  `ErrorBanner`, and `PlanPanel` hosting the three wedding-planning cards
  (`cards/BudgetCard`, `cards/ScheduleCard`, `cards/RecommendationsCard`).
- `src/hooks/useChat.ts` — owns the active conversation: selecting one,
  creating one on first send, optimistic user-message append, and consuming
  the backend's SSE stream (`token` → `done`/`error`).
- `src/hooks/useConversations.ts` — the sidebar's conversation list.
- `src/lib/api.ts` — typed fetch wrapper, including manual SSE parsing (plain
  `EventSource` can't POST a body, so the chat stream is read via
  `response.body.getReader()`).
- `src/lib/types.ts` — TypeScript mirrors of `app/api/schemas.py` and the
  tool result shapes in `app/tools/*.py`.

## On "streaming"

The backend doesn't stream tokens from the LLM itself — `WedoraPlanningGraph`
runs to completion first (RAG + tool calls + generation), then the finished
text is chunked over SSE for a typing effect. So there are two phases: a
"thinking" phase (the `TypingIndicator`, while the graph actually runs —
this is most of the wait) and a fast, cosmetic "streaming" phase once the
answer is ready. See the comment in `app/api/routes.py::_run_and_stream`.

## If something's broken

Data flow and build are verified; if something's still off it's most likely
visual/UX polish — spacing, responsive breakpoints, markdown styling, mobile
sidebar drawer behavior — none of which could be checked without opening a
real browser.
