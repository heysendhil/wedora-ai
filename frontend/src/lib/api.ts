import type { ConversationDetail, ConversationSummary, StreamDonePayload } from "./types";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export class ApiError extends Error {}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, {
      headers: { "Content-Type": "application/json" },
      ...init,
    });
  } catch {
    throw new ApiError("Couldn't reach the Wedora backend. Is it running?");
  }

  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new ApiError(body?.detail ?? `Request failed (${response.status})`);
  }

  if (response.status === 204) {
    return undefined as T;
  }
  return response.json() as Promise<T>;
}

export function listConversations(): Promise<ConversationSummary[]> {
  return request("/api/conversations");
}

export function createConversation(): Promise<ConversationSummary> {
  return request("/api/conversations", { method: "POST" });
}

export function getConversation(id: string): Promise<ConversationDetail> {
  return request(`/api/conversations/${id}`);
}

export function deleteConversation(id: string): Promise<void> {
  return request(`/api/conversations/${id}`, { method: "DELETE" });
}

interface StreamMessageHandlers {
  onToken: (text: string) => void;
  onDone: (payload: StreamDonePayload) => void;
  onError: (message: string) => void;
}

/** Parses one or more complete "event: X\ndata: Y" SSE blocks out of a raw text
 * buffer, returning the parsed events and whatever incomplete tail remains. */
function parseSseBuffer(buffer: string): { events: { event: string; data: string }[]; rest: string } {
  const blocks = buffer.split("\n\n");
  const rest = blocks.pop() ?? "";
  const events = blocks.flatMap((block) => {
    const lines = block.split("\n");
    const eventLine = lines.find((line) => line.startsWith("event: "));
    const dataLine = lines.find((line) => line.startsWith("data: "));
    if (!eventLine || !dataLine) return [];
    return [{ event: eventLine.slice("event: ".length), data: dataLine.slice("data: ".length) }];
  });
  return { events, rest };
}

/** POSTs a chat message and streams the SSE response. Plain EventSource can't
 * send a POST body, so this reads the fetch response body manually. */
export async function streamMessage(
  conversationId: string,
  message: string,
  handlers: StreamMessageHandlers,
  signal?: AbortSignal,
): Promise<void> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}/api/conversations/${conversationId}/messages`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
      signal,
    });
  } catch (err) {
    if ((err as Error).name === "AbortError") return;
    handlers.onError("Couldn't reach the Wedora backend. Is it running?");
    return;
  }

  if (!response.ok || !response.body) {
    handlers.onError(`Request failed (${response.status})`);
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const { events, rest } = parseSseBuffer(buffer);
      buffer = rest;

      for (const { event, data } of events) {
        const parsed = JSON.parse(data);
        if (event === "token") {
          handlers.onToken(parsed.text as string);
        } else if (event === "done") {
          handlers.onDone(parsed as StreamDonePayload);
        } else if (event === "error") {
          handlers.onError(parsed.message as string);
        }
      }
    }
  } catch (err) {
    if ((err as Error).name !== "AbortError") {
      handlers.onError("Lost connection while Wedora was responding.");
    }
  }
}
