"use client";

import { useEffect, useRef } from "react";

import { MessageBubble } from "@/components/MessageBubble";
import { TypingIndicator } from "@/components/TypingIndicator";
import type { ChatMessage } from "@/lib/types";

const SUGGESTIONS = [
  "I have 300 guests and a total budget of ₹10 lakh. Create a wedding budget.",
  "What ceremonies should I include in a traditional South Indian wedding?",
  "How much will catering cost for 400 guests?",
  "Create a shopping list for my wedding.",
];

interface ChatWindowProps {
  messages: ChatMessage[];
  streamingText: string;
  isThinking: boolean;
  isStreaming: boolean;
  onSuggestionClick: (text: string) => void;
}

export function ChatWindow({ messages, streamingText, isThinking, isStreaming, onSuggestionClick }: ChatWindowProps) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streamingText, isThinking]);

  const isEmpty = messages.length === 0 && !isStreaming;

  return (
    <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-6">
      {isEmpty ? (
        <div className="mx-auto flex h-full max-w-lg flex-col items-center justify-center text-center">
          <h2 className="text-xl font-semibold text-neutral-800">Plan your wedding with Wedora</h2>
          <p className="mt-2 text-sm text-neutral-500">
            Ask about budgets, ceremonies, schedules, or shopping lists — grounded knowledge, real calculations.
          </p>
          <div className="mt-6 grid w-full grid-cols-1 gap-2 sm:grid-cols-2">
            {SUGGESTIONS.map((suggestion) => (
              <button
                key={suggestion}
                type="button"
                onClick={() => onSuggestionClick(suggestion)}
                className="rounded-lg border border-neutral-200 px-3 py-2 text-left text-sm text-neutral-600 hover:border-wedora/40 hover:bg-wedora/5"
              >
                {suggestion}
              </button>
            ))}
          </div>
        </div>
      ) : (
        <div className="mx-auto flex max-w-3xl flex-col gap-4">
          {messages.map((message, i) => (
            <MessageBubble key={i} role={message.role} content={message.content} />
          ))}
          {isThinking && <TypingIndicator />}
          {isStreaming && streamingText && <MessageBubble role="assistant" content={streamingText} />}
          <div ref={bottomRef} />
        </div>
      )}
    </div>
  );
}
