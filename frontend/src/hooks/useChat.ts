"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { createConversation, getConversation, streamMessage } from "@/lib/api";
import type { BudgetStatus, ChatMessage, ConversationSummary, PlanState } from "@/lib/types";

interface UseChatOptions {
  onConversationCreated?: (conversation: ConversationSummary) => void;
  onExchangeComplete?: (conversationId: string) => void;
}

/** Owns the active conversation end to end (which one is selected, its
 * messages, and sending to it) so that "type a message with nothing selected
 * yet" can create a conversation and stream straight into it without a
 * separate load-effect racing the optimistic message append. */
export function useChat(options: UseChatOptions = {}) {
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [planState, setPlanState] = useState<PlanState>({});
  const [budgetStatus, setBudgetStatus] = useState<BudgetStatus>("not_applicable");
  const [retrievedKnowledge, setRetrievedKnowledge] = useState<string[]>([]);
  const [streamingText, setStreamingText] = useState("");
  const [isThinking, setIsThinking] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const skipNextLoadRef = useRef(false);
  const optionsRef = useRef(options);
  optionsRef.current = options;

  const resetLocalState = useCallback(() => {
    abortRef.current?.abort();
    setMessages([]);
    setPlanState({});
    setBudgetStatus("not_applicable");
    setRetrievedKnowledge([]);
    setStreamingText("");
    setIsThinking(false);
    setIsStreaming(false);
    setError(null);
  }, []);

  useEffect(() => {
    if (!conversationId) {
      resetLocalState();
      return;
    }
    if (skipNextLoadRef.current) {
      skipNextLoadRef.current = false;
      return;
    }

    resetLocalState();
    let cancelled = false;
    getConversation(conversationId)
      .then((detail) => {
        if (cancelled) return;
        setMessages(detail.messages);
        setPlanState(detail.plan_state);
        setBudgetStatus(detail.budget_status);
        setRetrievedKnowledge(detail.retrieved_knowledge);
      })
      .catch((err) => {
        if (!cancelled) setError((err as Error).message);
      });

    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [conversationId]);

  const selectConversation = useCallback((id: string | null) => {
    setConversationId(id);
  }, []);

  const startNewConversation = useCallback(async (): Promise<ConversationSummary | null> => {
    try {
      const conversation = await createConversation();
      resetLocalState();
      skipNextLoadRef.current = true;
      setConversationId(conversation.id);
      optionsRef.current.onConversationCreated?.(conversation);
      return conversation;
    } catch (err) {
      setError((err as Error).message);
      return null;
    }
  }, [resetLocalState]);

  const sendMessage = useCallback(
    async (text: string) => {
      if (!text.trim() || isStreaming) return;

      let id = conversationId;
      if (!id) {
        const conversation = await startNewConversation();
        if (!conversation) return;
        id = conversation.id;
      }

      const userMessage: ChatMessage = { role: "user", content: text, created_at: new Date().toISOString() };
      setMessages((prev) => [...prev, userMessage]);
      setStreamingText("");
      setIsThinking(true);
      setIsStreaming(true);
      setError(null);

      const controller = new AbortController();
      abortRef.current = controller;
      const targetId = id;

      await streamMessage(
        targetId,
        text,
        {
          onToken: (chunk) => {
            setIsThinking(false);
            setStreamingText((prev) => prev + chunk);
          },
          onDone: (payload) => {
            setMessages((prev) => [
              ...prev,
              { role: "assistant", content: payload.message, created_at: new Date().toISOString() },
            ]);
            setPlanState(payload.plan_state);
            setBudgetStatus(payload.budget_status);
            setRetrievedKnowledge(payload.retrieved_knowledge);
            setStreamingText("");
            setIsThinking(false);
            setIsStreaming(false);
            optionsRef.current.onExchangeComplete?.(targetId);
          },
          onError: (message) => {
            setError(message);
            setStreamingText("");
            setIsThinking(false);
            setIsStreaming(false);
          },
        },
        controller.signal,
      );
    },
    [conversationId, isStreaming, startNewConversation],
  );

  return {
    conversationId,
    messages,
    planState,
    budgetStatus,
    retrievedKnowledge,
    streamingText,
    isThinking,
    isStreaming,
    error,
    selectConversation,
    startNewConversation,
    sendMessage,
    setError,
  };
}
