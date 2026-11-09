"use client";

import { useCallback, useState } from "react";

import { ChatWindow } from "@/components/ChatWindow";
import { ErrorBanner } from "@/components/ErrorBanner";
import { MessageInput } from "@/components/MessageInput";
import { PlanPanel } from "@/components/PlanPanel";
import { Sidebar } from "@/components/Sidebar";
import { useChat } from "@/hooks/useChat";
import { useConversations } from "@/hooks/useConversations";

export default function Home() {
  const { conversations, error: conversationsError, refresh, remove } = useConversations();
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const {
    conversationId,
    messages,
    planState,
    budgetStatus,
    retrievedKnowledge,
    streamingText,
    isThinking,
    isStreaming,
    error: chatError,
    selectConversation,
    startNewConversation,
    sendMessage,
    setError: setChatError,
  } = useChat({
    onConversationCreated: () => refresh(),
    onExchangeComplete: () => refresh(),
  });

  const handleNew = useCallback(async () => {
    await startNewConversation();
    setSidebarOpen(false);
  }, [startNewConversation]);

  const handleSelect = useCallback(
    (id: string) => {
      selectConversation(id);
      setSidebarOpen(false);
    },
    [selectConversation],
  );

  const handleDelete = useCallback(
    async (id: string) => {
      await remove(id);
      if (id === conversationId) selectConversation(null);
    },
    [remove, conversationId, selectConversation],
  );

  return (
    <div className="flex h-screen overflow-hidden">
      <Sidebar
        conversations={conversations}
        activeId={conversationId}
        onSelect={handleSelect}
        onNew={handleNew}
        onDelete={handleDelete}
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      <div className="flex min-w-0 flex-1 flex-col lg:flex-row">
        <div className="flex min-w-0 flex-1 flex-col">
          <header className="flex items-center gap-3 border-b border-neutral-200 px-4 py-3 lg:hidden">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              className="rounded p-1 text-neutral-600 hover:bg-neutral-100"
              aria-label="Open sidebar"
            >
              ☰
            </button>
            <span className="text-sm font-semibold text-wedora">WEDORA</span>
          </header>

          {(conversationsError || chatError) && (
            <ErrorBanner message={chatError ?? conversationsError ?? ""} onDismiss={() => setChatError(null)} />
          )}

          <ChatWindow
            messages={messages}
            streamingText={streamingText}
            isThinking={isThinking}
            isStreaming={isStreaming}
            onSuggestionClick={sendMessage}
          />

          <MessageInput onSend={sendMessage} disabled={isStreaming} />
        </div>

        <PlanPanel planState={planState} budgetStatus={budgetStatus} retrievedKnowledge={retrievedKnowledge} />
      </div>
    </div>
  );
}
