"use client";

import clsx from "clsx";

import type { ConversationSummary } from "@/lib/types";

interface SidebarProps {
  conversations: ConversationSummary[];
  activeId: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
  onDelete: (id: string) => void;
  open: boolean;
  onClose: () => void;
}

export function Sidebar({ conversations, activeId, onSelect, onNew, onDelete, open, onClose }: SidebarProps) {
  return (
    <>
      {open && <div className="fixed inset-0 z-20 bg-black/40 lg:hidden" onClick={onClose} aria-hidden="true" />}
      <aside
        className={clsx(
          "fixed inset-y-0 left-0 z-30 flex w-72 shrink-0 flex-col border-r border-neutral-200 bg-neutral-50 transition-transform lg:static lg:translate-x-0",
          open ? "translate-x-0" : "-translate-x-full",
        )}
      >
        <div className="flex items-center justify-between px-4 py-4">
          <span className="text-lg font-semibold text-wedora">WEDORA</span>
          <button
            type="button"
            onClick={onClose}
            className="rounded p-1 text-neutral-500 hover:bg-neutral-200 lg:hidden"
            aria-label="Close sidebar"
          >
            ✕
          </button>
        </div>

        <div className="px-3">
          <button
            type="button"
            onClick={onNew}
            className="flex w-full items-center justify-center gap-2 rounded-lg border border-wedora/30 bg-white px-3 py-2 text-sm font-medium text-wedora shadow-sm hover:bg-wedora/5"
          >
            + New conversation
          </button>
        </div>

        <nav className="mt-3 flex-1 space-y-1 overflow-y-auto px-3 pb-4">
          {conversations.length === 0 && (
            <p className="px-2 py-4 text-sm text-neutral-400">No conversations yet.</p>
          )}
          {conversations.map((conversation) => (
            <div
              key={conversation.id}
              className={clsx(
                "group flex items-center justify-between rounded-lg px-3 py-2 text-sm",
                conversation.id === activeId ? "bg-wedora/10 text-wedora" : "text-neutral-700 hover:bg-neutral-200",
              )}
            >
              <button
                type="button"
                onClick={() => onSelect(conversation.id)}
                className="flex-1 truncate text-left"
                title={conversation.title}
              >
                {conversation.title}
              </button>
              <button
                type="button"
                onClick={() => onDelete(conversation.id)}
                className="ml-2 shrink-0 rounded p-1 text-neutral-400 opacity-0 hover:bg-neutral-300 hover:text-neutral-700 group-hover:opacity-100"
                aria-label={`Delete "${conversation.title}"`}
              >
                🗑
              </button>
            </div>
          ))}
        </nav>
      </aside>
    </>
  );
}
