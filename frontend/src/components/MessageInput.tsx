"use client";

import { useRef, useState } from "react";
import type { KeyboardEvent } from "react";

interface MessageInputProps {
  onSend: (text: string) => void;
  disabled: boolean;
}

export function MessageInput({ onSend, disabled }: MessageInputProps) {
  const [value, setValue] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const handleSend = () => {
    const text = value.trim();
    if (!text || disabled) return;
    onSend(text);
    setValue("");
    if (textareaRef.current) textareaRef.current.style.height = "auto";
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      handleSend();
    }
  };

  const handleInput = () => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  };

  return (
    <div className="flex items-end gap-2 border-t border-neutral-200 bg-white px-4 py-3 sm:px-6">
      <textarea
        ref={textareaRef}
        value={value}
        onChange={(e) => {
          setValue(e.target.value);
          handleInput();
        }}
        onKeyDown={handleKeyDown}
        placeholder="Tell me about the wedding you're planning..."
        rows={1}
        disabled={disabled}
        className="max-h-[200px] flex-1 resize-none rounded-xl border border-neutral-300 px-4 py-3 text-sm focus:border-wedora focus:outline-none focus:ring-1 focus:ring-wedora disabled:bg-neutral-100"
      />
      <button
        type="button"
        onClick={handleSend}
        disabled={disabled || !value.trim()}
        className="shrink-0 rounded-xl bg-wedora px-4 py-3 text-sm font-medium text-white transition hover:bg-wedora-dark disabled:cursor-not-allowed disabled:bg-neutral-300"
      >
        Send
      </button>
    </div>
  );
}
