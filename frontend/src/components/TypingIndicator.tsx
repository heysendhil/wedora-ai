export function TypingIndicator() {
  return (
    <div className="flex items-center gap-1 rounded-2xl bg-neutral-100 px-4 py-3 w-fit" aria-label="Wedora is thinking">
      {[0, 1, 2].map((i) => (
        <span
          key={i}
          className="h-2 w-2 animate-bounce rounded-full bg-neutral-400"
          style={{ animationDelay: `${i * 0.15}s` }}
        />
      ))}
    </div>
  );
}
