import clsx from "clsx";

import type { BudgetStatus } from "@/lib/types";

const STATUS_COPY: Record<BudgetStatus, { label: string; tone: string } | null> = {
  not_applicable: null,
  within_budget: { label: "Within budget", tone: "bg-green-100 text-green-800" },
  over_budget: { label: "Over budget", tone: "bg-amber-100 text-amber-800" },
};

interface RecommendationsCardProps {
  budgetStatus: BudgetStatus;
  retrievedKnowledge: string[];
}

export function RecommendationsCard({ budgetStatus, retrievedKnowledge }: RecommendationsCardProps) {
  const status = STATUS_COPY[budgetStatus];

  return (
    <div className="rounded-xl border border-neutral-200 bg-white p-4 shadow-sm">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold text-neutral-800">✨ Recommendations</h3>
        {status && (
          <span className={clsx("rounded-full px-2 py-0.5 text-[11px] font-medium", status.tone)}>
            {status.label}
          </span>
        )}
      </div>
      {retrievedKnowledge.length > 0 ? (
        <details className="mt-3 text-xs text-neutral-600" open>
          <summary className="cursor-pointer font-medium text-neutral-700">Based on</summary>
          <ul className="mt-2 space-y-2">
            {retrievedKnowledge.map((item, i) => (
              <li key={i} className="line-clamp-3 rounded bg-neutral-50 p-2">
                {item}
              </li>
            ))}
          </ul>
        </details>
      ) : (
        <p className="mt-3 text-xs text-neutral-400">
          Recommendations and cited sources will appear here once Wedora looks something up for you.
        </p>
      )}
    </div>
  );
}
