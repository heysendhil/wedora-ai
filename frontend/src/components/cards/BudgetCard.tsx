import type { BudgetPlan } from "@/lib/types";

const currency = new Intl.NumberFormat("en-IN", {
  style: "currency",
  currency: "INR",
  maximumFractionDigits: 0,
});

export function BudgetCard({ budget }: { budget: BudgetPlan }) {
  const sorted = [...budget.allocations].sort((a, b) => b.amount - a.amount);

  return (
    <div className="rounded-xl border border-neutral-200 bg-white p-4 shadow-sm">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold text-neutral-800">💰 Budget breakdown</h3>
        <span className="text-sm font-semibold text-wedora">{currency.format(budget.total_budget)}</span>
      </div>
      <ul className="mt-3 space-y-2">
        {sorted.map((allocation) => (
          <li key={allocation.category}>
            <div className="flex items-center justify-between text-xs text-neutral-600">
              <span className="capitalize">{allocation.category}</span>
              <span>
                {currency.format(allocation.amount)} · {allocation.percentage.toFixed(0)}%
              </span>
            </div>
            <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-neutral-100">
              <div
                className="h-full rounded-full bg-wedora"
                style={{ width: `${Math.min(allocation.percentage, 100)}%` }}
              />
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}
