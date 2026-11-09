import { BudgetCard } from "@/components/cards/BudgetCard";
import { RecommendationsCard } from "@/components/cards/RecommendationsCard";
import { ScheduleCard } from "@/components/cards/ScheduleCard";
import type { BudgetStatus, PlanState } from "@/lib/types";

interface PlanPanelProps {
  planState: PlanState;
  budgetStatus: BudgetStatus;
  retrievedKnowledge: string[];
}

export function PlanPanel({ planState, budgetStatus, retrievedKnowledge }: PlanPanelProps) {
  const hasAnyContent = Boolean(planState.budget || planState.schedule || retrievedKnowledge.length > 0);

  if (!hasAnyContent) {
    return (
      <aside className="hidden w-full shrink-0 border-neutral-200 bg-neutral-50 p-4 lg:block lg:w-80 lg:border-l">
        <p className="text-sm text-neutral-400">
          Budget, schedule, and recommendation cards will appear here as you chat with Wedora.
        </p>
      </aside>
    );
  }

  return (
    <aside className="w-full shrink-0 space-y-4 overflow-y-auto border-t border-neutral-200 bg-neutral-50 p-4 lg:w-80 lg:border-l lg:border-t-0">
      {planState.budget && <BudgetCard budget={planState.budget} />}
      {planState.schedule && <ScheduleCard schedule={planState.schedule} />}
      <RecommendationsCard budgetStatus={budgetStatus} retrievedKnowledge={retrievedKnowledge} />
    </aside>
  );
}
