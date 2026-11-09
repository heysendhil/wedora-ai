// Mirrors app/api/schemas.py and the tool result shapes in app/tools/*.py
// (see app/ui/plan_state.py for the tool_name -> plan_state key mapping).

export type MessageRole = "user" | "assistant";

export interface ChatMessage {
  role: MessageRole;
  content: string;
  created_at: string;
}

export interface ConversationSummary {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface ConversationDetail extends ConversationSummary {
  messages: ChatMessage[];
  plan_state: PlanState;
  budget_status: BudgetStatus;
  retrieved_knowledge: string[];
}

export type BudgetStatus = "not_applicable" | "within_budget" | "over_budget";

export interface BudgetAllocation {
  category: string;
  percentage: number;
  amount: number;
}

export interface BudgetPlan {
  total_budget: number;
  allocations: BudgetAllocation[];
}

export interface ScheduledEvent {
  name: string;
  day: number;
  start_time: string;
  end_time: string;
}

export interface SchedulePlan {
  wedding_duration_days: number;
  events: ScheduledEvent[];
}

export interface CateringPlan {
  guest_count: number;
  cost_per_guest: number;
  number_of_meal_events: number;
  cost_per_event: number;
  total_cost: number;
}

export interface ShoppingListItem {
  event: string;
  item: string;
  quantity: number;
}

export interface ShoppingListPlan {
  items: ShoppingListItem[];
  items_by_event: Record<string, ShoppingListItem[]>;
  total_quantity_by_item: Record<string, number>;
}

export interface PlanState {
  budget?: BudgetPlan;
  catering?: CateringPlan;
  schedule?: SchedulePlan;
  shopping_list?: ShoppingListPlan;
  // venues / travel / weather also flow through from the backend but don't
  // have a dedicated card yet — left untyped/unused on purpose.
  [key: string]: unknown;
}

export interface StreamDonePayload {
  message: string;
  plan_state: PlanState;
  budget_status: BudgetStatus;
  node_log: string[];
  retrieved_knowledge: string[];
}
