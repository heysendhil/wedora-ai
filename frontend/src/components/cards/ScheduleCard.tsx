import type { SchedulePlan, ScheduledEvent } from "@/lib/types";

function formatTime(time: string): string {
  const [hours, minutes] = time.split(":");
  const h = parseInt(hours, 10);
  const period = h >= 12 ? "PM" : "AM";
  const displayHour = h % 12 === 0 ? 12 : h % 12;
  return `${displayHour}:${minutes} ${period}`;
}

function groupByDay(events: ScheduledEvent[]): Map<number, ScheduledEvent[]> {
  const groups = new Map<number, ScheduledEvent[]>();
  for (const event of events) {
    const dayEvents = groups.get(event.day) ?? [];
    dayEvents.push(event);
    groups.set(event.day, dayEvents);
  }
  return groups;
}

export function ScheduleCard({ schedule }: { schedule: SchedulePlan }) {
  const grouped = groupByDay(schedule.events);
  const days = Array.from(grouped.keys()).sort((a, b) => a - b);

  return (
    <div className="rounded-xl border border-neutral-200 bg-white p-4 shadow-sm">
      <h3 className="text-sm font-semibold text-neutral-800">📅 Schedule</h3>
      <div className="mt-3 space-y-3">
        {days.map((day) => (
          <div key={day}>
            <p className="text-xs font-medium uppercase tracking-wide text-neutral-400">Day {day}</p>
            <ul className="mt-1 space-y-1.5">
              {grouped.get(day)!.map((event) => (
                <li key={event.name} className="flex items-start gap-2 text-xs text-neutral-700">
                  <span className="shrink-0 rounded bg-wedora/10 px-1.5 py-0.5 font-mono text-[11px] text-wedora">
                    {formatTime(event.start_time)}–{formatTime(event.end_time)}
                  </span>
                  <span>{event.name}</span>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
    </div>
  );
}
