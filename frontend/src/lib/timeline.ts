import type {
  AgentEvent,
  ErrorEvent,
  FinalAnswerEvent,
  ThoughtEvent,
  ToolCallEvent,
  ToolResultEvent,
  Usage,
} from "@/lib/types";

/** A tool call and, once it has arrived, its result. */
export interface ToolRun {
  call: ToolCallEvent;
  result: ToolResultEvent | null;
}

/** One iteration of the agent loop, as shown in the timeline. */
export interface TimelineStep {
  step: number;
  thought: ThoughtEvent | null;
  tools: ToolRun[];
  finalAnswer: FinalAnswerEvent | null;
  error: ErrorEvent | null;
}

export interface RunSummary {
  steps: TimelineStep[];
  usage: Usage;
  stepCount: number;
  toolCallCount: number;
  finalAnswer: FinalAnswerEvent | null;
  error: ErrorEvent | null;
}

/** Groups the flat event list by step and pairs each tool call with its result. */
export function summarizeRun(events: readonly AgentEvent[]): RunSummary {
  const byStep = new Map<number, TimelineStep>();
  const runsById = new Map<string, ToolRun>();
  const usage: Usage = { input_tokens: 0, output_tokens: 0 };
  let finalAnswer: FinalAnswerEvent | null = null;
  let error: ErrorEvent | null = null;
  let toolCallCount = 0;

  const stepOf = (n: number): TimelineStep => {
    let step = byStep.get(n);
    if (!step) {
      step = { step: n, thought: null, tools: [], finalAnswer: null, error: null };
      byStep.set(n, step);
    }
    return step;
  };

  for (const event of events) {
    const step = stepOf(event.step);
    switch (event.type) {
      case "thought":
        step.thought = event;
        usage.input_tokens += event.usage.input_tokens;
        usage.output_tokens += event.usage.output_tokens;
        break;
      case "tool_call": {
        const run: ToolRun = { call: event, result: null };
        runsById.set(event.tool_call_id, run);
        step.tools.push(run);
        toolCallCount += 1;
        break;
      }
      case "tool_result": {
        const run = runsById.get(event.tool_call_id);
        if (run) run.result = event;
        break;
      }
      case "final_answer":
        step.finalAnswer = event;
        finalAnswer = event;
        usage.input_tokens += event.usage.input_tokens;
        usage.output_tokens += event.usage.output_tokens;
        break;
      case "error":
        step.error = event;
        error = event;
        break;
    }
  }

  const steps = [...byStep.values()].sort((a, b) => a.step - b.step);
  return {
    steps,
    usage,
    stepCount: steps.length,
    toolCallCount,
    finalAnswer,
    error,
  };
}

export function estimateCostUsd(
  usage: Usage,
  pricing: { input_price_per_mtok: number; output_price_per_mtok: number },
): number {
  return (
    (usage.input_tokens * pricing.input_price_per_mtok +
      usage.output_tokens * pricing.output_price_per_mtok) /
    1_000_000
  );
}
