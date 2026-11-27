// Types of the backend API, mirrored from backend/app/schemas.py and backend/app/agent/events.py.

export type JsonValue =
  string | number | boolean | null | JsonValue[] | { [key: string]: JsonValue };
export type JsonObject = { [key: string]: JsonValue };

export interface Usage {
  input_tokens: number;
  output_tokens: number;
}

interface EventBase {
  /** Loop iteration (1-based): one step = one LLM call + the tools it asked for. */
  step: number;
  /** ISO 8601 datetime. */
  at: string;
}

export interface ThoughtEvent extends EventBase {
  type: "thought";
  text: string | null;
  usage: Usage;
  latency_ms: number;
}

export interface ToolCallEvent extends EventBase {
  type: "tool_call";
  tool_call_id: string;
  name: string;
  arguments: JsonObject;
}

export interface ToolResultEvent extends EventBase {
  type: "tool_result";
  tool_call_id: string;
  name: string;
  ok: boolean;
  content: string;
  duration_ms: number;
  cached: boolean;
}

export interface FinalAnswerEvent extends EventBase {
  type: "final_answer";
  text: string;
  usage: Usage;
  latency_ms: number;
}

export type ErrorCode = "max_steps" | "token_budget" | "loop_detected" | "llm_error";

export interface ErrorEvent extends EventBase {
  type: "error";
  code: ErrorCode;
  message: string;
}

export type AgentEvent =
  ThoughtEvent | ToolCallEvent | ToolResultEvent | FinalAnswerEvent | ErrorEvent;

export type AgentEventType = AgentEvent["type"];

export const AGENT_EVENT_TYPES: readonly AgentEventType[] = [
  "thought",
  "tool_call",
  "tool_result",
  "final_answer",
  "error",
];

/** First event of the POST /tasks stream. */
export interface TaskStarted {
  /** null when the database is unavailable: the run is not recorded. */
  task_id: string | null;
  max_steps: number;
  max_tokens: number;
  input_price_per_mtok: number;
  output_price_per_mtok: number;
}

export type TaskStatus = "running" | "completed" | "failed";

export interface TaskSummary {
  id: string;
  request: string;
  status: TaskStatus;
  error_code: string | null;
  llm_provider: string;
  llm_model: string;
  input_tokens: number;
  output_tokens: number;
  estimated_cost_usd: number;
  duration_ms: number | null;
  created_at: string;
  finished_at: string | null;
}

export interface TaskList {
  items: TaskSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface TaskDetail extends TaskSummary {
  final_answer: string | null;
  error_message: string | null;
  steps: AgentEvent[];
}
