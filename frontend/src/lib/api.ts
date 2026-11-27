import {
  AGENT_EVENT_TYPES,
  type AgentEvent,
  type AgentEventType,
  type TaskDetail,
  type TaskList,
  type TaskStarted,
  type TaskStatus,
} from "@/lib/types";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(
  /\/+$/,
  "",
);

/** An error whose message can be shown to the user as is (French). */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number | null = null,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** The `detail` of a FastAPI error body, or a generic message. */
async function errorFromResponse(response: Response): Promise<ApiError> {
  let message = `Le serveur a répondu avec une erreur (${response.status}).`;
  try {
    const body: unknown = await response.json();
    if (isRecord(body)) {
      if (typeof body.detail === "string") {
        message = body.detail;
      } else if (response.status === 422) {
        message = "La demande est invalide (entre 1 et 2000 caractères).";
      }
    }
  } catch {
    // Not JSON: keep the generic message.
  }
  return new ApiError(message, response.status);
}

async function request(path: string, init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, init);
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError("Impossible de joindre le serveur. Vérifiez que le backend est lancé.");
  }
  if (!response.ok) throw await errorFromResponse(response);
  return response;
}

async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await request(path, { signal, headers: { Accept: "application/json" } });
  return (await response.json()) as T;
}

export function listTasks(
  params: { limit: number; offset: number; status?: TaskStatus },
  signal?: AbortSignal,
): Promise<TaskList> {
  const query = new URLSearchParams({ limit: String(params.limit), offset: String(params.offset) });
  if (params.status) query.set("status", params.status);
  return getJson<TaskList>(`/tasks?${query.toString()}`, signal);
}

export function getTask(id: string, signal?: AbortSignal): Promise<TaskDetail> {
  return getJson<TaskDetail>(`/tasks/${encodeURIComponent(id)}`, signal);
}

interface SseMessage {
  event: string;
  data: string;
}

/** Parses one Server-Sent Events message (the lines between two blank lines). */
function parseSseMessage(block: string): SseMessage | null {
  let event = "message";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    if (line === "" || line.startsWith(":")) continue;
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") event = value;
    else if (field === "data") data.push(value);
  }
  return data.length > 0 ? { event, data: data.join("\n") } : null;
}

/** Reads a text/event-stream body, yielding each message as soon as it is complete. */
async function* readSse(body: ReadableStream<Uint8Array>): AsyncGenerator<SseMessage> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n?/g, "\n");
      let end = buffer.indexOf("\n\n");
      while (end !== -1) {
        const message = parseSseMessage(buffer.slice(0, end));
        buffer = buffer.slice(end + 2);
        if (message) yield message;
        end = buffer.indexOf("\n\n");
      }
    }
    const last = parseSseMessage(buffer);
    if (last) yield last;
  } finally {
    reader.releaseLock();
  }
}

function isAgentEventType(name: string): name is AgentEventType {
  return (AGENT_EVENT_TYPES as readonly string[]).includes(name);
}

export interface RunHandlers {
  onStarted: (started: TaskStarted) => void;
  onEvent: (event: AgentEvent) => void;
}

/**
 * Starts the agent on `text` (POST /tasks) and calls the handlers as the stream arrives.
 * EventSource only supports GET, hence fetch + a small SSE parser.
 * Aborting `signal` closes the stream, which cancels the run on the server.
 */
export async function runTask(
  text: string,
  handlers: RunHandlers,
  signal: AbortSignal,
): Promise<void> {
  const response = await request("/tasks", {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ request: text }),
    signal,
  });
  if (!response.body) throw new ApiError("Le serveur n'a renvoyé aucun flux.");

  for await (const message of readSse(response.body)) {
    const data: unknown = JSON.parse(message.data);
    if (!isRecord(data)) continue;
    if (message.event === "task") {
      handlers.onStarted(data as unknown as TaskStarted);
    } else if (isAgentEventType(message.event) && data.type === message.event) {
      handlers.onEvent(data as unknown as AgentEvent);
    }
  }
}
