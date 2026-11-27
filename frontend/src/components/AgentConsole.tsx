"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";

import { FinalAnswer } from "@/components/FinalAnswer";
import { RequestForm } from "@/components/RequestForm";
import { RunStats } from "@/components/RunStats";
import { Timeline } from "@/components/Timeline";
import { Alert, Card } from "@/components/ui";
import { ApiError, runTask } from "@/lib/api";
import { estimateCostUsd, summarizeRun } from "@/lib/timeline";
import type { AgentEvent, TaskStarted } from "@/lib/types";

type RunStatus = "idle" | "running" | "done" | "cancelled" | "failed";

interface RunState {
  status: RunStatus;
  request: string;
  started: TaskStarted | null;
  events: AgentEvent[];
  /** Transport error (server unreachable, 503...), not an agent error event. */
  errorMessage: string | null;
  startedAt: number | null;
  endedAt: number | null;
}

type RunAction =
  | { type: "start"; request: string; at: number }
  | { type: "started"; started: TaskStarted }
  | { type: "event"; event: AgentEvent }
  | { type: "end"; status: Exclude<RunStatus, "idle" | "running">; at: number; message?: string };

const INITIAL_STATE: RunState = {
  status: "idle",
  request: "",
  started: null,
  events: [],
  errorMessage: null,
  startedAt: null,
  endedAt: null,
};

function reducer(state: RunState, action: RunAction): RunState {
  switch (action.type) {
    case "start":
      return { ...INITIAL_STATE, status: "running", request: action.request, startedAt: action.at };
    case "started":
      return { ...state, started: action.started };
    case "event":
      return { ...state, events: [...state.events, action.event] };
    case "end":
      if (state.status !== "running") return state;
      return {
        ...state,
        status: action.status,
        endedAt: action.at,
        errorMessage: action.message ?? null,
      };
  }
}

/** Current time, refreshed every 250 ms while `active`, for the live duration. */
function useNow(active: boolean): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    setNow(Date.now());
    const id = setInterval(() => setNow(Date.now()), 250);
    return () => clearInterval(id);
  }, [active]);
  return now;
}

export function AgentConsole() {
  const searchParams = useSearchParams();
  const initialRequest = searchParams.get("q") ?? "";
  const [state, dispatch] = useReducer(reducer, INITIAL_STATE);
  const abortRef = useRef<AbortController | null>(null);
  const running = state.status === "running";
  const now = useNow(running);

  // Leaving the page closes the stream, which cancels the run on the server.
  useEffect(() => () => abortRef.current?.abort(), []);

  const start = useCallback(async (request: string) => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    dispatch({ type: "start", request, at: Date.now() });
    try {
      await runTask(
        request,
        {
          onStarted: (started) => dispatch({ type: "started", started }),
          onEvent: (event) => dispatch({ type: "event", event }),
        },
        controller.signal,
      );
      dispatch({ type: "end", status: "done", at: Date.now() });
    } catch (error) {
      if (controller.signal.aborted) {
        dispatch({ type: "end", status: "cancelled", at: Date.now() });
      } else {
        const message =
          error instanceof ApiError
            ? error.message
            : "La connexion avec le serveur a été interrompue.";
        dispatch({ type: "end", status: "failed", at: Date.now(), message });
      }
    }
  }, []);

  const cancel = useCallback(() => abortRef.current?.abort(), []);

  const summary = useMemo(() => summarizeRun(state.events), [state.events]);
  const finished = summary.finalAnswer !== null || summary.error !== null;
  const durationMs = state.startedAt === null ? null : (state.endedAt ?? now) - state.startedAt;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Où partez-vous ?</h1>
        <p className="mt-1 text-sm text-zinc-600 dark:text-zinc-400">
          L&apos;agent cherche, compare et résume pour vous : hôtels, météo, devises, lieux à
          visiter.
        </p>
      </div>

      <RequestForm
        key={initialRequest}
        initialValue={initialRequest}
        running={running}
        onSubmit={start}
        onCancel={cancel}
      />

      {state.errorMessage && <Alert>{state.errorMessage}</Alert>}

      {(running || state.started !== null) && (
        <>
          <RunStats
            inputTokens={summary.usage.input_tokens}
            outputTokens={summary.usage.output_tokens}
            costUsd={state.started ? estimateCostUsd(summary.usage, state.started) : null}
            steps={summary.stepCount}
            maxSteps={state.started?.max_steps ?? null}
            toolCalls={summary.toolCallCount}
            durationMs={durationMs}
          />

          {(state.events.length > 0 || running) && (
            <Card className="p-4">
              <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
                <h2 className="text-sm font-semibold">Raisonnement de l&apos;agent</h2>
                {state.started?.task_id && !running && (
                  <Link
                    href={`/history/${state.started.task_id}`}
                    className="text-xs text-sky-700 hover:underline dark:text-sky-400"
                  >
                    Voir dans l&apos;historique
                  </Link>
                )}
              </div>
              <p className="mb-4 rounded-md bg-zinc-50 px-3 py-2 text-sm text-zinc-700 dark:bg-zinc-950 dark:text-zinc-300">
                « {state.request} »
              </p>
              <Timeline
                steps={summary.steps}
                running={running}
                interrupted={!running && !finished && state.status !== "failed"}
              />
            </Card>
          )}

          {summary.finalAnswer && <FinalAnswer markdown={summary.finalAnswer.text} />}
          {state.started && state.started.task_id === null && (
            <p className="text-xs text-zinc-500 dark:text-zinc-400">
              Base de données indisponible : cette tâche ne sera pas enregistrée dans
              l&apos;historique.
            </p>
          )}
        </>
      )}
    </div>
  );
}
