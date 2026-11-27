"use client";

import { ArrowLeft, RotateCcw } from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useMemo, useState } from "react";

import { FinalAnswer } from "@/components/FinalAnswer";
import { RunStats } from "@/components/RunStats";
import { TaskStatusBadge } from "@/components/TaskStatusBadge";
import { Timeline } from "@/components/Timeline";
import { Alert, Card, Spinner } from "@/components/ui";
import { ApiError, getTask } from "@/lib/api";
import { formatDateTime } from "@/lib/format";
import { summarizeRun } from "@/lib/timeline";
import type { TaskDetail } from "@/lib/types";

type Load =
  { state: "loading" } | { state: "error"; message: string } | { state: "ready"; task: TaskDetail };

export default function TaskPage() {
  const params = useParams<{ id: string }>();
  const id = params.id;
  const [load, setLoad] = useState<Load>({ state: "loading" });

  useEffect(() => {
    const controller = new AbortController();
    setLoad({ state: "loading" });
    getTask(id, controller.signal)
      .then((task) => setLoad({ state: "ready", task }))
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        let message = "Impossible de charger la tâche.";
        if (error instanceof ApiError)
          message = error.status === 422 ? "Tâche introuvable." : error.message;
        setLoad({ state: "error", message });
      });
    return () => controller.abort();
  }, [id]);

  const task = load.state === "ready" ? load.task : null;
  const summary = useMemo(() => summarizeRun(task?.steps ?? []), [task]);

  return (
    <div className="space-y-6">
      <Link
        href="/history"
        className="inline-flex items-center gap-1 text-sm text-zinc-600 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100"
      >
        <ArrowLeft className="h-4 w-4" aria-hidden /> Historique
      </Link>

      {load.state === "loading" && (
        <div className="flex items-center gap-2 text-sm text-zinc-500 dark:text-zinc-400">
          <Spinner /> Chargement…
        </div>
      )}

      {load.state === "error" && <Alert>{load.message}</Alert>}

      {task && (
        <>
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-500 dark:text-zinc-400">
              <TaskStatusBadge status={task.status} createdAt={task.created_at} />
              <span>{formatDateTime(task.created_at)}</span>
              <span>·</span>
              <span>
                {task.llm_provider} / {task.llm_model}
              </span>
            </div>
            <h1 className="text-xl font-semibold tracking-tight">{task.request}</h1>
            <Link
              href={`/?q=${encodeURIComponent(task.request)}`}
              className="inline-flex items-center gap-1.5 text-sm text-sky-700 hover:underline dark:text-sky-400"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden />
              Reprendre cette demande
            </Link>
          </div>

          <RunStats
            inputTokens={task.input_tokens}
            outputTokens={task.output_tokens}
            costUsd={task.estimated_cost_usd}
            steps={summary.stepCount}
            maxSteps={null}
            toolCalls={summary.toolCallCount}
            durationMs={task.duration_ms}
          />

          {task.error_message && !summary.error && <Alert>{task.error_message}</Alert>}

          {task.steps.length > 0 && (
            <Card className="p-4">
              <h2 className="mb-4 text-sm font-semibold">Raisonnement de l&apos;agent</h2>
              <Timeline
                steps={summary.steps}
                running={false}
                interrupted={task.status === "running"}
              />
            </Card>
          )}

          {task.final_answer && <FinalAnswer markdown={task.final_answer} />}
        </>
      )}
    </div>
  );
}
