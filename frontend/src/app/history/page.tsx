"use client";

import { ChevronLeft, ChevronRight, Clock, Coins, Cpu, RefreshCw } from "lucide-react";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";

import { TaskStatusBadge } from "@/components/TaskStatusBadge";
import { Alert, Card, Spinner } from "@/components/ui";
import { ApiError, listTasks } from "@/lib/api";
import { formatCostUsd, formatDateTime, formatDuration, formatTokens } from "@/lib/format";
import type { TaskList, TaskStatus } from "@/lib/types";

const PAGE_SIZE = 20;

const FILTERS: { value: TaskStatus | undefined; label: string }[] = [
  { value: undefined, label: "Toutes" },
  { value: "completed", label: "Terminées" },
  { value: "failed", label: "Échouées" },
  { value: "running", label: "En cours / interrompues" },
];

type Load =
  { state: "loading" } | { state: "error"; message: string } | { state: "ready"; data: TaskList };

export default function HistoryPage() {
  const [status, setStatus] = useState<TaskStatus | undefined>(undefined);
  const [offset, setOffset] = useState(0);
  const [load, setLoad] = useState<Load>({ state: "loading" });
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setLoad({ state: "loading" });
    listTasks({ limit: PAGE_SIZE, offset, status }, controller.signal)
      .then((data) => setLoad({ state: "ready", data }))
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        setLoad({
          state: "error",
          message:
            error instanceof ApiError ? error.message : "Impossible de charger l'historique.",
        });
      });
    return () => controller.abort();
  }, [status, offset, reloadKey]);

  const selectFilter = useCallback((value: TaskStatus | undefined) => {
    setStatus(value);
    setOffset(0);
  }, []);

  const total = load.state === "ready" ? load.data.total : 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Historique</h1>
          <p className="mt-1 text-sm text-zinc-600 dark:text-zinc-400">
            Toutes les demandes passées à l&apos;agent, de la plus récente à la plus ancienne.
          </p>
        </div>
        <button
          type="button"
          onClick={() => setReloadKey((key) => key + 1)}
          className="inline-flex items-center gap-1.5 rounded-md border border-zinc-300 px-3 py-1.5 text-sm text-zinc-700 transition hover:bg-zinc-100 dark:border-zinc-700 dark:text-zinc-300 dark:hover:bg-zinc-800"
        >
          <RefreshCw className="h-3.5 w-3.5" aria-hidden />
          Actualiser
        </button>
      </div>

      <div className="-mx-4 overflow-x-auto px-4">
        <div
          role="tablist"
          aria-label="Filtrer par statut"
          className="flex w-max gap-1 rounded-lg bg-zinc-100 p-1 dark:bg-zinc-900"
        >
          {FILTERS.map((filter) => (
            <button
              key={filter.label}
              type="button"
              role="tab"
              aria-selected={status === filter.value}
              onClick={() => selectFilter(filter.value)}
              className={`whitespace-nowrap rounded-md px-3 py-1 text-sm transition ${
                status === filter.value
                  ? "bg-white font-medium text-zinc-900 shadow-sm dark:bg-zinc-800 dark:text-zinc-100"
                  : "text-zinc-600 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100"
              }`}
            >
              {filter.label}
            </button>
          ))}
        </div>
      </div>

      {load.state === "loading" && (
        <div className="flex items-center gap-2 text-sm text-zinc-500 dark:text-zinc-400">
          <Spinner /> Chargement…
        </div>
      )}

      {load.state === "error" && <Alert>{load.message}</Alert>}

      {load.state === "ready" && load.data.items.length === 0 && (
        <Card className="px-4 py-10 text-center text-sm text-zinc-500 dark:text-zinc-400">
          Aucune tâche pour l&apos;instant.{" "}
          <Link href="/" className="text-sky-700 hover:underline dark:text-sky-400">
            Lancer une demande
          </Link>
        </Card>
      )}

      {load.state === "ready" && load.data.items.length > 0 && (
        <ul className="space-y-2">
          {load.data.items.map((task) => (
            <li key={task.id}>
              <Link
                href={`/history/${task.id}`}
                className="block rounded-lg border border-zinc-200 bg-white px-4 py-3 shadow-sm transition hover:border-sky-400 dark:border-zinc-800 dark:bg-zinc-900 dark:hover:border-sky-700"
              >
                <div className="flex items-start justify-between gap-3">
                  <p className="line-clamp-2 text-sm font-medium">{task.request}</p>
                  <TaskStatusBadge status={task.status} createdAt={task.created_at} />
                </div>
                <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs tabular-nums text-zinc-500 dark:text-zinc-400">
                  <span>{formatDateTime(task.created_at)}</span>
                  <span className="inline-flex items-center gap-1">
                    <Cpu className="h-3 w-3" aria-hidden />
                    {formatTokens(task.input_tokens + task.output_tokens)} tokens
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <Coins className="h-3 w-3" aria-hidden />
                    {formatCostUsd(task.estimated_cost_usd)}
                  </span>
                  {task.duration_ms !== null && (
                    <span className="inline-flex items-center gap-1">
                      <Clock className="h-3 w-3" aria-hidden />
                      {formatDuration(task.duration_ms)}
                    </span>
                  )}
                  <span className="hidden sm:inline">{task.llm_model}</span>
                </div>
              </Link>
            </li>
          ))}
        </ul>
      )}

      {total > PAGE_SIZE && (
        <nav className="flex items-center justify-between text-sm" aria-label="Pagination">
          <button
            type="button"
            disabled={offset === 0}
            onClick={() => setOffset((value) => Math.max(0, value - PAGE_SIZE))}
            className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-zinc-700 hover:bg-zinc-100 disabled:opacity-40 disabled:hover:bg-transparent dark:text-zinc-300 dark:hover:bg-zinc-800"
          >
            <ChevronLeft className="h-4 w-4" aria-hidden /> Précédent
          </button>
          <span className="tabular-nums text-zinc-500 dark:text-zinc-400">
            {offset + 1}–{Math.min(offset + PAGE_SIZE, total)} sur {total}
          </span>
          <button
            type="button"
            disabled={offset + PAGE_SIZE >= total}
            onClick={() => setOffset((value) => value + PAGE_SIZE)}
            className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-zinc-700 hover:bg-zinc-100 disabled:opacity-40 disabled:hover:bg-transparent dark:text-zinc-300 dark:hover:bg-zinc-800"
          >
            Suivant <ChevronRight className="h-4 w-4" aria-hidden />
          </button>
        </nav>
      )}
    </div>
  );
}
