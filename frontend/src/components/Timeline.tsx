"use client";

import { AlertTriangle, Brain, CheckCircle2, ChevronRight, Sparkles, XCircle } from "lucide-react";
import type { ReactNode } from "react";

import { Badge, Spinner } from "@/components/ui";
import { formatDuration, formatTokens, prettyJson } from "@/lib/format";
import type { TimelineStep, ToolRun } from "@/lib/timeline";
import { toolInfo } from "@/lib/tools";
import type { JsonValue } from "@/lib/types";

/** One dot + content row of the vertical timeline. */
function Item({
  icon,
  tone = "neutral",
  children,
}: {
  icon: ReactNode;
  tone?: "neutral" | "accent" | "success" | "danger";
  children: ReactNode;
}) {
  const tones = {
    neutral: "bg-zinc-100 text-zinc-600 dark:bg-zinc-800 dark:text-zinc-300",
    accent: "bg-sky-100 text-sky-700 dark:bg-sky-950 dark:text-sky-300",
    success: "bg-emerald-100 text-emerald-700 dark:bg-emerald-950 dark:text-emerald-300",
    danger: "bg-red-100 text-red-700 dark:bg-red-950 dark:text-red-300",
  } as const;
  return (
    <li className="group relative pb-5 pl-10 last:pb-0">
      <span
        aria-hidden
        className="absolute bottom-0 left-[13px] top-7 w-px bg-zinc-200 dark:bg-zinc-800 group-last:hidden"
      />
      <span
        className={`absolute left-0 top-0 flex h-7 w-7 items-center justify-center rounded-full ring-4 ring-zinc-50 dark:ring-zinc-950 ${tones[tone]}`}
      >
        {icon}
      </span>
      <div className="min-w-0 pt-0.5">{children}</div>
    </li>
  );
}

function argumentText(value: JsonValue): string {
  return typeof value === "string" ? value : JSON.stringify(value);
}

function ToolCard({ run, running }: { run: ToolRun; running: boolean }) {
  const { call, result } = run;
  const { label, icon: Icon } = toolInfo(call.name);
  const args = Object.entries(call.arguments);

  return (
    <div className="overflow-hidden rounded-lg border border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-900">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1 px-3 py-2">
        <Icon className="h-4 w-4 shrink-0 text-zinc-500 dark:text-zinc-400" aria-hidden />
        <span className="text-sm font-medium">{label}</span>
        <code className="text-xs text-zinc-500 dark:text-zinc-400">{call.name}</code>
        <span className="ml-auto flex items-center gap-1.5">
          {result === null ? (
            running ? (
              <Badge tone="info">
                <Spinner className="h-3 w-3" /> en cours
              </Badge>
            ) : (
              <Badge>sans résultat</Badge>
            )
          ) : (
            <>
              {result.cached && <Badge tone="info">cache</Badge>}
              <Badge tone={result.ok ? "success" : "danger"}>{result.ok ? "OK" : "erreur"}</Badge>
              <span className="text-xs tabular-nums text-zinc-500 dark:text-zinc-400">
                {formatDuration(result.duration_ms)}
              </span>
            </>
          )}
        </span>
      </div>

      {args.length > 0 && (
        <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-0.5 border-t border-zinc-100 px-3 py-2 font-mono text-xs dark:border-zinc-800">
          {args.map(([key, value]) => (
            <div key={key} className="contents">
              <dt className="text-zinc-500 dark:text-zinc-400">{key}</dt>
              <dd className="break-words text-zinc-800 dark:text-zinc-200">
                {argumentText(value)}
              </dd>
            </div>
          ))}
        </dl>
      )}

      {result !== null && (
        <details className="group border-t border-zinc-100 dark:border-zinc-800">
          <summary className="flex cursor-pointer list-none items-center gap-1 px-3 py-1.5 text-xs text-zinc-600 hover:bg-zinc-50 dark:text-zinc-400 dark:hover:bg-zinc-800/50 [&::-webkit-details-marker]:hidden">
            <ChevronRight className="h-3.5 w-3.5 transition group-open:rotate-90" aria-hidden />
            {result.ok ? "Voir le résultat" : "Voir l'erreur"}
            <span className="ml-auto tabular-nums">{result.content.length} car.</span>
          </summary>
          <pre className="max-h-80 overflow-auto whitespace-pre-wrap break-words bg-zinc-50 px-3 py-2 font-mono text-xs leading-relaxed text-zinc-800 dark:bg-zinc-950 dark:text-zinc-300">
            {prettyJson(result.content)}
          </pre>
        </details>
      )}
    </div>
  );
}

function StepItems({ step, running }: { step: TimelineStep; running: boolean }) {
  const items: ReactNode[] = [];

  if (step.thought || step.tools.length > 0) {
    items.push(
      <Item key="thought" icon={<Brain className="h-3.5 w-3.5" />}>
        <div className="flex flex-wrap items-baseline gap-x-2 text-xs text-zinc-500 dark:text-zinc-400">
          <span className="font-medium text-zinc-700 dark:text-zinc-200">Étape {step.step}</span>
          {step.thought && (
            <span>
              réflexion · {formatDuration(step.thought.latency_ms)} ·{" "}
              {formatTokens(step.thought.usage.input_tokens + step.thought.usage.output_tokens)}{" "}
              tokens
            </span>
          )}
        </div>
        {step.thought?.text && (
          <p className="mt-1 whitespace-pre-wrap text-sm text-zinc-700 dark:text-zinc-300">
            {step.thought.text}
          </p>
        )}
        {step.tools.length > 0 && (
          <div className="mt-2 space-y-2">
            {step.tools.map((run) => (
              <ToolCard key={run.call.tool_call_id} run={run} running={running} />
            ))}
          </div>
        )}
      </Item>,
    );
  }

  if (step.finalAnswer) {
    items.push(
      <Item key="final" tone="success" icon={<CheckCircle2 className="h-3.5 w-3.5" />}>
        <p className="text-sm font-medium">Réponse finale rédigée</p>
        <p className="text-xs text-zinc-500 dark:text-zinc-400">
          Étape {step.step} · {formatDuration(step.finalAnswer.latency_ms)} ·{" "}
          {formatTokens(step.finalAnswer.usage.input_tokens + step.finalAnswer.usage.output_tokens)}{" "}
          tokens
        </p>
      </Item>,
    );
  }

  if (step.error) {
    items.push(
      <Item key="error" tone="danger" icon={<XCircle className="h-3.5 w-3.5" />}>
        <p className="text-sm font-medium text-red-700 dark:text-red-300">Arrêt de l&apos;agent</p>
        <p className="text-sm text-zinc-700 dark:text-zinc-300">{step.error.message}</p>
      </Item>,
    );
  }

  return <>{items}</>;
}

interface Props {
  steps: TimelineStep[];
  running: boolean;
  /** The run ended without a final answer or an error (cancelled, interrupted). */
  interrupted?: boolean;
}

export function Timeline({ steps, running, interrupted = false }: Props) {
  return (
    <ol aria-live="polite" className="text-sm">
      {steps.map((step) => (
        <StepItems key={step.step} step={step} running={running} />
      ))}
      {running && (
        <Item tone="accent" icon={<Sparkles className="h-3.5 w-3.5" />}>
          <p className="flex items-center gap-2 text-sm text-zinc-600 dark:text-zinc-300">
            <Spinner className="h-3.5 w-3.5" />
            L&apos;agent réfléchit…
          </p>
        </Item>
      )}
      {interrupted && (
        <Item icon={<AlertTriangle className="h-3.5 w-3.5" />}>
          <p className="text-sm text-zinc-600 dark:text-zinc-300">Exécution interrompue.</p>
        </Item>
      )}
    </ol>
  );
}
