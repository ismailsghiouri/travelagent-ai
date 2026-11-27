import { formatCostUsd, formatDuration, formatTokens } from "@/lib/format";

interface Props {
  inputTokens: number;
  outputTokens: number;
  /** null when the price is unknown. */
  costUsd: number | null;
  steps: number;
  maxSteps: number | null;
  toolCalls: number;
  durationMs: number | null;
}

function Stat({ label, value, detail }: { label: string; value: string; detail?: string }) {
  return (
    <div className="min-w-0 px-4 py-3">
      <dt className="text-xs text-zinc-500 dark:text-zinc-400">{label}</dt>
      <dd className="mt-0.5 truncate text-lg font-semibold tabular-nums">{value}</dd>
      {detail && (
        <dd className="truncate text-xs tabular-nums text-zinc-500 dark:text-zinc-400">{detail}</dd>
      )}
    </div>
  );
}

export function RunStats(props: Props) {
  const total = props.inputTokens + props.outputTokens;
  return (
    <dl className="grid grid-cols-2 divide-zinc-200 rounded-lg border border-zinc-200 bg-white shadow-sm sm:grid-cols-4 sm:divide-x dark:divide-zinc-800 dark:border-zinc-800 dark:bg-zinc-900">
      <Stat
        label="Tokens"
        value={formatTokens(total)}
        detail={`${formatTokens(props.inputTokens)} entrée · ${formatTokens(props.outputTokens)} sortie`}
      />
      <Stat
        label="Coût estimé"
        value={props.costUsd === null ? "—" : formatCostUsd(props.costUsd)}
        detail="selon le tarif configuré"
      />
      <Stat
        label="Étapes"
        value={props.maxSteps ? `${props.steps} / ${props.maxSteps}` : String(props.steps)}
        detail={`${props.toolCalls} appel${props.toolCalls > 1 ? "s" : ""} d'outil`}
      />
      <Stat
        label="Durée"
        value={props.durationMs === null ? "—" : formatDuration(props.durationMs)}
      />
    </dl>
  );
}
