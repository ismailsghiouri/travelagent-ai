"use client";

import { ArrowUp, Square } from "lucide-react";
import { type FormEvent, type KeyboardEvent, useState } from "react";

import { Spinner } from "@/components/ui";

const MAX_LENGTH = 2000;

const EXAMPLES = [
  "Trouve-moi des hôtels à Paris pour vendredi, compare les prix et prépare un résumé",
  "Quel temps fera-t-il à Lisbonne ce week-end ? Que visiter là-bas ?",
  "Combien font 500 EUR en yens japonais, et quels musées voir à Tokyo ?",
  "Rappelle-moi les hôtels que j'ai enregistrés lors de mes dernières recherches",
] as const;

interface Props {
  initialValue?: string;
  running: boolean;
  onSubmit: (request: string) => void;
  onCancel: () => void;
}

export function RequestForm({ initialValue = "", running, onSubmit, onCancel }: Props) {
  const [value, setValue] = useState(initialValue);
  const trimmed = value.trim();
  const canSubmit = !running && trimmed.length > 0 && trimmed.length <= MAX_LENGTH;

  const submit = (event?: FormEvent) => {
    event?.preventDefault();
    if (canSubmit) onSubmit(trimmed);
  };

  // Enter sends, Shift+Enter inserts a new line.
  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  };

  return (
    <div className="space-y-3">
      <form
        onSubmit={submit}
        className="rounded-lg border border-zinc-300 bg-white shadow-sm transition focus-within:border-sky-500 focus-within:ring-2 focus-within:ring-sky-500/20 dark:border-zinc-700 dark:bg-zinc-900"
      >
        <label htmlFor="request" className="sr-only">
          Votre demande
        </label>
        <textarea
          id="request"
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={onKeyDown}
          rows={3}
          maxLength={MAX_LENGTH}
          disabled={running}
          placeholder="Décrivez votre voyage : destination, dates, budget, ce que vous voulez comparer…"
          className="block w-full resize-none rounded-t-lg bg-transparent px-4 pt-3 text-base placeholder:text-zinc-400 focus:outline-none disabled:opacity-60 sm:text-sm dark:placeholder:text-zinc-500"
        />
        <div className="flex items-center justify-between gap-3 px-3 pb-3 pt-1">
          <span className="text-xs text-zinc-500 dark:text-zinc-400">
            <span className="hidden sm:inline">
              Entrée pour envoyer · Maj+Entrée pour un retour à la ligne ·{" "}
            </span>
            {value.length}/{MAX_LENGTH}
          </span>
          {running ? (
            <button
              type="button"
              onClick={onCancel}
              className="inline-flex items-center gap-2 rounded-md border border-zinc-300 px-3 py-1.5 text-sm font-medium text-zinc-700 transition hover:bg-zinc-100 dark:border-zinc-700 dark:text-zinc-200 dark:hover:bg-zinc-800"
            >
              <Spinner className="h-3.5 w-3.5" />
              Arrêter
              <Square className="h-3 w-3 fill-current" aria-hidden />
            </button>
          ) : (
            <button
              type="submit"
              disabled={!canSubmit}
              className="inline-flex items-center gap-1.5 rounded-md bg-sky-600 px-3 py-1.5 text-sm font-medium text-white transition hover:bg-sky-700 disabled:cursor-not-allowed disabled:opacity-40"
            >
              Lancer l&apos;agent
              <ArrowUp className="h-4 w-4" aria-hidden />
            </button>
          )}
        </div>
      </form>

      <div>
        <p className="mb-2 text-xs font-medium uppercase tracking-wide text-zinc-500 dark:text-zinc-400">
          Exemples
        </p>
        <div className="flex flex-wrap gap-2">
          {EXAMPLES.map((example) => (
            <button
              key={example}
              type="button"
              disabled={running}
              onClick={() => {
                setValue(example);
                onSubmit(example);
              }}
              className="rounded-full border border-zinc-200 bg-white px-3 py-1.5 text-left text-xs text-zinc-700 transition hover:border-sky-400 hover:text-sky-700 disabled:cursor-not-allowed disabled:opacity-50 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300 dark:hover:border-sky-600 dark:hover:text-sky-300"
            >
              {example}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
