"use client";

import { Check, Copy, ExternalLink, Link2 } from "lucide-react";
import { useMemo, useState } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";

import { Card } from "@/components/ui";
import { hostnameOf } from "@/lib/format";

const MARKDOWN_COMPONENTS: Components = {
  // Every link opens in a new tab, so the report stays on screen.
  a: ({ href, children }) => (
    <a href={href} target="_blank" rel="noopener noreferrer">
      {children}
    </a>
  ),
  // Comparison tables scroll horizontally on small screens instead of overflowing.
  table: ({ children }) => (
    <div className="-mx-1 overflow-x-auto px-1">
      <table>{children}</table>
    </div>
  ),
};

/** Only http(s) links are rendered; anything else (javascript:, data:) is dropped. */
function safeUrl(url: string): string {
  return /^https?:\/\//i.test(url) ? url : "";
}

/** Every distinct http(s) URL of the answer, Markdown links and bare URLs alike. */
function extractLinks(markdown: string): string[] {
  const urls = markdown.match(/https?:\/\/[^\s<>()[\]"'`]+/g) ?? [];
  const cleaned = urls.map((url) => url.replace(/[.,;:!?*_]+$/, ""));
  return [...new Set(cleaned)];
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard not available (insecure context): nothing to do.
    }
  };
  return (
    <button
      type="button"
      onClick={copy}
      className="inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-xs text-zinc-600 transition hover:bg-zinc-100 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100"
    >
      {copied ? (
        <Check className="h-3.5 w-3.5" aria-hidden />
      ) : (
        <Copy className="h-3.5 w-3.5" aria-hidden />
      )}
      {copied ? "Copié" : "Copier le Markdown"}
    </button>
  );
}

export function FinalAnswer({ markdown }: { markdown: string }) {
  const links = useMemo(() => extractLinks(markdown), [markdown]);

  return (
    <Card>
      <div className="flex items-center justify-between border-b border-zinc-200 px-4 py-2 dark:border-zinc-800">
        <h2 className="text-sm font-semibold">Réponse de l&apos;agent</h2>
        <CopyButton text={markdown} />
      </div>
      <article className="prose prose-sm prose-zinc max-w-none px-4 py-4 sm:prose-base sm:px-6 dark:prose-invert prose-a:text-sky-700 prose-a:underline-offset-2 prose-th:text-left prose-table:text-sm dark:prose-a:text-sky-400">
        <ReactMarkdown
          remarkPlugins={[remarkGfm]}
          components={MARKDOWN_COMPONENTS}
          urlTransform={safeUrl}
        >
          {markdown}
        </ReactMarkdown>
      </article>
      {links.length > 0 && (
        <div className="border-t border-zinc-200 px-4 py-3 dark:border-zinc-800">
          <h3 className="mb-2 flex items-center gap-1.5 text-xs font-medium uppercase tracking-wide text-zinc-500 dark:text-zinc-400">
            <Link2 className="h-3.5 w-3.5" aria-hidden />
            Liens cités ({links.length})
          </h3>
          <ul className="flex flex-wrap gap-2">
            {links.map((url) => (
              <li key={url} className="min-w-0 max-w-full">
                <a
                  href={url}
                  target="_blank"
                  rel="noopener noreferrer"
                  title={url}
                  className="inline-flex max-w-full items-center gap-1.5 rounded-md border border-zinc-200 px-2 py-1 text-xs text-zinc-700 transition hover:border-sky-400 hover:text-sky-700 dark:border-zinc-700 dark:text-zinc-300 dark:hover:border-sky-600 dark:hover:text-sky-300"
                >
                  <span className="truncate">{hostnameOf(url)}</span>
                  <ExternalLink className="h-3 w-3 shrink-0" aria-hidden />
                </a>
              </li>
            ))}
          </ul>
        </div>
      )}
    </Card>
  );
}
