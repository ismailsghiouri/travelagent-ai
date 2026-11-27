import { Badge } from "@/components/ui";
import type { TaskStatus } from "@/lib/types";

// A task still `running` long after it started was interrupted (client gone, server stopped).
const INTERRUPTED_AFTER_MS = 15 * 60 * 1000;

export function TaskStatusBadge({ status, createdAt }: { status: TaskStatus; createdAt: string }) {
  if (status === "completed") return <Badge tone="success">Terminée</Badge>;
  if (status === "failed") return <Badge tone="danger">Échouée</Badge>;
  const interrupted = Date.now() - new Date(createdAt).getTime() > INTERRUPTED_AFTER_MS;
  return interrupted ? (
    <Badge tone="warning">Interrompue</Badge>
  ) : (
    <Badge tone="info">En cours</Badge>
  );
}
