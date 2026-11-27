import { Suspense } from "react";

import { AgentConsole } from "@/components/AgentConsole";

export default function HomePage() {
  // AgentConsole reads ?q= (pre-filled request, e.g. "Relancer" from the history).
  return (
    <Suspense>
      <AgentConsole />
    </Suspense>
  );
}
