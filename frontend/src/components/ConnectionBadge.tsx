import { Radio, RefreshCw, WifiOff } from "lucide-react";
import { useStore } from "@/store/useStore";
import { cn } from "@/lib/utils";

/**
 * Honest 3-state connection indicator:
 *   LIVE    — socket is upgraded to a WebSocket
 *   POLLING — socket is connected but stuck on HTTP long-polling
 *             (happens when Flask-SocketIO / Werkzeug can't upgrade on Windows,
 *             which is harmless: data still flows, just with a 1-2s delay)
 *   OFFLINE — socket is disconnected
 */
export function ConnectionBadge() {
  const connected = useStore((s) => s.connected);
  const transport = useStore((s) => s.transport);

  if (!connected) {
    return (
      <span
        title="The dashboard can't reach the Flask API. Check that `python -m src.api.app` is running on :5000."
        className="flex items-center gap-1 text-xs text-muted-foreground"
      >
        <WifiOff className="h-3 w-3" />
        offline
      </span>
    );
  }

  if (transport === "websocket") {
    return (
      <span
        title="Real-time updates over WebSocket. Changes appear instantly."
        className="flex items-center gap-1 text-xs text-emerald-400"
      >
        <span className="relative inline-flex h-2 w-2">
          <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
          <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-400" />
        </span>
        <Radio className="h-3 w-3" />
        live
      </span>
    );
  }

  return (
    <span
      title="Connected via HTTP long-polling (WebSocket upgrade failed). Data still flows, just with a small delay — common on Windows dev servers."
      className={cn(
        "flex items-center gap-1 text-xs text-amber-400",
      )}
    >
      <RefreshCw className="h-3 w-3 animate-[spin_3s_linear_infinite]" />
      polling
    </span>
  );
}
