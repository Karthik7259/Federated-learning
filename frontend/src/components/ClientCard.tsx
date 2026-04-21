import { useQuery } from "@tanstack/react-query";
import { Activity, Loader2, Wifi, WifiOff } from "lucide-react";
import { getMetrics } from "@/lib/api";
import { Badge } from "@/components/ui/badge";
import {
  Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle,
} from "@/components/ui/sheet";
import {
  Table, TableBody, TableCell, TableHead, TableHeader, TableRow,
} from "@/components/ui/table";
import { cn } from "@/lib/utils";
import { isHashId, shortId } from "@/lib/friendlyName";

interface Props {
  clientId: string | null;
  onOpenChange: (open: boolean) => void;
}

function statusVariant(s?: string): "default" | "secondary" | "warning" | "critical" {
  if (s === "training") return "warning";
  if (s === "online") return "default";
  return "secondary";
}

function statusLabel(s?: string): string {
  switch (s) {
    case "training": return "Training";
    case "online":   return "Online";
    case "offline":  return "Offline";
    default:         return s ?? "Unknown";
  }
}

function StatusIcon({ status, className }: { status?: string; className?: string }) {
  if (status === "training") return <Loader2 className={cn("h-3.5 w-3.5 animate-spin", className)} />;
  if (status === "online")   return <Activity  className={cn("h-3.5 w-3.5", className)} />;
  if (status === "offline")  return <WifiOff   className={cn("h-3.5 w-3.5", className)} />;
  return <Wifi className={cn("h-3.5 w-3.5", className)} />;
}

export function ClientSheet({ clientId, onOpenChange }: Props) {
  const open = !!clientId;
  const metricsQ = useQuery({
    queryKey: ["client-metrics", clientId],
    queryFn: () => getMetrics({ client_id: clientId! }),
    enabled: open,
  });
  const displayId =
    clientId && isHashId(clientId) ? shortId(clientId) : clientId ?? "";

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent>
        <SheetHeader>
          <SheetTitle className="font-mono">{displayId}</SheetTitle>
          <SheetDescription>
            Training loss, privacy budget (ε), and reconstruction error reported
            by this client at the end of each round.
          </SheetDescription>
        </SheetHeader>
        <div className="mt-4">
          {metricsQ.isLoading && <p className="text-sm text-muted-foreground">Loading…</p>}
          {metricsQ.data && metricsQ.data.length === 0 && (
            <p className="text-sm text-muted-foreground">
              No metrics yet. They appear after this client completes its first round.
            </p>
          )}
          {metricsQ.data && metricsQ.data.length > 0 && (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Round</TableHead>
                  <TableHead>Loss</TableHead>
                  <TableHead title="Cumulative privacy budget spent (lower = more private)">ε</TableHead>
                  <TableHead title="Mean squared reconstruction error on the validation split">MSE</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {metricsQ.data.map((m) => (
                  <TableRow key={`${m.round_number}-${m.client_id}`}>
                    <TableCell>{m.round_number}</TableCell>
                    <TableCell>{m.loss?.toFixed(4) ?? "—"}</TableCell>
                    <TableCell>{m.epsilon?.toFixed(2) ?? "—"}</TableCell>
                    <TableCell>{m.mse?.toFixed(4) ?? "—"}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </div>
      </SheetContent>
    </Sheet>
  );
}

/** Small card used on the Clients page grid. */
export function ClientTile({
  client,
}: {
  client: { client_id: string; status?: string; last_seen?: number | null };
}) {
  const displayId = isHashId(client.client_id) ? shortId(client.client_id) : client.client_id;
  const lastSeenStr = client.last_seen
    ? new Date(client.last_seen * 1000).toLocaleTimeString()
    : null;

  return (
    <div className="rounded-lg border bg-card p-4 transition-colors hover:border-primary/60">
      <div className="flex items-center justify-between gap-2">
        <span className="truncate font-mono text-sm font-medium">{displayId}</span>
        <Badge variant={statusVariant(client.status)} className="flex items-center gap-1">
          <StatusIcon status={client.status} />
          {statusLabel(client.status)}
        </Badge>
      </div>
      <p className="mt-2 text-xs text-muted-foreground">
        {lastSeenStr ? <>last seen {lastSeenStr}</> : <>not yet reported</>}
      </p>
    </div>
  );
}
