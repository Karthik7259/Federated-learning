import { useMemo, useState } from "react";
import { Info } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import {
  Card, CardContent, CardDescription, CardHeader, CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { SelectNative } from "@/components/ui/select-native";
import {
  Table, TableBody, TableCell, TableHead, TableHeader, TableRow,
} from "@/components/ui/table";
import type { AlertRow } from "@/lib/api";
import { isHashId, resolveFriendly, shortId } from "@/lib/friendlyName";
import { useStore } from "@/store/useStore";

interface Props {
  alerts: AlertRow[];
  knownClients?: string[];
}

function severityVariant(s: string): "critical" | "warning" | "secondary" {
  const x = s.toLowerCase();
  if (x === "critical" || x === "high") return "critical";
  if (x === "medium") return "warning";
  return "secondary";
}

export function AlertsFeed({ alerts, knownClients = [] }: Props) {
  const [typeFilter, setTypeFilter] = useState("");
  const [clientFilter, setClientFilter] = useState("");
  const [search, setSearch] = useState("");
  const hashToFriendly = useStore((s) => s.hashToFriendly);

  const resolved = useMemo(
    () => alerts.map((a) => ({
      ...a,
      client_id: resolveFriendly(a.client_id, hashToFriendly),
    })),
    [alerts, hashToFriendly],
  );

  const attackTypes = useMemo(
    () => Array.from(new Set(resolved.map((a) => a.attack_type))).sort(),
    [resolved],
  );
  const clients = useMemo(() => {
    const all = [
      ...knownClients.map((c) => resolveFriendly(c, hashToFriendly)),
      ...resolved.map((a) => a.client_id),
    ];
    return Array.from(new Set(all)).sort();
  }, [resolved, knownClients, hashToFriendly]);

  const filtered = useMemo(() => {
    const s = search.trim().toLowerCase();
    return resolved.filter((a) => {
      if (typeFilter && a.attack_type !== typeFilter) return false;
      if (clientFilter && a.client_id !== clientFilter) return false;
      if (s && !`${a.attack_type} ${a.client_id} ${a.severity}`.toLowerCase().includes(s)) return false;
      return true;
    });
  }, [resolved, typeFilter, clientFilter, search]);

  return (
    <Card data-testid="alerts-feed">
      <CardHeader>
        <CardTitle>Live alerts</CardTitle>
        <CardDescription>
          Every row is one detection emitted by a client. The
          <span className="mx-1 font-mono">attack_type</span> comes from the
          client's local classifier; the
          <span className="mx-1 font-mono">severity</span> is set server-side
          from a lookup table.
        </CardDescription>
        <div className="mt-3 flex flex-wrap items-center gap-2 rounded-md border bg-muted/40 px-3 py-2 text-xs text-muted-foreground">
          <Info className="h-3.5 w-3.5" />
          Severity legend:
          <Badge variant="critical">critical</Badge>
          <span>service-impacting (DDoS, exfiltration)</span>
          <span className="mx-1">·</span>
          <Badge variant="warning">medium</Badge>
          <span>recon / probing</span>
          <span className="mx-1">·</span>
          <Badge variant="secondary">low / info</Badge>
          <span>benign-ish anomalies</span>
        </div>
        <div className="flex flex-wrap gap-2 pt-3">
          <SelectNative
            aria-label="Filter by attack type"
            value={typeFilter}
            onChange={(e) => setTypeFilter(e.target.value)}
          >
            <option value="">All attack types</option>
            {attackTypes.map((t) => <option key={t} value={t}>{t}</option>)}
          </SelectNative>
          <SelectNative
            aria-label="Filter by client"
            value={clientFilter}
            onChange={(e) => setClientFilter(e.target.value)}
          >
            <option value="">All clients</option>
            {clients.map((c) => (
              <option key={c} value={c}>
                {isHashId(c) ? shortId(c) : c}
              </option>
            ))}
          </SelectNative>
          <Input
            aria-label="Search alerts"
            className="max-w-xs"
            placeholder="Search type / client / severity…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
        </div>
      </CardHeader>
      <CardContent>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Time</TableHead>
              <TableHead>Client</TableHead>
              <TableHead>Attack</TableHead>
              <TableHead title="Model's predicted probability that this flow is malicious">
                Confidence
              </TableHead>
              <TableHead>Severity</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {filtered.length === 0 && (
              <TableRow>
                <TableCell colSpan={5} className="text-center text-muted-foreground">
                  No alerts match your filters.
                </TableCell>
              </TableRow>
            )}
            {filtered.map((a) => (
              <TableRow key={a.id} data-testid={`alert-row-${a.id}`}>
                <TableCell>{new Date(a.timestamp * 1000).toLocaleTimeString()}</TableCell>
                <TableCell className="font-mono text-xs">
                  {isHashId(a.client_id) ? shortId(a.client_id) : a.client_id}
                </TableCell>
                <TableCell>{a.attack_type}</TableCell>
                <TableCell>{(a.confidence * 100).toFixed(1)}%</TableCell>
                <TableCell>
                  <Badge variant={severityVariant(a.severity)}>{a.severity}</Badge>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </CardContent>
    </Card>
  );
}
