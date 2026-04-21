import {
  Table, TableBody, TableCell, TableHead, TableHeader, TableRow,
} from "@/components/ui/table";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

// Shape produced by the evaluation report (Stage 9). We render whatever
// it hands us, but the common shape is:
//   { attack: "DDoS",
//     federated:  { f1, precision, recall, fpr },
//     centralized:{ f1, precision, recall, fpr },
//     local_only: { f1, precision, recall, fpr } }
export interface PerAttackRow {
  attack: string;
  federated?:   { f1: number; precision: number; recall: number; fpr: number };
  centralized?: { f1: number; precision: number; recall: number; fpr: number };
  local_only?:  { f1: number; precision: number; recall: number; fpr: number };
}

function fmt(x?: number) {
  if (x === undefined || x === null || Number.isNaN(x)) return "—";
  return x.toFixed(3);
}

export function MetricsTable({ rows }: { rows: PerAttackRow[] }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Per-attack metrics — federated vs centralized vs local-only</CardTitle>
      </CardHeader>
      <CardContent>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead rowSpan={2}>Attack</TableHead>
              <TableHead colSpan={4} className="text-center border-l">Federated</TableHead>
              <TableHead colSpan={4} className="text-center border-l">Centralized</TableHead>
              <TableHead colSpan={4} className="text-center border-l">Local-only</TableHead>
            </TableRow>
            <TableRow>
              {[0, 1, 2].flatMap((i) =>
                ["F1", "P", "R", "FPR"].map((h) => (
                  <TableHead key={`${i}-${h}`} className={h === "F1" ? "border-l" : ""}>{h}</TableHead>
                ))
              )}
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.length === 0 && (
              <TableRow>
                <TableCell colSpan={13} className="text-center text-muted-foreground">
                  Run the evaluation pipeline (Stage 9) to populate this table.
                </TableCell>
              </TableRow>
            )}
            {rows.map((r) => (
              <TableRow key={r.attack}>
                <TableCell className="font-medium">{r.attack}</TableCell>
                {(["federated", "centralized", "local_only"] as const).flatMap((mode) => {
                  const m = r[mode];
                  return (["f1", "precision", "recall", "fpr"] as const).map((k) => (
                    <TableCell key={`${mode}-${k}`} className={k === "f1" ? "border-l" : ""}>
                      {fmt(m?.[k])}
                    </TableCell>
                  ));
                })}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </CardContent>
    </Card>
  );
}

/* ---------------------- privacy-utility chart ---------------------- */

import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

export interface PrivacyPoint {
  epsilon: number;
  accuracy: number;
  f1?: number;
}

export function PrivacyUtilityChart({ points }: { points: PrivacyPoint[] }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Privacy-utility trade-off (ε vs accuracy)</CardTitle>
      </CardHeader>
      <CardContent className="h-72">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={points}>
            <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--muted))" />
            <XAxis
              dataKey="epsilon"
              stroke="hsl(var(--muted-foreground))"
              type="number"
              scale="log"
              domain={["auto", "auto"]}
            />
            <YAxis stroke="hsl(var(--muted-foreground))" domain={[0, 1]} />
            <Tooltip
              contentStyle={{
                background: "hsl(var(--card))",
                border: "1px solid hsl(var(--border))",
                borderRadius: 8,
              }}
            />
            <Line type="monotone" dataKey="accuracy" stroke="hsl(217 91% 60%)" strokeWidth={2} />
            {points.some((p) => p.f1 !== undefined) && (
              <Line type="monotone" dataKey="f1" stroke="hsl(142 71% 45%)" strokeWidth={2} />
            )}
          </LineChart>
        </ResponsiveContainer>
      </CardContent>
    </Card>
  );
}
