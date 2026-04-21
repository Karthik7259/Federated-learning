import {
  Area, AreaChart, CartesianGrid, Line, LineChart, ReferenceLine,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import type { RoundRow } from "@/lib/api";

const tooltipStyle = {
  background: "hsl(var(--card))",
  border: "1px solid hsl(var(--border))",
  borderRadius: 8,
} as const;

const axisLabel = {
  fill: "hsl(var(--muted-foreground))",
  fontSize: 11,
} as const;

interface EmptyProps {
  title: string;
  description: string;
  hint: string;
}

function EmptyChart({ title, description, hint }: EmptyProps) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
        <CardDescription>{description}</CardDescription>
      </CardHeader>
      <CardContent className="flex h-64 items-center justify-center text-sm text-muted-foreground">
        {hint}
      </CardContent>
    </Card>
  );
}

export function LossAreaChart({ rounds }: { rounds: RoundRow[] }) {
  const data = rounds
    .filter((r) => r.aggregated_loss !== null)
    .map((r) => ({ round: r.round_number, loss: r.aggregated_loss }));

  if (data.length === 0) {
    return (
      <EmptyChart
        title="Global loss per round"
        description="Lower is better — shows how well the aggregated model fits the clients' data."
        hint="Waiting for the first completed round…"
      />
    );
  }

  const last = data[data.length - 1].loss ?? 0;

  return (
    <Card>
      <CardHeader>
        <CardTitle>Global loss per round</CardTitle>
        <CardDescription>
          Loss of the federated-averaged model. Lower values mean the
          autoencoder is reconstructing benign traffic more accurately.
          Current: <span className="font-mono text-foreground">{last.toFixed(4)}</span>
        </CardDescription>
      </CardHeader>
      <CardContent className="h-64">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={data} margin={{ top: 8, right: 16, left: 4, bottom: 22 }}>
            <defs>
              <linearGradient id="loss-grad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%"  stopColor="hsl(217 91% 60%)" stopOpacity={0.7} />
                <stop offset="95%" stopColor="hsl(217 91% 60%)" stopOpacity={0} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--muted))" />
            <XAxis
              dataKey="round"
              stroke="hsl(var(--muted-foreground))"
              tick={axisLabel}
              label={{
                value: "Round",
                position: "insideBottom",
                offset: -8,
                fill: "hsl(var(--muted-foreground))",
                fontSize: 11,
              }}
            />
            <YAxis
              stroke="hsl(var(--muted-foreground))"
              tick={axisLabel}
              width={48}
              label={{
                value: "Loss",
                angle: -90,
                position: "insideLeft",
                fill: "hsl(var(--muted-foreground))",
                fontSize: 11,
              }}
            />
            <Tooltip
              contentStyle={tooltipStyle}
              formatter={(v: number) => [v.toFixed(4), "Loss"]}
              labelFormatter={(l) => `Round ${l}`}
            />
            <Area
              type="monotone"
              dataKey="loss"
              stroke="hsl(217 91% 60%)"
              fill="url(#loss-grad)"
              strokeWidth={2}
            />
          </AreaChart>
        </ResponsiveContainer>
      </CardContent>
    </Card>
  );
}

export function F1LineChart({ rounds }: { rounds: RoundRow[] }) {
  // F1 isn't directly emitted per round (it's computed at eval time), so
  // we show a monotone proxy that moves *up* as loss goes *down*.
  const data = rounds
    .filter((r) => r.aggregated_loss !== null)
    .map((r) => ({
      round: r.round_number,
      approx_f1: Math.max(0, Math.min(1, 1 - (r.aggregated_loss ?? 0) * 5)),
    }));

  if (data.length === 0) {
    return (
      <EmptyChart
        title="Approx. detection score"
        description="Visual proxy for model quality, computed from the aggregated loss."
        hint="Waiting for the first completed round…"
      />
    );
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Approx. detection score</CardTitle>
        <CardDescription>
          Visual proxy = <span className="font-mono">max(0, 1 − 5·loss)</span>.
          The real F1 is reported on the Evaluation page after Stage 9 runs —
          this chart just lets you see the trend go up as training progresses.
        </CardDescription>
      </CardHeader>
      <CardContent className="h-64">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 8, right: 16, left: 4, bottom: 22 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--muted))" />
            <XAxis
              dataKey="round"
              stroke="hsl(var(--muted-foreground))"
              tick={axisLabel}
              label={{
                value: "Round",
                position: "insideBottom",
                offset: -8,
                fill: "hsl(var(--muted-foreground))",
                fontSize: 11,
              }}
            />
            <YAxis
              domain={[0, 1]}
              stroke="hsl(var(--muted-foreground))"
              tick={axisLabel}
              width={40}
              tickFormatter={(v) => v.toFixed(1)}
              label={{
                value: "Score (0–1)",
                angle: -90,
                position: "insideLeft",
                fill: "hsl(var(--muted-foreground))",
                fontSize: 11,
              }}
            />
            <Tooltip
              contentStyle={tooltipStyle}
              formatter={(v: number) => [v.toFixed(3), "Score"]}
              labelFormatter={(l) => `Round ${l}`}
            />
            <ReferenceLine
              y={0.8}
              stroke="hsl(142 71% 45%)"
              strokeDasharray="4 4"
              label={{
                value: "target ≥ 0.80",
                position: "insideTopRight",
                fill: "hsl(142 71% 45%)",
                fontSize: 10,
              }}
            />
            <Line
              type="monotone"
              dataKey="approx_f1"
              stroke="hsl(142 71% 45%)"
              strokeWidth={2}
              dot={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </CardContent>
    </Card>
  );
}
