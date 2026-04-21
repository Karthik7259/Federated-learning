import { Activity, AlertTriangle, Cpu, ShieldCheck, Zap } from "lucide-react";
import { StatCard } from "@/components/StatCard";
import { LossAreaChart, F1LineChart } from "@/components/TrainingCharts";
import { Card, CardContent } from "@/components/ui/card";
import { useTrainingStream } from "@/hooks/useTrainingStream";
import { useAlertsStream } from "@/hooks/useAlertsStream";
import {
  selectAttacksToday, selectMergedClientList,
  selectSeverityBreakdown, useStore,
} from "@/store/useStore";

function fmtCompact(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 10_000)    return `${(n / 1_000).toFixed(0)}k`;
  if (n >= 1_000)     return `${(n / 1_000).toFixed(1)}k`;
  return n.toLocaleString();
}

function phaseLabel(phase: string | null | undefined): string {
  switch (phase) {
    case "fit":         return "fitting";
    case "evaluate":    return "evaluating";
    case "aggregate":   return "aggregating";
    case "idle":        return "idle";
    default:            return phase ?? "—";
  }
}

export default function Overview() {
  const { status, rounds } = useTrainingStream();
  useAlertsStream();
  const alertsToday = useStore(selectAttacksToday);
  const severityToday = useStore(selectSeverityBreakdown);
  const mergedClients = useStore(selectMergedClientList);

  const totalFlows = rounds.reduce((acc, r) => {
    const sum = (r.clients || []).reduce((s, c) => s + (c.num_examples || 0), 0);
    return acc + sum;
  }, 0);

  const numActive = mergedClients.filter(
    (c) => c.status === "online" || c.status === "training",
  ).length;
  const numKnown = mergedClients.length;
  const round = status?.current_round ?? 0;
  const total = status?.total_rounds ?? 0;
  const progressPct = total > 0 ? Math.min(100, (round / total) * 100) : 0;
  const lastLoss = rounds.length ? rounds[rounds.length - 1].aggregated_loss : null;

  const critical = (severityToday.critical ?? 0) + (severityToday.high ?? 0);
  const alertsSubtitle =
    alertsToday === 0
      ? "nothing malicious in the last 24h"
      : `${critical} critical/high · ${(severityToday.medium ?? 0)} medium`;

  return (
    <div className="space-y-6">
      <HeroPanel
        round={round}
        total={total}
        progressPct={progressPct}
        phase={phaseLabel(status?.phase)}
        numActive={numActive}
        numKnown={numKnown}
      />

      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
        <StatCard
          title="Flows seen so far"
          subtitle="sum across all clients & rounds"
          value={fmtCompact(totalFlows)}
          hint={totalFlows.toLocaleString() + " total network flows"}
          Icon={Activity}
          tone="info"
        />
        <StatCard
          title="Attacks detected (24h)"
          subtitle="model-flagged malicious flows"
          value={alertsToday}
          hint={alertsSubtitle}
          Icon={AlertTriangle}
          tone={alertsToday > 0 ? "danger" : "success"}
        />
        <StatCard
          title="Active clients"
          subtitle="currently online or training"
          value={`${numActive} / ${numKnown}`}
          hint={numKnown === 0 ? "no clients have reported yet" : "out of all registered"}
          Icon={Cpu}
          tone={numActive === 0 ? "warning" : "success"}
        />
        <StatCard
          title="Training progress"
          subtitle={`phase: ${phaseLabel(status?.phase)}`}
          value={`round ${round} / ${total}`}
          hint={
            lastLoss !== null
              ? `latest loss: ${lastLoss.toFixed(4)}`
              : "waiting for the first round…"
          }
          Icon={Zap}
          tone="default"
        />
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <LossAreaChart rounds={rounds} />
        <F1LineChart rounds={rounds} />
      </div>
    </div>
  );
}

interface HeroProps {
  round: number;
  total: number;
  progressPct: number;
  phase: string;
  numActive: number;
  numKnown: number;
}

function HeroPanel({ round, total, progressPct, phase, numActive, numKnown }: HeroProps) {
  const inProgress = round > 0 && round < total;
  const done = total > 0 && round >= total;
  const idle = round === 0;

  return (
    <Card className="overflow-hidden border-primary/20 bg-gradient-to-br from-card via-card to-primary/5">
      <CardContent className="flex flex-col gap-4 p-5 md:flex-row md:items-center md:justify-between md:gap-8">
        <div className="flex items-start gap-3">
          <div className="rounded-md bg-primary/10 p-2">
            <ShieldCheck className="h-5 w-5 text-primary" />
          </div>
          <div>
            <h1 className="text-lg font-semibold leading-tight">
              Federated intrusion detection — live
            </h1>
            <p className="mt-1 max-w-2xl text-sm text-muted-foreground">
              {numActive} of {numKnown || "?"} clients are training a shared model
              without sharing their raw traffic. Each round, they send encrypted
              weight updates; the server averages them and ships the new model
              back.{" "}
              {idle && "Start the Flower server and clients to begin."}
              {inProgress && <>Currently <strong className="text-foreground">{phase}</strong> — round {round} of {total}.</>}
              {done && <>Training is complete. Open the Evaluation tab for final metrics.</>}
            </p>
          </div>
        </div>

        {total > 0 && (
          <div className="min-w-[220px] md:w-72">
            <div className="mb-1 flex justify-between text-xs text-muted-foreground">
              <span>progress</span>
              <span className="font-mono text-foreground">
                {round}/{total} ({progressPct.toFixed(0)}%)
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-muted">
              <div
                className="h-full rounded-full bg-primary transition-all duration-500"
                style={{ width: `${progressPct}%` }}
              />
            </div>
            <p className="mt-2 text-[11px] text-muted-foreground">
              Phase <span className="font-mono text-foreground">{phase}</span>
            </p>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
