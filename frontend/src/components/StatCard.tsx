import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import type { LucideIcon } from "lucide-react";

type Tone = "default" | "info" | "warning" | "success" | "danger";

interface Props {
  title: string;
  value: string | number;
  Icon?: LucideIcon;
  /** Small line of helper/context text under the big number. */
  hint?: string;
  /** One-line subtitle shown directly under the title. */
  subtitle?: string;
  /** Drives the accent color of the left border + icon. */
  tone?: Tone;
}

const toneStyles: Record<Tone, { border: string; icon: string }> = {
  default: { border: "border-l-primary",          icon: "text-primary" },
  info:    { border: "border-l-sky-500",          icon: "text-sky-500" },
  warning: { border: "border-l-amber-500",        icon: "text-amber-500" },
  success: { border: "border-l-emerald-500",      icon: "text-emerald-500" },
  danger:  { border: "border-l-rose-500",         icon: "text-rose-500" },
};

export function StatCard({ title, value, Icon, hint, subtitle, tone = "default" }: Props) {
  const styles = toneStyles[tone];
  return (
    <Card className={cn("border-l-4 transition-colors", styles.border)}>
      <CardHeader className="flex flex-row items-start justify-between space-y-0 pb-2">
        <div className="min-w-0">
          <CardTitle className="text-sm font-medium text-muted-foreground">
            {title}
          </CardTitle>
          {subtitle && (
            <p className="mt-0.5 text-[11px] text-muted-foreground/80">{subtitle}</p>
          )}
        </div>
        {Icon && <Icon className={cn("h-4 w-4 shrink-0", styles.icon)} />}
      </CardHeader>
      <CardContent>
        <div className="text-2xl font-bold tabular-nums">{value}</div>
        {hint && <p className="mt-1 text-xs text-muted-foreground">{hint}</p>}
      </CardContent>
    </Card>
  );
}
