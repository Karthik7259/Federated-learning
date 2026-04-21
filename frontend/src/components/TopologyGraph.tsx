import { useEffect, useMemo, useState } from "react";
import { Server } from "lucide-react";
import type { ClientRow } from "@/lib/api";
import { useStore } from "@/store/useStore";
import { isHashId, resolveFriendly, shortId } from "@/lib/friendlyName";

/**
 * A fixed, non-animated radial topology.
 *
 * We replaced the physics-simulated force graph because with only
 * 3-6 nodes it wiggled, overlapped labels and confused viewers.
 * This layout is 100% deterministic — server in the centre, clients
 * on a circle — and plays well inside a 420px card at every breakpoint.
 *
 * Animation is limited to:
 *   - tiny "packet" dots sliding inward along each spoke,
 *   - a red pulse ring on the client that just emitted an alert.
 */

const PULSE_WINDOW_MS = 3_000;
const PACKET_PERIOD_MS = 2_400; // one round-trip per client, staggered

interface Props {
  clients: ClientRow[];
  onClientClick?: (clientId: string) => void;
}

function statusColor(status?: string) {
  switch (status) {
    case "training": return "#f59e0b";
    case "online":   return "#22c55e";
    case "offline":  return "#6b7280";
    default:         return "#3b82f6";
  }
}

interface LaidOutClient {
  raw: ClientRow;
  label: string;
  x: number;
  y: number;
  labelX: number;
  labelY: number;
  labelAnchor: "start" | "middle" | "end";
  angle: number;
  pulse: boolean;
}

function LegendDot({ color, children }: { color: string; children: React.ReactNode }) {
  return (
    <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
      <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: color }} />
      {children}
    </span>
  );
}

export function TopologyGraph({ clients, onClientClick }: Props) {
  const lastAlertAt = useStore((s) => s.lastAlertAt);
  const hashToFriendly = useStore((s) => s.hashToFriendly);
  const [tick, setTick] = useState(0);

  useEffect(() => {
    let raf = 0;
    const loop = () => {
      setTick((t) => (t + 1) & 0xffff);
      raf = window.requestAnimationFrame(loop);
    };
    raf = window.requestAnimationFrame(loop);
    return () => window.cancelAnimationFrame(raf);
  }, []);

  const VIEW_W = 820;
  const VIEW_H = 420;
  const cx = VIEW_W / 2;
  const cy = VIEW_H / 2;
  const rOrbit = 150; // distance from server to each client
  const rClient = 22;
  const rServer = 30;

  const laidOut: LaidOutClient[] = useMemo(() => {
    const n = Math.max(clients.length, 1);
    const now = Date.now();
    return clients.map((c, i) => {
      const friendly = resolveFriendly(c.client_id, hashToFriendly);
      const label = isHashId(friendly) ? shortId(friendly) : friendly;
      // Start from the top (−π/2) and step clockwise.
      const angle = -Math.PI / 2 + (2 * Math.PI * i) / n;
      const x = cx + rOrbit * Math.cos(angle);
      const y = cy + rOrbit * Math.sin(angle);
      // Push labels outward by a constant gap so they never touch the node.
      const gap = rClient + 16;
      const labelX = cx + (rOrbit + gap) * Math.cos(angle);
      const labelY = cy + (rOrbit + gap) * Math.sin(angle);
      const cos = Math.cos(angle);
      const labelAnchor: "start" | "middle" | "end" =
        cos > 0.3 ? "start" : cos < -0.3 ? "end" : "middle";
      return {
        raw: c,
        label,
        x, y,
        labelX, labelY, labelAnchor,
        angle,
        pulse: lastAlertAt[friendly]
          ? now - lastAlertAt[friendly] < PULSE_WINDOW_MS
          : false,
      };
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [clients, hashToFriendly, lastAlertAt, tick]);

  return (
    <div className="space-y-2">
      <div
        data-testid="topology-graph"
        data-node-count={laidOut.length + 1}
        className="relative overflow-hidden rounded-lg border bg-card"
      >
        <div className="pointer-events-none absolute left-3 top-3 flex items-center gap-2 rounded-md border bg-background/80 px-2.5 py-1.5 text-xs text-muted-foreground backdrop-blur">
          <Server className="h-3.5 w-3.5 text-primary" />
          Hub-and-spoke — dots = weight updates flowing to the server
        </div>

        <svg
          role="img"
          aria-label="Federated learning topology"
          viewBox={`0 0 ${VIEW_W} ${VIEW_H}`}
          className="block h-[420px] w-full"
        >
          <defs>
            <radialGradient id="server-grad" cx="30%" cy="30%" r="80%">
              <stop offset="0%"  stopColor="#93c5fd" />
              <stop offset="100%" stopColor="#1d4ed8" />
            </radialGradient>
            <filter id="glow" x="-50%" y="-50%" width="200%" height="200%">
              <feGaussianBlur stdDeviation="3" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>

          {/* --------- spokes --------- */}
          {laidOut.map((c) => (
            <line
              key={`edge-${c.raw.client_id}`}
              x1={cx} y1={cy} x2={c.x} y2={c.y}
              stroke="rgba(148,163,184,0.35)"
              strokeWidth={1.5}
              strokeDasharray="4 6"
            />
          ))}

          {/* --------- flowing packets --------- */}
          {laidOut.map((c, i) => {
            // Each spoke has its own phase so dots don't all march in lock-step.
            const phase = (Date.now() + i * 450) % PACKET_PERIOD_MS;
            const t = phase / PACKET_PERIOD_MS;     // 0 -> 1
            // Two packets per spoke, half a period apart, moving inward.
            const ts = [t, (t + 0.5) % 1];
            return ts.map((u, k) => {
              const px = c.x + (cx - c.x) * u;
              const py = c.y + (cy - c.y) * u;
              const opacity = 1 - Math.abs(u - 0.5) * 1.6;
              return (
                <circle
                  key={`pkt-${c.raw.client_id}-${k}`}
                  cx={px} cy={py} r={2.4}
                  fill="#60a5fa"
                  opacity={Math.max(0, opacity)}
                />
              );
            });
          })}

          {/* --------- server --------- */}
          <g>
            <circle
              cx={cx} cy={cy} r={rServer + 6}
              fill="none"
              stroke="rgba(96,165,250,0.35)"
              strokeWidth={1}
            />
            <circle
              cx={cx} cy={cy} r={rServer}
              fill="url(#server-grad)"
              filter="url(#glow)"
            />
            <text
              x={cx} y={cy + 4}
              textAnchor="middle"
              fontSize={11}
              fontWeight={700}
              fill="#fff"
              style={{ pointerEvents: "none" }}
            >
              SERVER
            </text>
            <text
              x={cx} y={cy + rServer + 18}
              textAnchor="middle"
              fontSize={11}
              fill="hsl(215 20% 75%)"
              style={{ pointerEvents: "none" }}
            >
              Flower aggregator
            </text>
          </g>

          {/* --------- clients --------- */}
          {laidOut.map((c) => {
            const color = statusColor(c.raw.status);
            return (
              <g
                key={`node-${c.raw.client_id}`}
                style={{ cursor: onClientClick ? "pointer" : "default" }}
                onClick={() => onClientClick?.(c.raw.client_id)}
              >
                {c.pulse && (
                  <circle
                    cx={c.x} cy={c.y}
                    r={rClient + 10 + (Date.now() % 1000) / 80}
                    fill="none"
                    stroke="rgba(239,68,68,0.9)"
                    strokeWidth={3}
                  />
                )}
                <circle
                  cx={c.x} cy={c.y} r={rClient}
                  fill={color}
                  stroke="rgba(15,23,42,0.9)"
                  strokeWidth={2}
                />
                {c.raw.status === "training" && (
                  <circle
                    cx={c.x} cy={c.y} r={rClient + 4}
                    fill="none"
                    stroke={color}
                    strokeWidth={2}
                    strokeDasharray="4 4"
                    opacity={0.7}
                    style={{
                      transformOrigin: `${c.x}px ${c.y}px`,
                      transform: `rotate(${(Date.now() / 20) % 360}deg)`,
                    }}
                  />
                )}
                <text
                  x={c.labelX}
                  y={c.labelY}
                  textAnchor={c.labelAnchor}
                  dominantBaseline="middle"
                  fontSize={12}
                  fontWeight={600}
                  fill="hsl(210 40% 96%)"
                  style={{ pointerEvents: "none" }}
                >
                  {c.label}
                </text>
                <text
                  x={c.labelX}
                  y={c.labelY + 14}
                  textAnchor={c.labelAnchor}
                  dominantBaseline="middle"
                  fontSize={10}
                  fill="hsl(215 20% 65%)"
                  style={{ pointerEvents: "none" }}
                >
                  {c.raw.status ?? "unknown"}
                </text>
              </g>
            );
          })}

          {laidOut.length === 0 && (
            <text
              x={cx} y={cy + rServer + 44}
              textAnchor="middle"
              fontSize={12}
              fill="hsl(215 20% 65%)"
            >
              Waiting for clients to connect…
            </text>
          )}
        </svg>
      </div>

      <div className="flex flex-wrap items-center gap-4 rounded-md border bg-card px-3 py-2">
        <span className="text-xs font-medium text-muted-foreground">Legend:</span>
        <LegendDot color="#60a5fa">Aggregation server</LegendDot>
        <LegendDot color="#22c55e">Client online</LegendDot>
        <LegendDot color="#f59e0b">Client training</LegendDot>
        <LegendDot color="#6b7280">Client offline</LegendDot>
        <LegendDot color="#ef4444">Red ring = alert just fired</LegendDot>
      </div>
    </div>
  );
}
