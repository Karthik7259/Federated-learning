import { create } from "zustand";
import type { AlertRow, ClientRow, RoundRow, TrainingStatus } from "@/lib/api";
import {
  friendlyFromRoundEntry,
  isHashId,
  resolveFriendly,
} from "@/lib/friendlyName";

// --- socket events from Flask (see backend/src/api/events.py)
export interface TrainingRoundEvent {
  round: number;
  phase: string;
  aggregated_loss: number | null;
  aggregated_epsilon: number | null;
  clients: RoundRow["clients"];
  timestamp: number;
}
export interface ClientStatusEvent {
  client_id: string;
  status: "online" | "offline" | "training" | string;
  metadata?: Record<string, unknown>;
  timestamp: number;
}
export type AlertEvent = AlertRow;

// --- store shape -------------------------------------------------------------

export type Transport = "websocket" | "polling" | null;

interface LiveState {
  status: TrainingStatus | null;
  rounds: RoundRow[];
  clients: Record<string, ClientRow>;
  alerts: AlertRow[];
  // transient pulse: client_id -> Date.now() when last alert happened
  lastAlertAt: Record<string, number>;
  connected: boolean;
  transport: Transport;
  // learned each round: Flower session UUID -> friendly id (`client_0` etc.)
  hashToFriendly: Record<string, string>;

  setStatus: (s: TrainingStatus | null) => void;
  setRounds: (rs: RoundRow[]) => void;
  setClients: (cs: ClientRow[]) => void;
  setAlerts: (as: AlertRow[]) => void;
  setConnected: (v: boolean) => void;
  setTransport: (t: Transport) => void;

  // socket event handlers
  onTrainingRound: (ev: TrainingRoundEvent) => void;
  onAlertNew: (ev: AlertEvent) => void;
  onClientStatus: (ev: ClientStatusEvent) => void;
}

const MAX_ALERTS = 500;
const MAX_ROUNDS = 200;

/** Build/update the hash->friendly map from a batch of round entries. */
function learnMappings(
  base: Record<string, string>,
  entries: Array<{ client: string; metrics?: Record<string, number> }>,
): Record<string, string> {
  let next = base;
  for (const e of entries) {
    if (!e?.client || !isHashId(e.client)) continue;
    const friendly = friendlyFromRoundEntry(e);
    if (!friendly) continue;
    if (next[e.client] === friendly) continue;
    if (next === base) next = { ...base };
    next[e.client] = friendly;
  }
  return next;
}

export const useStore = create<LiveState>((set) => ({
  status: null,
  rounds: [],
  clients: {},
  alerts: [],
  lastAlertAt: {},
  connected: false,
  transport: null,
  hashToFriendly: {},

  setStatus: (s) => set({ status: s }),
  setRounds: (rs) =>
    set((s) => {
      // Seed mappings from any round snapshots pre-loaded via REST.
      const allEntries = rs.flatMap((r) => r.clients ?? []);
      return {
        rounds: rs,
        hashToFriendly: learnMappings(s.hashToFriendly, allEntries),
      };
    }),
  setClients: (cs) =>
    set({ clients: Object.fromEntries(cs.map((c) => [c.client_id, c])) }),
  setAlerts: (as) => set({ alerts: as }),
  setConnected: (v) => set({ connected: v }),
  setTransport: (t) => set({ transport: t }),

  onTrainingRound: (ev) =>
    set((s) => {
      const row: RoundRow = {
        round_number: ev.round,
        phase: ev.phase,
        timestamp: ev.timestamp,
        aggregated_loss: ev.aggregated_loss,
        aggregated_epsilon: ev.aggregated_epsilon,
        num_clients: ev.clients.length,
        clients: ev.clients,
      };
      const existing = s.rounds.filter(
        (r) => !(r.round_number === row.round_number && r.phase === row.phase),
      );
      const next = [...existing, row]
        .sort((a, b) => a.round_number - b.round_number)
        .slice(-MAX_ROUNDS);
      return {
        rounds: next,
        hashToFriendly: learnMappings(s.hashToFriendly, ev.clients),
        status: {
          current_round: ev.round,
          total_rounds: s.status?.total_rounds ?? 50,
          phase: ev.phase,
          aggregated_loss: ev.aggregated_loss,
          aggregated_epsilon: ev.aggregated_epsilon,
          num_active_clients: ev.clients.length,
          num_clients: Math.max(s.status?.num_clients ?? 0, ev.clients.length),
          timestamp: ev.timestamp,
        },
      };
    }),

  onAlertNew: (ev) =>
    set((s) => {
      // Normalise alert client_id to its friendly form when we know it,
      // so the pulse and counters bind to a single node.
      const friendlyId = resolveFriendly(ev.client_id, s.hashToFriendly);
      return {
        alerts: [{ ...ev, client_id: friendlyId }, ...s.alerts].slice(0, MAX_ALERTS),
        lastAlertAt: { ...s.lastAlertAt, [friendlyId]: Date.now() },
      };
    }),

  onClientStatus: (ev) =>
    set((s) => {
      const friendlyId = resolveFriendly(ev.client_id, s.hashToFriendly);
      return {
        clients: {
          ...s.clients,
          [friendlyId]: {
            client_id: friendlyId,
            status: ev.status,
            last_seen: ev.timestamp,
            metadata: ev.metadata ?? null,
          },
        },
      };
    }),
}));

// --- selectors ---------------------------------------------------------------

export const selectClientList = (s: LiveState) =>
  Object.values(s.clients).sort((a, b) => a.client_id.localeCompare(b.client_id));

/**
 * Dedupe / merge the raw client list.
 *
 * The backend registers each client under TWO ids:
 *   1. the friendly id it was started with  (e.g. `client_0`), and
 *   2. the 32-char Flower session UUID it gets during the handshake.
 *
 * So `/api/clients` regularly returns duplicates. We resolve them as follows:
 *   a) Build a set of known friendly ids.
 *   b) For each hash id, if we can resolve it (`hashToFriendly` has learned
 *      the mapping from a completed round) -> merge into that friendly entry.
 *   c) If we *can't* resolve it yet but a friendly id like `client_N` already
 *      exists, drop the hash — it's almost certainly the same client's
 *      session twin and would only confuse the viewer.
 *   d) Otherwise keep the hash (the client genuinely hasn't registered a
 *      friendly id yet) and display it shortened.
 */
export const selectMergedClientList = (s: LiveState): ClientRow[] => {
  const all = Object.values(s.clients);
  const friendlySet = new Set(
    all.map((c) => c.client_id).filter((id) => !isHashId(id)),
  );

  const byKey: Record<string, ClientRow> = {};
  for (const c of all) {
    let key: string;
    if (isHashId(c.client_id)) {
      const resolved = s.hashToFriendly[c.client_id];
      if (resolved) {
        key = resolved;
      } else if (friendlySet.size > 0) {
        // Skip unresolved hash twins when friendly rows already cover them.
        continue;
      } else {
        key = c.client_id;
      }
    } else {
      key = c.client_id;
    }

    const candidate: ClientRow = { ...c, client_id: key };
    const prev = byKey[key];
    if (!prev) {
      byKey[key] = candidate;
      continue;
    }
    const prevSeen = prev.last_seen ?? 0;
    const candSeen = candidate.last_seen ?? 0;
    const candWins =
      candSeen > prevSeen ||
      (candSeen === prevSeen && isMoreInformativeStatus(candidate.status, prev.status));
    if (candWins) byKey[key] = candidate;
  }
  return Object.values(byKey).sort((a, b) =>
    a.client_id.localeCompare(b.client_id),
  );
};

function rank(status?: string): number {
  switch (status) {
    case "training": return 4;
    case "online":   return 3;
    case "offline":  return 1;
    default:         return 2;
  }
}
function isMoreInformativeStatus(a?: string, b?: string): boolean {
  return rank(a) > rank(b);
}

export const selectAttacksToday = (s: LiveState) => {
  const dayAgo = Date.now() / 1000 - 86_400;
  return s.alerts.filter((a) => a.timestamp >= dayAgo).length;
};

/** Max severity counts among today's alerts — used by stat hints. */
export const selectSeverityBreakdown = (s: LiveState) => {
  const dayAgo = Date.now() / 1000 - 86_400;
  const counts = { critical: 0, high: 0, medium: 0, low: 0, info: 0 } as Record<string, number>;
  for (const a of s.alerts) {
    if (a.timestamp < dayAgo) continue;
    const k = (a.severity ?? "info").toLowerCase();
    counts[k] = (counts[k] ?? 0) + 1;
  }
  return counts;
};
