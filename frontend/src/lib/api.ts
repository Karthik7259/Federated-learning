import axios from "axios";

// Vite's dev server proxies /api -> Flask on :5000 (see vite.config.ts).
// Prod nginx proxies /api the same way. So an empty baseURL works in both.
export const api = axios.create({
  baseURL: "",
  timeout: 10_000,
});

// ---------- types (mirror Flask API payloads) --------------------------------

export interface ClientRow {
  client_id: string;
  status: "online" | "offline" | "training" | string;
  last_seen: number | null;
  metadata?: Record<string, unknown> | null;
}

export interface AlertRow {
  id: number;
  timestamp: number;
  client_id: string;
  attack_type: string;
  confidence: number;
  severity: "info" | "low" | "medium" | "high" | "critical" | string;
  source_seq?: string | null;
}

export interface RoundRow {
  round_number: number;
  phase: string;
  timestamp: number;
  aggregated_loss: number | null;
  aggregated_epsilon: number | null;
  num_clients: number;
  clients: Array<{
    client: string;
    num_examples: number;
    metrics?: Record<string, number>;
  }>;
}

export interface MetricRow {
  round_number: number;
  client_id: string;
  loss: number | null;
  epsilon: number | null;
  mse: number | null;
  timestamp: number;
}

export interface TrainingStatus {
  current_round: number;
  total_rounds: number;
  phase: string | null;
  aggregated_loss: number | null;
  aggregated_epsilon: number | null;
  num_active_clients: number;
  num_clients: number;
  timestamp: number | null;
}

// ---------- calls ------------------------------------------------------------

export const getHealth  = () => api.get("/api/health").then(r => r.data);
export const getClients = () => api.get<{ clients: ClientRow[] }>("/api/clients").then(r => r.data.clients);
export const getAlerts  = (params: Partial<{ client_id: string; attack_type: string; min_severity: string; limit: number }> = {}) =>
  api.get<{ alerts: AlertRow[] }>("/api/alerts", { params }).then(r => r.data.alerts);
export const getRounds  = (limit = 100) =>
  api.get<{ rounds: RoundRow[] }>("/api/metrics/rounds", { params: { limit } }).then(r => r.data.rounds);
export const getMetrics = (params: Partial<{ client_id: string; round: number }> = {}) =>
  api.get<{ metrics: MetricRow[] }>("/api/metrics", { params }).then(r => r.data.metrics);
export const getTrainingStatus = () =>
  api.get<TrainingStatus>("/api/training/status").then(r => r.data);
