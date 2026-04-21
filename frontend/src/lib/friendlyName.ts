/**
 * Helpers for converting Flower's 32-char hex session UUIDs (e.g.
 * "18cb3b01a7284aa5bb7e0dc9c3fe10e9") back into the human-readable
 * client IDs like "client_0" that we register them under.
 *
 * The backend leaks both identifiers:
 *   - `/api/clients` returns rows for BOTH the friendly IDs (from
 *     the initial `POST /api/clients/<id>/status`) and the hash IDs
 *     (harvested from `rounds.jsonl`).
 *   - Each round entry has  `"client": "<hash>"`  alongside
 *     `"metrics": {"client_id": 0.0, ...}`  — that integer is the
 *     original --id flag we launched the client with.
 *
 * So: whenever we process a round payload, we learn a mapping
 * (`<hash>` -> `client_<id>`). We keep that mapping in the zustand
 * store and use it to deduplicate everywhere.
 */

const HEX32 = /^[0-9a-f]{32}$/i;

/** True when `id` looks like a Flower session UUID. */
export function isHashId(id: string): boolean {
  return HEX32.test(id);
}

/**
 * Resolve a raw id (which may be a hash) to its friendly form.
 * Falls back to the raw id if we haven't seen the mapping yet.
 */
export function resolveFriendly(
  rawId: string,
  hashToFriendly: Record<string, string>,
): string {
  if (!isHashId(rawId)) return rawId;
  return hashToFriendly[rawId] ?? rawId;
}

/**
 * Given a round payload's per-client entry, extract a friendly name
 * like `client_0` from its `metrics.client_id` numeric field.
 * Returns `null` if we can't determine one.
 */
export function friendlyFromRoundEntry(entry: {
  client: string;
  metrics?: Record<string, number>;
}): string | null {
  const cid = entry.metrics?.client_id;
  if (cid === undefined || cid === null || Number.isNaN(cid)) return null;
  return `client_${Math.round(cid)}`;
}

/**
 * Shorten a raw id for UI display when no mapping is available yet.
 * `18cb3b01a7284aa5bb7e0dc9c3fe10e9` -> `18cb3b…10e9`.
 */
export function shortId(id: string): string {
  if (id.length <= 12) return id;
  return `${id.slice(0, 6)}…${id.slice(-4)}`;
}
