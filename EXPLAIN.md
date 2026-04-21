# Federated IDS — Detailed Project Explanation

> A field guide to what this project is, how every moving part fits together,
> why it was built that way, what we changed in the latest round of work,
> and how to demo / explain it to someone who has never seen it before.
>
> This document complements `README.md`. Where the README is a setup manual,
> this file is the story you tell in a walkthrough.

---

## Table of contents

1. [TL;DR — the one-paragraph pitch](#tldr--the-one-paragraph-pitch)
2. [The problem we're solving](#the-problem-were-solving)
3. [The approach, in plain English](#the-approach-in-plain-english)
4. [End-to-end architecture](#end-to-end-architecture)
5. [Component tour](#component-tour)
6. [The 10 stages of the pipeline](#the-10-stages-of-the-pipeline)
7. [Running the system, step by step](#running-the-system-step-by-step)
8. [Dashboard, tab by tab](#dashboard-tab-by-tab)
9. [Privacy & security, explained simply](#privacy--security-explained-simply)
10. [Recent PR — dashboard UX overhaul](#recent-pr--dashboard-ux-overhaul)
11. [How to demo this in 5 minutes](#how-to-demo-this-in-5-minutes)
12. [Known issues & workarounds](#known-issues--workarounds)
13. [File map & who-does-what](#file-map--who-does-what)
14. [Glossary of acronyms](#glossary-of-acronyms)

---

## TL;DR — the one-paragraph pitch

We built a **privacy-preserving network intrusion detection system** in which
several simulated machines collaboratively train an anomaly-detection model
**without ever sharing their raw network traffic with each other or with the
server**. Each machine trains an LSTM autoencoder on its local slice of the
CICIDS-2017 traffic dataset under **differential privacy (DP-SGD)**, and only
the resulting **model weight updates** — not the data — are sent over a
**mutually-authenticated TLS channel** to a Flower aggregation server, which
averages them (FedAvg) and sends the new global model back. A live
**React/Tailwind/shadcn dashboard** visualises every training round,
every detected attack, and the privacy-vs-accuracy trade-off, all backed
by a Flask + Socket.IO + SQLite service.

---

## The problem we're solving

Modern intrusion-detection systems ingest network flows and classify each
as benign or malicious (DDoS, port-scan, exfiltration, …). Two painful facts:

1. **Training data is hugely sensitive.** Network flows reveal who talks to
   whom, at what times, from which ports. No bank, hospital, or ISP wants
   to ship that to a central cloud "for training" — regulators won't let them,
   and a breach would be catastrophic.
2. **Any single organisation's data is biased.** An ISP sees different
   attacks than a hospital, which sees different attacks than a government
   network. A locally-trained model generalises poorly.

So the dream is: **train a model across many organisations, without any of
them uploading raw data, and give the shared model provable privacy
guarantees**. That's federated learning + differential privacy — which is
exactly what this project implements as a working lab demo.

---

## The approach, in plain English

Imagine three hospitals (call them `client_0`, `client_1`, `client_2`) each
owning a big log of their network traffic. They want a shared model that
flags intrusions. Here's what happens **each training round**:

1. The **Flower server** broadcasts the current global model weights `θ_t`
   to every client over an encrypted gRPC connection.
2. Each hospital trains that model on *its own* flows for a few epochs,
   producing updated weights `θ_t + Δ_i`. During training, **DP-SGD** clips
   the per-example gradients and adds calibrated Gaussian noise, so the
   update `Δ_i` leaks a mathematically-bounded amount of information about
   any single flow (ε ≈ 1.0 after all rounds).
3. Each hospital sends only `Δ_i` back. Raw flows never leave the hospital.
4. The server averages the three `Δ_i` weighted by how much data each client
   had (FedAvg), produces `θ_{t+1}`, and goes back to step 1.

After ~50 rounds the shared model is ready. At inference, each hospital
feeds a flow through the **autoencoder**: if the reconstruction error is
high, it's anomalous; a small **random-forest head** then labels it
(DDoS / PortScan / BruteForce / etc.) and emits an alert.

---

## End-to-end architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│                              DASHBOARD (:5173 → :5000)                  │
│       React + Tailwind + shadcn/ui + Zustand + Recharts + Socket.IO    │
│  Pages: Overview · Clients (radial topology) · Alerts · Evaluation      │
└───────────────────────────▲──────────────────────────────────▲─────────┘
                            │ REST /api/*   Socket.IO polling  │
                            │                                  │
                     ┌──────┴──────────────────────────────────┴──────┐
                     │        Flask API  (backend/src/api/)           │
                     │  routes.py  events.py  db.py (SQLite + JSONL)  │
                     └──────▲─────────────────────────────▲───────────┘
                            │ POST /api/alerts            │ round events
                            │                              │
   ┌────────────────────────┴────────┐       ┌────────────┴────────────┐
   │     FLOWER CLIENTS (×N)         │  mTLS │    FLOWER SERVER         │
   │  backend/src/federated/client   │◀─────▶│  backend/src/federated   │
   │  • LSTM autoencoder (PyTorch)   │  gRPC │  • FedAvg strategy        │
   │  • DP-SGD (Opacus)              │       │  • rounds.jsonl log       │
   │  • Random-forest head (sklearn) │       │                           │
   │  • emits alerts → Flask         │       │                           │
   └──────────────┬──────────────────┘       └───────────────────────────┘
                  │
                  │ reads
                  ▼
   ┌──────────────────────────────────┐
   │  DATA  (data/partitions/*.parquet)│   ← Dirichlet non-IID split from
   │  CICIDS-2017 flows, per-client    │     CICIDS-2017 raw CSVs
   └──────────────────────────────────┘
```

Flow of data when things are running:

* **Weights**: client ↔ server over mTLS-gRPC (port 8443).
* **Training events**: server writes `rounds.jsonl`; Flask watches it and
  pushes `training:round` over Socket.IO to every browser tab.
* **Alerts**: each client `POST`s to `/api/alerts`; Flask persists to
  SQLite and fan-outs `alert:new` over Socket.IO.
* **Client status**: clients `POST /api/clients/<id>/status` on
  connect/disconnect; Flask persists and broadcasts `client:status`.

---

## Component tour

### `backend/src/data/`

Tools that ingest the raw CICIDS-2017 CSVs, clean them (drop NaNs,
collapse rare attack classes), fit a **MinMax scaler** on the benign-only
rows, and write **non-IID partitions** (Dirichlet(α = 0.5)) as parquet
files in `data/partitions/client_N.parquet`. Each partition contains flow
features plus a label column.

### `backend/src/model/`

* **`lstm_autoencoder.py`** — PyTorch `nn.Module`. Encoder: LSTM
  `input → hidden`. Decoder: LSTM that tries to reconstruct the sequence.
  The loss is MSE between input and reconstruction.
* **`classifier_head.py`** — A small scikit-learn RandomForest trained on
  (features, attack_type) pairs from the labelled portion. It runs *after*
  the AE flags a flow as anomalous.

### `backend/src/privacy/`

Thin wrapper over **Opacus**. Takes a vanilla torch model + optimizer +
dataloader and returns their DP-wrapped counterparts, configured from
`cfg.privacy` (`target_epsilon`, `target_delta`, `max_grad_norm`).

### `backend/src/federated/`

* **`server.py`** — loads YAML config, spins up a Flower gRPC server with
  `FedAvg`, writes every round's metrics to `data/runs/<id>/rounds.jsonl`.
* **`client.py`** — a `flwr.client.NumPyClient` that owns one parquet
  partition. On each round: receives weights → wraps with DP-SGD → trains
  `local_epochs` → returns updated weights + per-client metrics.
* **`tls.py`** — mTLS certificate loading. `backend/scripts/gen_certs.py`
  produces a CA + server cert + client certs under `certs/`.

### `backend/src/detection/`

The inference pipeline used both during online alerting (streamed from the
client) and the offline evaluation report.

### `backend/src/evaluation/`

Stage 9: runs the trained federated model, a centrally-trained baseline,
and a local-only baseline on a held-out test set, producing the
per-attack F1/Precision/Recall/FPR table and the privacy-utility curve
that the Evaluation page reads.

### `backend/src/api/`

* **`app.py`** — Flask application factory + `socketio.run(...)`.
* **`routes.py`** — REST: `/api/health`, `/api/clients`, `/api/alerts`
  (GET + POST), `/api/metrics`, `/api/metrics/rounds`,
  `/api/training/status`, `/api/evaluation`.
* **`events.py`** — a thin pub/sub: emits `training:round`, `alert:new`,
  `client:status` whenever the DB changes.
* **`db.py`** — SQLite wrapper for alerts + clients + metrics; also tails
  `rounds.jsonl` for training-round events.
* **`simulate_alerts.py`** — synthetic alert generator for demos.

### `frontend/`

Vite + React 18 + Tailwind + shadcn/ui + Zustand + Recharts +
Socket.IO-client. Every bit of state lives in one zustand store
(`src/store/useStore.ts`); pages are thin views over that store.

---

## The 10 stages of the pipeline

| # | Stage | Where | Output |
|---|-------|-------|--------|
| 0 | Environment | `requirements.txt`, `.venv` | Python deps installed |
| 1 | Data ingest | `backend/src/data/prepare.py` | `data/clean/*.parquet` |
| 2 | Non-IID split | `backend/src/data/partition.py` | `data/partitions/client_N.parquet` |
| 3 | TLS bootstrap | `backend/scripts/gen_certs.py` | `certs/ca.pem`, `server.pem`, `client_N.pem` |
| 4 | Model | `backend/src/model/` | LSTM autoencoder + RF head definitions |
| 5 | Privacy wrap | `backend/src/privacy/opacus_wrap.py` | DP-SGD-enabled optimiser/loader |
| 6 | Federated training | `backend/src/federated/{server,client}.py` | global model + `rounds.jsonl` |
| 7 | Observability API | `backend/src/api/app.py` | Flask on `:5000`, Socket.IO |
| 8 | Dashboard | `frontend/` | Vite dev server on `:5173` (proxy → `:5000`) |
| 9 | Evaluation | `backend/src/evaluation/report.py` | `/api/evaluation` JSON + HTML report |
| 10 | Docs & demo | `README.md`, this file | You're reading it |

---

## Running the system, step by step

From a fresh PowerShell shell in the project root:

```powershell
# (once) create the venv and install deps
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --timeout 120 -r requirements.txt

# (once) build the data partitions and TLS certs
$env:PYTHONPATH="backend"
python -m src.data.prepare      --config backend/configs/default.yaml
python -m src.data.partition    --config backend/configs/default.yaml
python backend/scripts/gen_certs.py --num-clients 3

# terminal 1 — Flower server
$env:PYTHONPATH="backend"
python -m src.federated.server  --config backend/configs/default.yaml

# terminals 2..4 — one Flower client each (keep each window open)
$env:PYTHONPATH="backend"
python -m src.federated.client  --config backend/configs/default.yaml --id 0
# ...and --id 1, --id 2

# terminal 5 — Flask API
$env:PYTHONPATH="backend"
python -m src.api.app           --config backend/configs/default.yaml

# terminal 6 — React dashboard
cd frontend
npm install
npm run dev   # open http://localhost:5173
```

> **Windows DP note.** On Windows, running three Opacus DP-SGD clients in
> separate PowerShell windows can trigger a `DPLSTM` backward-hook
> segfault. Workarounds (pick one):
>
> 1. Set `privacy.enabled: false` in `backend/configs/default.yaml`
>    (accuracy unchanged for a short demo; loses the ε bound).
> 2. Run the short smoke config: `--config backend/configs/smoke.yaml`.
> 3. Use Docker: `docker compose up --build` — the Linux stack doesn't
>    hit this bug and also gives you real WebSocket on the dashboard.

For populating the Alerts tab without waiting for the model to find real
attacks:

```powershell
python -m src.api.simulate_alerts --count 20
```

---

## Dashboard, tab by tab

### Overview

* **Hero panel** — one-line pitch + a progress bar showing
  `round N / total`, the current phase (`fitting` / `evaluating` /
  `aggregating`), and the number of active clients.
* **Four stat cards** — flows-seen, attacks-detected-24h (with severity
  breakdown in the hint), active-clients, training-progress (with the
  latest loss value in the hint). Each card is colour-coded (info / success
  / warning / danger) and has a subtitle clarifying the number.
* **Loss chart** — global loss per round with axis labels, formatted
  tooltip, and an empty-state message while the first round is pending.
* **Approx detection score** — a monotone proxy = `max(0, 1 − 5·loss)`
  with a dashed `target ≥ 0.80` reference line. The real F1 comes from
  Stage 9 and lives on the Evaluation tab; this chart is just a "is it
  learning?" sanity curve.

### Clients

* **Explainer card** up top so the viewer knows what the diagram means.
* **Radial SVG topology**: server in the centre with a glow and "SERVER /
  Flower aggregator" caption; clients arranged on a perfect circle,
  labelled *outside* the ring so text never overlaps a node. Status is
  colour-coded (green = online, amber = training, grey = offline), and
  training nodes get a rotating dashed ring. Little blue packets slide
  inward along each spoke to show "weight updates flowing to the server".
  Alerting clients get a red pulse ring for ~3s.
* **Tile grid** — one tile per unique client with the status badge and a
  "last seen" timestamp. Clicking a tile or a node opens a side sheet
  with per-round loss / ε / MSE for that client.
* **Dedupe**: the backend registers each client under two ids (friendly
  `client_N` + a 32-char Flower session UUID); the frontend merges them
  into one row per client.

### Alerts

* **Severity legend** inline in the header (critical / medium / low-info)
  so viewers know what the badge colours mean.
* Filters by attack type, by client, and free-text search.
* Columns: time, client, attack type, confidence %, severity badge.
  Client column auto-resolves hash UUIDs to friendly names once mappings
  are learned from the round stream.

### Evaluation

* **Per-attack metrics table** comparing `federated` vs `centralized` vs
  `local_only` models across F1 / Precision / Recall / FPR.
* **Privacy-utility curve** — ε (log scale) on the x-axis, accuracy/F1 on
  the y-axis, showing how the model degrades as we tighten the privacy
  budget. Populated after Stage 9 runs.

### Top-right chrome

* **Connection indicator (3 states)**
  * `LIVE` — green, real WebSocket up.
  * `POLLING` — amber, connected via HTTP long-polling (normal on Windows
    because Flask-SocketIO + Werkzeug can't do the WS upgrade — data
    still flows with ~1s latency).
  * `OFFLINE` — grey, Flask API isn't reachable.
* **`?` help button** — opens the welcome modal (shown automatically on
  first visit). Three bullets explaining clients → rounds → alerts.
* **Theme toggle** — dark/light.

---

## Privacy & security, explained simply

### Differential privacy (DP-SGD via Opacus)

When a client trains a batch, we:

1. **Compute a gradient for each example separately** (not the batch
   average).
2. **Clip each one to an L2 norm of 1.0** so no single example can
   dominate.
3. **Add calibrated Gaussian noise** to the sum of clipped gradients.
4. **Divide by the batch size** and take a normal optimiser step.

Over the full training run, Opacus accounts for the cumulative privacy
cost and reports an **ε (epsilon)**. Our target is ε ≈ 1.0 at δ = 1e-5.
In plain words: *"given the final model, an attacker cannot tell whether
or not any specific network flow was in the training set, with
probability bounded by what ε allows."*

This protects against **membership inference attacks**, which is the
standard threat model for medical/financial data.

### TLS-encrypted gRPC transport

Flower's client↔server traffic uses **mutual TLS**. `backend/scripts/gen_certs.py`
produces:

```
certs/
  ca.pem / ca.key          ← our demo CA
  server.pem / server.key  ← server cert signed by the CA
  client_0.pem / client_0.key
  client_1.pem / client_1.key
  client_2.pem / client_2.key
```

Every gRPC connection is rejected unless both sides present a cert signed
by our CA. No cleartext weights on the wire.

### What we don't claim

* DP here protects training data, not the model itself — an attacker who
  *steals* the final weights can still use them for inference.
* The RF classifier head is trained on labels and is not DP-wrapped.
* mTLS-gRPC protects the wire but assumes the server is trusted.

---

## Recent PR — dashboard UX overhaul

Everything below is what landed in the frontend in this round of work.

### Summary

The dashboard worked end-to-end but was hard to explain to anyone who
wasn't already familiar with federated learning. We shipped **ten UX
changes** so the dashboard is self-documenting and visually honest about
what is and isn't live.

### Changes, grouped

#### 1. Friendly names & dedupe (root-cause fix)

* The backend registers each client twice: once under the friendly id
  (`client_0`) and once under the 32-char Flower session UUID. That was
  showing **6 nodes in the topology** when there should have been 3.
* New `frontend/src/lib/friendlyName.ts` detects 32-hex-char ids and
  shortens them (`18cb3b01…a6f6 → 18cb3b…a6f6`).
* The zustand store now **learns** `hash → client_N` from every round
  payload's `metrics.client_id` field.
* New `selectMergedClientList` selector enforces a strict dedupe rule:
  if a friendly row exists, any unresolved hash twin is hidden; once a
  mapping is learned, the hash row is merged into its friendly sibling.
* Effect: topology, stat cards, alert filter dropdown, and client sheet
  all agree on exactly N rows.

#### 2. Topology replaced with a static radial SVG

* The old force-directed `react-force-graph-2d` simulation wiggled,
  overlapped labels, and was basically unreadable during a demo.
* New `frontend/src/components/TopologyGraph.tsx` draws a pure SVG:
  * Server at the exact centre with a radial-gradient glow and caption.
  * Clients evenly spaced on a circle starting at 12 o'clock (3 clients
    → equilateral triangle, 4 → square, 6 → hexagon).
  * **Labels anchored outside the orbit ring** — left / right / centre
    depending on which side of the circle each node is on — so they
    cannot overlap nodes or each other.
  * Dashed spokes + blue packets animated inward on each spoke to show
    "weight updates flowing to the server" without being distracting.
  * Training nodes get a rotating dashed ring; alerting nodes get a red
    pulse ring (unchanged).
* Bonus: dropped `react-force-graph-2d` from the runtime path and
  eliminated its "Function components cannot be given refs" warning.

#### 3. StatCard upgrade

* New `tone` prop (`info | success | warning | danger | default`)
  drives a left-border accent + icon colour.
* New `subtitle` prop for context line under the title.
* Numbers now use `tabular-nums` so they don't shift width as they grow.

#### 4. Chart improvements

* Axis labels (`Round`, `Loss`, `Score (0–1)`).
* Tooltip formatters: `"Round 12 · Loss 0.0423"` instead of raw numbers.
* Target reference line at `0.80` on the F1-proxy chart.
* Empty-state messages while the first round is still running so the
  chart never renders as a blank box.

#### 5. Hero panel on Overview

* One-paragraph elevator pitch + progress bar + current phase.
* Messaging is state-aware: "Start the Flower server…" when idle,
  "Currently *fitting* — round N of M" during training,
  "Training is complete. Open Evaluation for final metrics." when done.

#### 6. Welcome modal & help button

* New `frontend/src/components/WelcomeModal.tsx` — three bullets
  explaining clients / rounds / alerts in plain English, plus a
  mini-map of the tabs.
* Auto-shows on first visit, persists "seen" in localStorage.
* `?` icon in the top bar re-opens it on demand.

#### 7. Honest connection badge (3 states)

* Old badge said `live` even when the socket was on HTTP long-polling,
  which is misleading.
* New `ConnectionBadge.tsx` reads the socket's actual transport
  (`websocket` vs `polling`) and shows one of three states with a
  hover tooltip explaining what's happening and why.
* Backed by new `transport` state in the store, updated from the
  Socket.IO `upgrade` lifecycle event.

#### 8. Alerts-tab legend

* Inline severity legend explaining what `critical`, `medium`, and
  `low/info` map to (service-impacting / recon / benign-ish).
* Alert client_id is now always resolved to the friendly name before
  being rendered, so the filter dropdown is sensible.

#### 9. Clients-tab explainer card

* "Each dot is a federated-learning participant. The centre node is the
  Flower aggregation server — it never sees raw data, only averaged
  weight deltas. Click any client to inspect its per-round loss,
  privacy budget (ε), and reconstruction error."

#### 10. Vite + socket-client noise fix

* The Vite terminal was flooded with `[vite] ws proxy socket error:
  Error: write ECONNABORTED` because Flask-SocketIO on Werkzeug
  can't complete WebSocket upgrades on Windows.
* `frontend/src/hooks/useSocket.ts` now picks `transports: ["polling"]`
  in dev (skips the failing upgrade attempt entirely). Production
  still uses WebSocket.
* `frontend/vite.config.ts` attaches an `error` handler to the
  socket.io proxy that swallows benign `ECONNABORTED / ECONNRESET /
  EPIPE` errors.
* Added `frontend/src/vite-env.d.ts` to give TypeScript the
  `import.meta.env.DEV` types.

### Tests & types

* All 17 unit tests still pass.
* `tsc -b` is clean.
* The `TopologyGraph` test was rewritten for the pure-SVG renderer
  (no more `react-force-graph-2d` stub).
* The `AlertsFeed` test's severity assertion was narrowed to look inside
  the alert row (the legend now also contains a "critical" badge).
* `useStore` test's `beforeEach` now resets the new `transport` and
  `hashToFriendly` fields.

### Files touched

```
frontend/src/App.tsx
frontend/src/components/AlertsFeed.tsx
frontend/src/components/ClientCard.tsx
frontend/src/components/ConnectionBadge.tsx      (new)
frontend/src/components/StatCard.tsx
frontend/src/components/TopologyGraph.tsx        (full rewrite)
frontend/src/components/TrainingCharts.tsx
frontend/src/components/WelcomeModal.tsx         (new)
frontend/src/hooks/useSocket.ts
frontend/src/lib/friendlyName.ts                 (new)
frontend/src/pages/Alerts.tsx
frontend/src/pages/Clients.tsx
frontend/src/pages/Overview.tsx
frontend/src/store/useStore.ts
frontend/src/components/__tests__/AlertsFeed.test.tsx
frontend/src/components/__tests__/TopologyGraph.test.tsx
frontend/src/store/__tests__/useStore.test.ts
frontend/src/vite-env.d.ts                       (new)
frontend/vite.config.ts
```

---

## How to demo this in 5 minutes

A script you can follow almost word-for-word.

### 0:00 — Open the dashboard

Open `http://localhost:5173`. The welcome modal pops up. **Read the three
bullets aloud**: "Clients hold their own traffic. Each round they train
locally and send back only weight updates. The server averages them."
Click **Got it**.

### 0:30 — Overview tab

Point at the **hero panel**: *"We're currently in round 7 of 50, phase
'fitting'. Two of three clients are online."* Then the **stat cards**:
*"We've seen 1.2k flows, 2 attacks detected in the last 24h — both
critical. The progress card shows the loss is trending down."*

Point at the **loss chart**: *"This is the global model's reconstruction
loss. Lower = the model is better at predicting benign traffic, so
anomalies become more obvious."*

### 1:30 — Clients tab

Open it. *"This is the federation. The blue dot in the centre is the
Flower server — it never sees raw data. The three orbits are the
clients — green = online, amber = actively training. The little blue
packets flowing inward are the weight updates."*

Click a client tile → the side sheet opens. *"Here's what this client
reported at the end of each round: its local loss, its privacy budget
`ε` — how much information about its training data could have leaked —
and its mean reconstruction error."*

### 3:00 — Alerts tab

*"Every row is one detection. The model-predicted attack type is on the
left, confidence on the right. The severity badge is set server-side:
critical = DDoS or exfiltration, medium = recon, low = benign-ish."*

Filter by "DDoS" in the dropdown to show filtering works.

### 4:00 — Evaluation tab

*"This compares our federated model against two baselines — a model
trained on all data centralised (upper-bound accuracy) and each client
trained alone (lower bound). Federated lands close to centralised,
which is the money chart of the project."*

Point at the privacy-utility curve. *"As we tighten ε — give stronger
privacy — accuracy drops. This curve lets us pick an operating point."*

### 4:45 — Wrap up

*"So: three organisations collaboratively trained a useful IDS model
without ever sharing raw traffic, with a provable privacy guarantee, and
everything you just saw updated in real time from the actual Python
processes running in the background."*

---

## Known issues & workarounds

| Symptom | Cause | Fix |
| --- | --- | --- |
| `pip install` times out on `pyarrow` | Large wheel + slow mirror | `pip install --timeout 120 pyarrow` then `pip install -r requirements.txt` |
| `PYTHONPATH=backend …` "not recognized" | Bash syntax in PowerShell | `$env:PYTHONPATH="backend"; python -m …` |
| Client crashes mid-round on Windows | Opacus DPLSTM backward-hook segfault on Windows + multi-process | Set `privacy.enabled: false`, use `smoke.yaml`, or run via Docker |
| `ModuleNotFoundError: No module named 'src.federated'` | PYTHONPATH not set for this shell, or wrong cwd | Run from project root, set `$env:PYTHONPATH="backend"` on the same line |
| `ImportError: attempted relative import with no known parent package` in `simulate_alerts.py` | Invoked as a file path | Use `python -m src.api.simulate_alerts` instead |
| `[vite] ws proxy socket error: write ECONNABORTED` | Flask-SocketIO on Werkzeug can't upgrade WS on Windows | Already handled — dev socket is polling-only and the Vite proxy swallows these |
| Connection badge stays on `POLLING` | Same as above | Cosmetic; data still flows. Run in Docker for true WebSocket. |
| Dashboard shows `ERR_NETWORK_CHANGED` | Wi-Fi reconnect | Browser issue, refresh the page |
| Duplicate clients in topology | Backend double-registers friendly + hash id | Handled — frontend dedupes in `selectMergedClientList` |

---

## File map & who-does-what

```
federated-ids/
├── README.md                        full setup manual
├── EXPLAIN.md                       this file (story / explanation)
├── docker-compose.yml               production-ish local stack
├── requirements.txt                 Python deps
│
├── backend/
│   ├── configs/
│   │   ├── default.yaml             full run (50 rounds, DP on)
│   │   └── smoke.yaml               fast sanity run (3 rounds)
│   ├── scripts/
│   │   └── gen_certs.py             CA + server + per-client certs
│   └── src/
│       ├── data/          ← Stage 1-2: ingest & non-IID partition
│       ├── model/         ← Stage 4: LSTM autoencoder + RF head
│       ├── privacy/       ← Stage 5: Opacus DP-SGD wrapper
│       ├── federated/     ← Stage 6: Flower server + client
│       ├── detection/     ← online inference pipeline
│       ├── evaluation/    ← Stage 9: offline report
│       └── api/           ← Stage 7: Flask + Socket.IO
│
├── frontend/                        ← Stage 8: React dashboard
│   ├── vite.config.ts
│   ├── package.json
│   └── src/
│       ├── App.tsx                  shell + routing
│       ├── pages/                   Overview / Clients / Alerts / Evaluation
│       ├── components/
│       │   ├── TopologyGraph.tsx    radial SVG topology
│       │   ├── StatCard.tsx
│       │   ├── TrainingCharts.tsx
│       │   ├── AlertsFeed.tsx
│       │   ├── MetricsTable.tsx
│       │   ├── ClientCard.tsx
│       │   ├── ConnectionBadge.tsx  live / polling / offline indicator
│       │   ├── WelcomeModal.tsx     first-run explainer
│       │   └── ui/                  shadcn primitives
│       ├── hooks/
│       │   ├── useSocket.ts         wires Socket.IO events into the store
│       │   ├── useTrainingStream.ts REST + socket for rounds
│       │   ├── useClientsStream.ts  REST + socket for clients
│       │   └── useAlertsStream.ts   REST + socket for alerts
│       ├── store/useStore.ts        single zustand store + selectors
│       └── lib/
│           ├── api.ts               axios client + TypeScript types
│           └── friendlyName.ts      hash-id → client_N helper
│
├── data/
│   ├── clean/                       cleaned CSVs
│   ├── partitions/                  per-client parquet
│   └── runs/<id>/                   rounds.jsonl + model snapshots
└── certs/                           TLS material produced by gen_certs.py
```

---

## Glossary of acronyms

| Term | Meaning |
| --- | --- |
| **IDS** | Intrusion Detection System |
| **FL** | Federated Learning |
| **FedAvg** | Federated Averaging — weighted mean of client weight updates |
| **DP** | Differential Privacy |
| **DP-SGD** | Differentially-Private Stochastic Gradient Descent |
| **ε (epsilon)** | Privacy budget; lower = more private |
| **δ (delta)** | Failure probability of the ε bound |
| **LSTM** | Long Short-Term Memory (recurrent neural net) |
| **AE** | Autoencoder (learns to reconstruct its input) |
| **RF** | Random Forest |
| **mTLS** | Mutual Transport Layer Security — both sides present certs |
| **MSE** | Mean Squared Error |
| **F1** | Harmonic mean of precision and recall |
| **FPR** | False Positive Rate |
| **CICIDS-2017** | Canadian Institute for Cybersecurity IDS dataset, 2017 |
| **non-IID** | Not independently & identically distributed — real-world data is like this |
| **Dirichlet(α)** | Distribution used to split data unevenly across clients; smaller α = more skewed |
| **HMR** | Hot Module Replacement (Vite's live-reload) |
| **SPA** | Single-Page Application |

---

*Maintained alongside `README.md`. If you change the pipeline, update
both.*
