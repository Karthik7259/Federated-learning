import { useEffect, useState } from "react";
import { HelpCircle, ShieldCheck, Users, Zap } from "lucide-react";
import { Button } from "@/components/ui/button";

const STORAGE_KEY = "fids.welcomeSeen.v1";

/** Floating help button + first-run modal that explains the demo. */
export function WelcomeButton() {
  const [open, setOpen] = useState(false);

  useEffect(() => {
    try {
      if (!localStorage.getItem(STORAGE_KEY)) setOpen(true);
    } catch {
      /* localStorage may be unavailable in private mode */
    }
  }, []);

  const close = () => {
    try { localStorage.setItem(STORAGE_KEY, "1"); } catch { /* ignore */ }
    setOpen(false);
  };

  return (
    <>
      <Button
        variant="ghost"
        size="icon"
        aria-label="How this demo works"
        onClick={() => setOpen(true)}
      >
        <HelpCircle className="h-4 w-4" />
      </Button>
      {open && <WelcomeDialog onClose={close} />}
    </>
  );
}

function WelcomeDialog({ onClose }: { onClose: () => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="welcome-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-background/70 backdrop-blur-sm p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-xl rounded-lg border bg-card p-6 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start gap-3">
          <div className="rounded-md bg-primary/10 p-2">
            <ShieldCheck className="h-5 w-5 text-primary" />
          </div>
          <div className="flex-1">
            <h2 id="welcome-title" className="text-lg font-semibold">
              Welcome to the Federated IDS dashboard
            </h2>
            <p className="mt-1 text-sm text-muted-foreground">
              This tool trains a network-intrusion-detection model across multiple
              simulated machines — without any of them sharing their raw traffic.
            </p>
          </div>
        </div>

        <ol className="mt-5 space-y-3 text-sm">
          <li className="flex gap-3">
            <Users className="mt-0.5 h-4 w-4 shrink-0 text-sky-400" />
            <div>
              <strong>Clients</strong> each hold a slice of a labelled traffic
              dataset. They train an LSTM-autoencoder <em>locally</em>.
            </div>
          </li>
          <li className="flex gap-3">
            <Zap className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
            <div>
              <strong>Rounds</strong>: the Flower server sends out the current
              model, each client trains for a few epochs, then sends back only
              weight updates. The server averages them (FedAvg).
            </div>
          </li>
          <li className="flex gap-3">
            <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
            <div>
              <strong>Alerts</strong>: once a client's reconstruction error
              crosses its threshold, it classifies the flow and emits an alert
              to the API. Those show up live on the Alerts tab.
            </div>
          </li>
        </ol>

        <div className="mt-5 rounded-md border bg-muted/40 p-3 text-xs text-muted-foreground">
          <strong className="text-foreground">Tabs:</strong>{" "}
          <span className="font-mono">Overview</span> = training at a glance ·{" "}
          <span className="font-mono">Clients</span> = who is connected + topology ·{" "}
          <span className="font-mono">Alerts</span> = live detections ·{" "}
          <span className="font-mono">Evaluation</span> = final metrics (after Stage 9 runs).
        </div>

        <div className="mt-5 flex justify-end gap-2">
          <Button variant="ghost" onClick={onClose}>Skip</Button>
          <Button onClick={onClose}>Got it</Button>
        </div>
      </div>
    </div>
  );
}
