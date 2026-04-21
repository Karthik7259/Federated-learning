import { useState } from "react";
import { Info } from "lucide-react";
import { TopologyGraph } from "@/components/TopologyGraph";
import { ClientSheet, ClientTile } from "@/components/ClientCard";
import {
  Card, CardDescription, CardHeader, CardTitle,
} from "@/components/ui/card";
import { useClientsStream } from "@/hooks/useClientsStream";
import { selectMergedClientList, useStore } from "@/store/useStore";

export default function Clients() {
  useClientsStream(); // populates the store
  const clients = useStore(selectMergedClientList);
  const [selected, setSelected] = useState<string | null>(null);

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Info className="h-4 w-4 text-primary" />
            What you're looking at
          </CardTitle>
          <CardDescription>
            Each dot is a federated-learning participant. The center node is the
            Flower aggregation server — it never sees raw data, only averaged
            weight deltas. Click any client to inspect its per-round loss,
            privacy budget (ε), and reconstruction error.
          </CardDescription>
        </CardHeader>
      </Card>

      <TopologyGraph clients={clients} onClientClick={setSelected} />

      <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
        {clients.map((c) => (
          <button
            key={c.client_id}
            onClick={() => setSelected(c.client_id)}
            className="text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring rounded-lg"
          >
            <ClientTile client={c} />
          </button>
        ))}
        {clients.length === 0 && (
          <p className="text-sm text-muted-foreground">
            No clients have reported yet. Start the Flower clients and they'll
            appear here within a few seconds.
          </p>
        )}
      </div>

      <ClientSheet clientId={selected} onOpenChange={(o) => !o && setSelected(null)} />
    </div>
  );
}
