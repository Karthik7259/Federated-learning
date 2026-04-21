import { AlertsFeed } from "@/components/AlertsFeed";
import { useAlertsStream } from "@/hooks/useAlertsStream";
import { useClientsStream } from "@/hooks/useClientsStream";
import { selectMergedClientList, useStore } from "@/store/useStore";

export default function AlertsPage() {
  const { alerts } = useAlertsStream();
  useClientsStream();
  const clients = useStore(selectMergedClientList);
  return <AlertsFeed alerts={alerts} knownClients={clients.map((c) => c.client_id)} />;
}
