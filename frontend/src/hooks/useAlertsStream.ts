import { useQuery } from "@tanstack/react-query";
import { useEffect } from "react";
import { getAlerts } from "@/lib/api";
import { useStore } from "@/store/useStore";

/** Seed the alerts feed from REST, then rely on socket push for new ones. */
export function useAlertsStream() {
  const setAlerts = useStore((s) => s.setAlerts);
  const alerts = useStore((s) => s.alerts);

  const q = useQuery({
    queryKey: ["alerts"],
    queryFn: () => getAlerts({ limit: 200 }),
    refetchOnWindowFocus: false,
  });

  useEffect(() => {
    if (q.data) setAlerts(q.data);
  }, [q.data, setAlerts]);

  return { alerts, loading: q.isLoading };
}
