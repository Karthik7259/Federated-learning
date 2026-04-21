import { useQuery } from "@tanstack/react-query";
import { useEffect } from "react";
import { getClients } from "@/lib/api";
import { selectClientList, useStore } from "@/store/useStore";

export function useClientsStream() {
  const setClients = useStore((s) => s.setClients);
  const clients = useStore(selectClientList);

  const q = useQuery({
    queryKey: ["clients"],
    queryFn: getClients,
    refetchOnWindowFocus: false,
    refetchInterval: 20_000,
  });

  useEffect(() => { if (q.data) setClients(q.data); }, [q.data, setClients]);
  return { clients, loading: q.isLoading };
}
