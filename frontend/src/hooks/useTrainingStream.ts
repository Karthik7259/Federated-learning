import { useQuery } from "@tanstack/react-query";
import { useEffect } from "react";
import { getRounds, getTrainingStatus } from "@/lib/api";
import { useStore } from "@/store/useStore";

/** Merge initial REST state into zustand, then let useSocket take over for live updates. */
export function useTrainingStream() {
  const setStatus = useStore((s) => s.setStatus);
  const setRounds = useStore((s) => s.setRounds);

  const statusQ = useQuery({
    queryKey: ["training-status"],
    queryFn: getTrainingStatus,
    refetchOnWindowFocus: false,
    refetchInterval: 15_000,   // safety net in case socket drops
  });

  const roundsQ = useQuery({
    queryKey: ["rounds"],
    queryFn: () => getRounds(200),
    refetchOnWindowFocus: false,
    refetchInterval: 30_000,
  });

  useEffect(() => { if (statusQ.data) setStatus(statusQ.data); }, [statusQ.data, setStatus]);
  useEffect(() => { if (roundsQ.data) setRounds(roundsQ.data); }, [roundsQ.data, setRounds]);

  return {
    status: useStore((s) => s.status),
    rounds: useStore((s) => s.rounds),
    loading: statusQ.isLoading || roundsQ.isLoading,
  };
}
