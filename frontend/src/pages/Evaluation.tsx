import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { MetricsTable, PrivacyUtilityChart } from "@/components/MetricsTable";
import type { PerAttackRow, PrivacyPoint } from "@/components/MetricsTable";

// Stage 9 will write a JSON manifest alongside the HTML report;
// until that exists we render an empty state gracefully.
interface EvalPayload {
  per_attack: PerAttackRow[];
  privacy_sweep: PrivacyPoint[];
}

async function getEvalReport(): Promise<EvalPayload> {
  try {
    const r = await api.get<EvalPayload>("/api/evaluation");
    return r.data;
  } catch {
    return { per_attack: [], privacy_sweep: [] };
  }
}

export default function Evaluation() {
  const q = useQuery({ queryKey: ["eval-report"], queryFn: getEvalReport });
  const data = q.data ?? { per_attack: [], privacy_sweep: [] };
  return (
    <div className="space-y-6">
      <MetricsTable rows={data.per_attack} />
      {data.privacy_sweep.length > 0 && <PrivacyUtilityChart points={data.privacy_sweep} />}
    </div>
  );
}
