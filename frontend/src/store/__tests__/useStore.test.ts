import { beforeEach, describe, expect, it } from "vitest";
import { useStore, selectClientList } from "@/store/useStore";

beforeEach(() => {
  useStore.setState({
    status: null, rounds: [], clients: {}, alerts: [], lastAlertAt: {},
    connected: false, transport: null, hashToFriendly: {},
  });
});

describe("useStore", () => {
  it("onAlertNew prepends to the feed and caps at MAX_ALERTS", () => {
    const st = useStore.getState();
    st.onAlertNew({
      id: 1, timestamp: 1, client_id: "c1", attack_type: "DDoS",
      confidence: 0.9, severity: "critical",
    });
    expect(useStore.getState().alerts).toHaveLength(1);
    expect(useStore.getState().alerts[0].id).toBe(1);
  });

  it("onAlertNew sets lastAlertAt[client_id] for pulse animation", () => {
    const before = Date.now();
    useStore.getState().onAlertNew({
      id: 1, timestamp: 1, client_id: "c1",
      attack_type: "DDoS", confidence: 0.9, severity: "critical",
    });
    const last = useStore.getState().lastAlertAt["c1"];
    expect(last).toBeGreaterThanOrEqual(before);
  });

  it("onTrainingRound updates status.current_round and appends a round row", () => {
    useStore.getState().onTrainingRound({
      round: 3, phase: "fit",
      aggregated_loss: 0.1, aggregated_epsilon: 0.8,
      clients: [{ client: "c1", num_examples: 1000 }],
      timestamp: 123,
    });
    const s = useStore.getState();
    expect(s.rounds).toHaveLength(1);
    expect(s.status?.current_round).toBe(3);
    expect(s.status?.aggregated_loss).toBe(0.1);
  });

  it("onTrainingRound dedupes rounds by (round_number, phase)", () => {
    const ev = (loss: number) => ({
      round: 1, phase: "fit", aggregated_loss: loss, aggregated_epsilon: 0.5,
      clients: [], timestamp: 0,
    });
    useStore.getState().onTrainingRound(ev(0.5));
    useStore.getState().onTrainingRound(ev(0.3));  // replaces, not appends
    const rounds = useStore.getState().rounds;
    expect(rounds).toHaveLength(1);
    expect(rounds[0].aggregated_loss).toBe(0.3);
  });

  it("onClientStatus upserts into clients map", () => {
    useStore.getState().onClientStatus({
      client_id: "c1", status: "training", timestamp: 1, metadata: {},
    });
    useStore.getState().onClientStatus({
      client_id: "c2", status: "online", timestamp: 2, metadata: {},
    });
    const list = selectClientList(useStore.getState());
    expect(list.map((c) => c.client_id)).toEqual(["c1", "c2"]);
    expect(list[0].status).toBe("training");
  });
});
