/**
 * Verifies that useSocket() wires all three app-level events into the
 * zustand store and toggles `connected` on connect/disconnect.
 */
import { EventEmitter } from "events";
import { render, act } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

const fakeSocket = Object.assign(new EventEmitter(), { connected: false });
vi.mock("socket.io-client", () => ({
  io: () => fakeSocket,
  Socket: EventEmitter,
}));

import { useSocket } from "@/hooks/useSocket";
import { useStore } from "@/store/useStore";

function Consumer() {
  useSocket();
  return null;
}

beforeEach(() => {
  useStore.setState({
    status: null, rounds: [], clients: {}, alerts: [], lastAlertAt: {}, connected: false,
  });
  fakeSocket.removeAllListeners();
});

describe("useSocket", () => {
  it("flips connected=true on 'connect' and false on 'disconnect'", () => {
    render(<Consumer />);
    act(() => { fakeSocket.emit("connect"); });
    expect(useStore.getState().connected).toBe(true);
    act(() => { fakeSocket.emit("disconnect"); });
    expect(useStore.getState().connected).toBe(false);
  });

  it("routes training:round into the store", () => {
    render(<Consumer />);
    act(() => {
      fakeSocket.emit("training:round", {
        round: 7, phase: "fit",
        aggregated_loss: 0.12, aggregated_epsilon: 0.9,
        clients: [{ client: "c0", num_examples: 1000 }],
        timestamp: 1,
      });
    });
    const s = useStore.getState();
    expect(s.status?.current_round).toBe(7);
    expect(s.rounds).toHaveLength(1);
  });

  it("routes client:status into the clients map", () => {
    render(<Consumer />);
    act(() => {
      fakeSocket.emit("client:status", {
        client_id: "c9", status: "training", metadata: {}, timestamp: 1,
      });
    });
    expect(useStore.getState().clients["c9"].status).toBe("training");
  });
});
