/**
 * Integration test: simulates a Socket.IO `alert:new` event hitting the
 * zustand store, and asserts the AlertsFeed re-renders with the new row.
 *
 * We mock `socket.io-client` with a tiny EventEmitter so we can trigger
 * events synchronously and stay deterministic.
 */
import { EventEmitter } from "events";
import { render, screen, act, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// --------------- mock socket.io-client --------------------------------------
type FakeSocket = EventEmitter & { connected: boolean };
const fakeSocket: FakeSocket = Object.assign(new EventEmitter(), { connected: false });
// Guard against the real client being used.
vi.mock("socket.io-client", () => ({
  io: () => fakeSocket,
  Socket: EventEmitter,
}));

// AFTER the mock is declared, import modules that depend on socket.io.
import { AlertsFeed } from "@/components/AlertsFeed";
import { useSocket } from "@/hooks/useSocket";
import { useStore } from "@/store/useStore";

// Minimal harness component that mirrors what pages do: wires the socket,
// subscribes to store.alerts, and renders the feed.
function Harness() {
  useSocket();
  const alerts = useStore((s) => s.alerts);
  return <AlertsFeed alerts={alerts} />;
}

// Reset store + socket between tests so the global socket in useSocket.ts
// doesn't bleed state across cases.
beforeEach(() => {
  useStore.setState({
    status: null, rounds: [], clients: {}, alerts: [], lastAlertAt: {}, connected: false,
  });
  fakeSocket.removeAllListeners();
  fakeSocket.connected = true;
});
afterEach(() => {
  fakeSocket.removeAllListeners();
});

describe("AlertsFeed live updates", () => {
  it("renders a new row when a socket.io alert:new event fires", async () => {
    render(<Harness />);
    // Empty state initially.
    expect(screen.getByText(/No alerts match/i)).toBeInTheDocument();

    act(() => {
      fakeSocket.emit("alert:new", {
        id: 101,
        timestamp: Date.now() / 1000,
        client_id: "client_2",
        attack_type: "DDoS",
        confidence: 0.97,
        severity: "critical",
      });
    });

    const row = await screen.findByTestId("alert-row-101");
    expect(within(row).getByText("DDoS")).toBeInTheDocument();
    expect(within(row).getByText("client_2")).toBeInTheDocument();
    expect(within(row).getByText("critical")).toBeInTheDocument();
  });

  it("prepends subsequent alerts so the feed stays newest-first", async () => {
    render(<Harness />);
    act(() => {
      fakeSocket.emit("alert:new", {
        id: 1, timestamp: 1, client_id: "c0",
        attack_type: "PortScan", confidence: 0.5, severity: "medium",
      });
      fakeSocket.emit("alert:new", {
        id: 2, timestamp: 2, client_id: "c1",
        attack_type: "DDoS", confidence: 0.9, severity: "critical",
      });
    });
    await screen.findByTestId("alert-row-2");

    // Confirm both rows exist + order: alert-row-2 appears BEFORE alert-row-1 in the DOM.
    const row1 = screen.getByTestId("alert-row-1");
    const row2 = screen.getByTestId("alert-row-2");
    expect(row2.compareDocumentPosition(row1) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("marks the corresponding client for pulse animation in lastAlertAt", () => {
    render(<Harness />);
    const before = Date.now();
    act(() => {
      fakeSocket.emit("alert:new", {
        id: 5, timestamp: 1, client_id: "client_1",
        attack_type: "Botnet", confidence: 0.85, severity: "high",
      });
    });
    const last = useStore.getState().lastAlertAt["client_1"];
    expect(last).toBeGreaterThanOrEqual(before);
  });
});
