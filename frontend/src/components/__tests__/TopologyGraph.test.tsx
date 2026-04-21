import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { TopologyGraph } from "@/components/TopologyGraph";

describe("TopologyGraph", () => {
  it("renders one server node + one node per client", () => {
    const clients = [
      { client_id: "client_0", status: "online",   last_seen: null },
      { client_id: "client_1", status: "training", last_seen: null },
      { client_id: "client_2", status: "offline",  last_seen: null },
    ];
    render(<TopologyGraph clients={clients} />);
    // 3 clients + 1 server = 4 nodes reported on the wrapper.
    const wrap = screen.getByTestId("topology-graph");
    expect(wrap.getAttribute("data-node-count")).toBe("4");
    expect(screen.getByText("client_0")).toBeInTheDocument();
    expect(screen.getByText("client_1")).toBeInTheDocument();
    expect(screen.getByText("client_2")).toBeInTheDocument();
    expect(screen.getByText("SERVER")).toBeInTheDocument();
  });

  it("handles the empty-clients case gracefully", () => {
    render(<TopologyGraph clients={[]} />);
    const wrap = screen.getByTestId("topology-graph");
    expect(wrap.getAttribute("data-node-count")).toBe("1");
    expect(screen.getByText(/Waiting for clients/i)).toBeInTheDocument();
  });
});
