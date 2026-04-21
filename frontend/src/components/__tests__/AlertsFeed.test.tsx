import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { AlertsFeed } from "@/components/AlertsFeed";
import type { AlertRow } from "@/lib/api";

function makeAlert(over: Partial<AlertRow> = {}): AlertRow {
  return {
    id: 1, timestamp: Date.now() / 1000,
    client_id: "client_0", attack_type: "DDoS",
    confidence: 0.93, severity: "critical",
    source_seq: null, ...over,
  };
}

describe("AlertsFeed", () => {
  it("renders one row per alert", () => {
    const alerts = [makeAlert({ id: 1 }), makeAlert({ id: 2, attack_type: "PortScan", severity: "medium" })];
    render(<AlertsFeed alerts={alerts} />);
    const row1 = screen.getByTestId("alert-row-1");
    const row2 = screen.getByTestId("alert-row-2");
    expect(within(row1).getByText("DDoS")).toBeInTheDocument();
    expect(within(row2).getByText("PortScan")).toBeInTheDocument();
  });

  it("filters by attack type via select", async () => {
    const alerts = [
      makeAlert({ id: 1, attack_type: "DDoS" }),
      makeAlert({ id: 2, attack_type: "PortScan" }),
    ];
    render(<AlertsFeed alerts={alerts} />);
    const user = userEvent.setup();
    await user.selectOptions(
      screen.getByLabelText("Filter by attack type"),
      "DDoS",
    );
    expect(screen.getByTestId("alert-row-1")).toBeInTheDocument();
    expect(screen.queryByTestId("alert-row-2")).not.toBeInTheDocument();
  });

  it("shows empty-state message when filters match nothing", async () => {
    const alerts = [makeAlert({ id: 1, attack_type: "DDoS" })];
    render(<AlertsFeed alerts={alerts} />);
    const user = userEvent.setup();
    await user.selectOptions(
      screen.getByLabelText("Filter by attack type"),
      "DDoS",
    );
    await user.type(screen.getByLabelText("Search alerts"), "noSuchThing");
    expect(screen.getByText(/No alerts match/i)).toBeInTheDocument();
  });

  it("renders severity as a Badge", () => {
    render(<AlertsFeed alerts={[makeAlert({ severity: "critical" })]} />);
    // The severity-legend also contains a "critical" badge, so look for
    // the one that lives inside the alert row.
    const row = screen.getByTestId("alert-row-1");
    const badge = within(row).getByText("critical");
    expect(badge).toBeInTheDocument();
    expect(badge.className.toLowerCase()).toMatch(/red|critical/);
  });
});
