import { NavLink, Route, Routes } from "react-router-dom";
import { Moon, Shield, Sun } from "lucide-react";
import { ThemeProvider, useTheme } from "@/components/ThemeProvider";
import { Button } from "@/components/ui/button";
import { ConnectionBadge } from "@/components/ConnectionBadge";
import { WelcomeButton } from "@/components/WelcomeModal";
import { useSocket } from "@/hooks/useSocket";
import Overview from "@/pages/Overview";
import Clients from "@/pages/Clients";
import AlertsPage from "@/pages/Alerts";
import Evaluation from "@/pages/Evaluation";

const navCls = ({ isActive }: { isActive: boolean }) =>
  `px-3 py-2 rounded-md text-sm font-medium transition-colors ${
    isActive ? "bg-primary text-primary-foreground" : "hover:bg-accent"
  }`;

function ThemeToggle() {
  const { theme, toggle } = useTheme();
  return (
    <Button variant="ghost" size="icon" onClick={toggle} aria-label="Toggle theme">
      {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
    </Button>
  );
}

function Shell() {
  useSocket();
  return (
    <div className="min-h-screen">
      <header className="border-b bg-card">
        <div className="container flex items-center h-14 gap-6">
          <div className="flex items-center gap-2 font-semibold">
            <Shield className="h-4 w-4 text-primary" />
            Federated IDS
          </div>
          <nav className="flex gap-2">
            <NavLink to="/"           end className={navCls}>Overview</NavLink>
            <NavLink to="/clients"        className={navCls}>Clients</NavLink>
            <NavLink to="/alerts"         className={navCls}>Alerts</NavLink>
            <NavLink to="/evaluation"     className={navCls}>Evaluation</NavLink>
          </nav>
          <div className="ml-auto flex items-center gap-3">
            <ConnectionBadge />
            <WelcomeButton />
            <ThemeToggle />
          </div>
        </div>
      </header>
      <main className="container py-6">
        <Routes>
          <Route path="/"           element={<Overview />} />
          <Route path="/clients"    element={<Clients />} />
          <Route path="/alerts"     element={<AlertsPage />} />
          <Route path="/evaluation" element={<Evaluation />} />
        </Routes>
      </main>
    </div>
  );
}

export default function App() {
  return (
    <ThemeProvider defaultTheme="dark">
      <Shell />
    </ThemeProvider>
  );
}
