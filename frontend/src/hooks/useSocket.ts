import { useEffect, useRef } from "react";
import { io, Socket } from "socket.io-client";
import { useStore } from "@/store/useStore";

// One socket per React tree; keep it in a module-level ref so HMR / re-mounts
// don't open multiple connections.
let globalSocket: Socket | null = null;

export function getSocket(): Socket {
  if (globalSocket) return globalSocket;
  // In dev we run Flask-SocketIO on Werkzeug's dev server (Windows),
  // which can't handle WebSocket upgrades — every attempt produces a
  // `write ECONNABORTED` in the Vite proxy log. Sticking to polling
  // avoids the failing upgrade entirely; the dashboard still gets
  // real-time events with a ~1s poll cadence, which is invisible to
  // the user. In production (docker + nginx + eventlet), we allow
  // the upgrade so you get a proper WebSocket.
  const isDev = import.meta.env.DEV;
  globalSocket = io({
    transports: isDev ? ["polling"] : ["websocket", "polling"],
    upgrade: !isDev,
    autoConnect: true,
  });
  return globalSocket;
}

function currentTransport(sock: Socket): "websocket" | "polling" | null {
  // engine.io exposes the transport name on the connection object.
  // The types aren't great here, so we defensively cast.
  const name = (sock as unknown as {
    io?: { engine?: { transport?: { name?: string } } };
  }).io?.engine?.transport?.name;
  if (name === "websocket" || name === "polling") return name;
  return null;
}

/** Connect once, wire all three app-level socket events into the zustand store. */
export function useSocket() {
  const setConnected   = useStore((s) => s.setConnected);
  const setTransport   = useStore((s) => s.setTransport);
  const onTrainingRound = useStore((s) => s.onTrainingRound);
  const onAlertNew      = useStore((s) => s.onAlertNew);
  const onClientStatus  = useStore((s) => s.onClientStatus);
  const bound = useRef(false);

  useEffect(() => {
    if (bound.current) return;
    bound.current = true;

    const sock = getSocket();
    const syncTransport = () => setTransport(currentTransport(sock));

    const onConnect = () => {
      setConnected(true);
      syncTransport();
      // Socket.IO upgrades from polling -> websocket after handshake;
      // listen for that so the badge flips from POLLING to LIVE honestly.
      const engine = (sock as unknown as { io?: { engine?: {
        on: (ev: string, cb: () => void) => void;
      } } }).io?.engine;
      engine?.on("upgrade", syncTransport);
    };
    const onDisconnect = () => {
      setConnected(false);
      setTransport(null);
    };

    sock.on("connect", onConnect);
    sock.on("disconnect", onDisconnect);
    sock.on("training:round", onTrainingRound);
    sock.on("alert:new", onAlertNew);
    sock.on("client:status", onClientStatus);

    if (sock.connected) {
      setConnected(true);
      syncTransport();
    }

    return () => {
      sock.off("connect", onConnect);
      sock.off("disconnect", onDisconnect);
      sock.off("training:round", onTrainingRound);
      sock.off("alert:new", onAlertNew);
      sock.off("client:status", onClientStatus);
    };
  }, [setConnected, setTransport, onTrainingRound, onAlertNew, onClientStatus]);
}
