import { useEffect, useState } from "react";
import { api } from "./api";
import type { StatsResponse } from "./types";

export function TeamPanel() {
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [usernames, setUsernames] = useState("");
  const [status, setStatus] = useState("");
  const [open, setOpen] = useState(false);

  function refresh() {
    api.stats().then(setStats).catch(() => {});
  }

  useEffect(() => {
    if (open) refresh();
  }, [open]);

  async function distribute() {
    const names = usernames
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    if (names.length === 0) return;
    const res = await api.distribute(names, true);
    setStatus(`Assigned ${res.distributed} unassigned images across ${names.length} people`);
    refresh();
  }

  return (
    <div className="team-panel">
      <button className="team-toggle" onClick={() => setOpen((o) => !o)}>
        Team {open ? "▲" : "▼"}
      </button>
      {open && (
        <div className="team-body">
          <h3>Progress</h3>
          {stats ? (
            <>
              <table className="stats-table">
                <tbody>
                  {Object.entries(stats.by_status).map(([status_, count]) => (
                    <tr key={status_}>
                      <td>{status_}</td>
                      <td>{count}</td>
                    </tr>
                  ))}
                  <tr className="stats-total">
                    <td>total</td>
                    <td>{stats.total_images}</td>
                  </tr>
                </tbody>
              </table>

              <h3>Queue by assignee</h3>
              <table className="stats-table">
                <tbody>
                  {Object.entries(stats.queue_by_assignee).map(([name, counts]) => (
                    <tr key={name}>
                      <td>{name}</td>
                      <td>{Object.values(counts).reduce((a, b) => a + b, 0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>

              <h3>Completed by annotator</h3>
              <table className="stats-table">
                <tbody>
                  {Object.entries(stats.completed_by_annotator).map(([name, counts]) => (
                    <tr key={name}>
                      <td>{name}</td>
                      <td>{counts.annotated ?? 0}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          ) : (
            <p>loading…</p>
          )}

          <h3>Distribute unassigned</h3>
          <input placeholder="anna, petr, ..." value={usernames} onChange={(e) => setUsernames(e.target.value)} />
          <button onClick={distribute}>Distribute</button>
          {status && <p className="team-status">{status}</p>}
        </div>
      )}
    </div>
  );
}
