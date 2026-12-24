import { useState } from "react";
import { api } from "./api";

interface VideoImportPanelProps {
  onImported: () => void;
}

export function VideoImportPanel({ onImported }: VideoImportPanelProps) {
  const [open, setOpen] = useState(false);
  const [path, setPath] = useState("");
  const [everyNth, setEveryNth] = useState(25);
  const [maxFrames, setMaxFrames] = useState<string>("");
  const [folder, setFolder] = useState("");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");

  async function submit() {
    if (!path.trim()) return;
    setBusy(true);
    setStatus("Extracting frames…");
    try {
      const res = await api.importVideo(path.trim(), everyNth, maxFrames ? Number(maxFrames) : null, folder.trim());
      setStatus(`Extracted ${res.extracted} frames, added ${res.inserted} new images`);
      onImported();
    } catch (err) {
      setStatus(`Failed: ${err}`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="video-import">
      <button className="team-toggle" onClick={() => setOpen((o) => !o)}>
        Import video {open ? "▲" : "▼"}
      </button>
      {open && (
        <div className="team-body">
          <label>
            Video path
            <input
              placeholder="/Users/me/Desktop/clip.mp4"
              value={path}
              onChange={(e) => setPath(e.target.value)}
            />
          </label>
          <label>
            Every Nth frame
            <input type="number" min={1} value={everyNth} onChange={(e) => setEveryNth(Number(e.target.value))} />
          </label>
          <label>
            Max frames (optional)
            <input
              type="number"
              min={1}
              placeholder="no limit"
              value={maxFrames}
              onChange={(e) => setMaxFrames(e.target.value)}
            />
          </label>
          <label>
            Folder (optional — defaults to video filename)
            <input
              placeholder="e.g. merici_jizda_1_1000"
              value={folder}
              onChange={(e) => setFolder(e.target.value)}
            />
          </label>
          <button disabled={busy} onClick={submit}>
            Extract frames
          </button>
          {status && <p className="team-status">{status}</p>}
        </div>
      )}
    </div>
  );
}
