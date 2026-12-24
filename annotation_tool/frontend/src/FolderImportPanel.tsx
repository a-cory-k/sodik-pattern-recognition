import { useState } from "react";
import { api } from "./api";

interface FolderImportPanelProps {
  onImported: () => void;
}

export function FolderImportPanel({ onImported }: FolderImportPanelProps) {
  const [open, setOpen] = useState(false);
  const [path, setPath] = useState("");
  const [folder, setFolder] = useState("");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");

  async function submit() {
    if (!path.trim()) return;
    setBusy(true);
    setStatus("Importing…");
    try {
      const res = await api.importFolder(path.trim(), folder.trim());
      setStatus(
        `Added ${res.inserted} image(s) to "${res.folder}"` +
          (res.skipped_existing ? `, ${res.skipped_existing} already imported` : "") +
          (res.skipped_name_collision ? `, ${res.skipped_name_collision} skipped (filename collision)` : ""),
      );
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
        Import image folder {open ? "▲" : "▼"}
      </button>
      {open && (
        <div className="team-body">
          <label>
            Folder path
            <input
              placeholder="/Users/me/Desktop/some_frames"
              value={path}
              onChange={(e) => setPath(e.target.value)}
            />
          </label>
          <label>
            Folder name (optional — defaults to directory name)
            <input
              placeholder="e.g. merici_jizda_1_1000"
              value={folder}
              onChange={(e) => setFolder(e.target.value)}
            />
          </label>
          <button disabled={busy} onClick={submit}>
            Import images
          </button>
          {status && <p className="team-status">{status}</p>}
        </div>
      )}
    </div>
  );
}
