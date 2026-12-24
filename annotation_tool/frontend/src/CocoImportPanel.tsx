import { useState } from "react";
import { api } from "./api";

interface CocoImportPanelProps {
  onImported: () => void;
}

export function CocoImportPanel({ onImported }: CocoImportPanelProps) {
  const [open, setOpen] = useState(false);
  const [path, setPath] = useState("");
  const [overwrite, setOverwrite] = useState(false);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");

  async function submit() {
    if (!path.trim()) return;
    setBusy(true);
    setStatus("Matching images and importing annotations…");
    try {
      const res = await api.importCoco(path.trim(), overwrite);
      const parts = [
        `${res.matched_images} image(s) matched`,
        `${res.imported_annotations} annotations imported`,
        `${res.unmatched_images} unmatched`,
        `${res.skipped_existing} skipped (already annotated)`,
      ];
      if (res.unmatched_categories.length > 0) {
        parts.push(`unknown categories: ${res.unmatched_categories.join(", ")}`);
      }
      setStatus(parts.join(" · "));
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
        Import COCO ground truth {open ? "▲" : "▼"}
      </button>
      {open && (
        <div className="team-body">
          <p className="team-hint">
            Brings in a pre-existing COCO annotations file, matching by image filename instead of
            re-annotating from scratch.
          </p>
          <label>
            COCO JSON path
            <input
              placeholder="/path/to/coco_annotations.json"
              value={path}
              onChange={(e) => setPath(e.target.value)}
            />
          </label>
          <label className="checkbox-row">
            <input type="checkbox" checked={overwrite} onChange={(e) => setOverwrite(e.target.checked)} />
            overwrite already-annotated images
          </label>
          <button disabled={busy} onClick={submit}>
            Import
          </button>
          {status && <p className="team-status">{status}</p>}
        </div>
      )}
    </div>
  );
}
