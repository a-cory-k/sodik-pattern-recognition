import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import { ALL_FOLDERS, NO_FOLDER } from "./App";

interface FolderOption {
  key: string;
  label: string;
  count: number;
}

interface BatchPredictPanelProps {
  modelId: string;
  detectorId: string;
  folders: FolderOption[];
  onDone: () => void;
}

export function BatchPredictPanel({ modelId, detectorId, folders, onDone }: BatchPredictPanelProps) {
  const [open, setOpen] = useState(false);
  const [applyFilter, setApplyFilter] = useState(false);
  const [overwrite, setOverwrite] = useState(false);
  const [folderKey, setFolderKey] = useState<string>(ALL_FOLDERS);
  const [busy, setBusy] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [status, setStatus] = useState("");
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const pollRef = useRef<number | null>(null);

  useEffect(() => {
    if (!busy) {
      if (pollRef.current != null) window.clearInterval(pollRef.current);
      pollRef.current = null;
      setProgress(null);
      return;
    }
    pollRef.current = window.setInterval(async () => {
      try {
        const p = await api.predictAllProgress();
        setProgress(p.total > 0 ? { done: p.done, total: p.total } : null);
      } catch {
        // ignore transient poll failures, the run itself will surface errors
      }
    }, 600);
    return () => {
      if (pollRef.current != null) window.clearInterval(pollRef.current);
      pollRef.current = null;
    };
  }, [busy]);

  async function run() {
    setBusy(true);
    setStopping(false);
    setStatus("Running detector + classifier… this can take a while");
    // ALL_FOLDERS -> omit filter (every image); NO_FOLDER -> "" (backend
    // treats empty string as "video_name is null"); anything else -> that
    // exact folder name
    const folder = folderKey === ALL_FOLDERS ? undefined : folderKey === NO_FOLDER ? "" : folderKey;
    try {
      const res = await api.predictAll(modelId, detectorId, applyFilter, overwrite, folder);
      setStatus(
        `${res.stopped ? "Stopped early — predicted" : "Predicted"} ${res.predicted_images}/${res.processed} images ` +
          `(${res.total_predictions} boxes total, ${res.skipped} skipped)`,
      );
      onDone();
    } catch (err) {
      setStatus(`Failed: ${err}`);
    } finally {
      setBusy(false);
      setStopping(false);
    }
  }

  async function stop() {
    setStopping(true);
    try {
      await api.stopPredictAll();
    } catch (err) {
      setStatus(`Stop failed: ${err}`);
      setStopping(false);
    }
    // busy/status get their final update from run()'s own await once the
    // in-flight POST /api/predict_all request returns after the current image
  }

  async function triage() {
    setBusy(true);
    setStatus("Sorting predictions by confidence…");
    const folder = folderKey === ALL_FOLDERS ? undefined : folderKey === NO_FOLDER ? "" : folderKey;
    try {
      const res = await api.triageByConfidence(folder, 0.7, 0.9, 0.3);
      setStatus(
        `Triaged ${res.images_touched} images: ${res.annotations_marked_garbage} boxes flagged junk (<70%), ` +
          `${res.images_marked_review} images → in review (70-90%, or top1/top2 margin <30%), ` +
          `${res.images_marked_confident} images → annotated (90%+ with a clear margin)`,
      );
      onDone();
    } catch (err) {
      setStatus(`Triage failed: ${err}`);
    } finally {
      setBusy(false);
    }
  }

  const scopeLabel =
    folderKey === ALL_FOLDERS ? "every image" : (folders.find((f) => f.key === folderKey)?.label ?? folderKey);

  return (
    <div className="video-import">
      <button className="team-toggle" onClick={() => setOpen((o) => !o)}>
        Predict all {open ? "▲" : "▼"}
      </button>
      {open && (
        <div className="team-body">
          <p className="team-hint">
            Runs {detectorId} + {modelId} on {scopeLabel}.
          </p>
          <label className="checkbox-row">
            scope
            <select value={folderKey} onChange={(e) => setFolderKey(e.target.value)}>
              <option value={ALL_FOLDERS}>all folders</option>
              {folders.map((f) => (
                <option key={f.key} value={f.key}>
                  {f.label} ({f.count})
                </option>
              ))}
            </select>
          </label>
          <label className="checkbox-row">
            <input type="checkbox" checked={applyFilter} onChange={(e) => setApplyFilter(e.target.checked)} />
            filter out junk (else all candidates saved, junk included)
          </label>
          <label className="checkbox-row">
            <input type="checkbox" checked={overwrite} onChange={(e) => setOverwrite(e.target.checked)} />
            overwrite already-annotated images too
          </label>
          <span className="checkbox-row">
            <button disabled={busy} onClick={run}>
              Run predict on all
            </button>
            {busy && (
              <button disabled={stopping} onClick={stop} title="Stop after the frame currently being predicted">
                {stopping ? "Stopping…" : "Stop"}
              </button>
            )}
          </span>
          <span className="checkbox-row">
            <button
              disabled={busy}
              onClick={triage}
              title="Sorts already-predicted boxes by confidence: <70% flagged junk, 70-90% sent to review, 90%+ marked annotated"
            >
              Triage by confidence
            </button>
          </span>
          {status && (
            <p className={busy ? "team-status busy" : "team-status"}>
              {busy && <span className="spinner" />}
              {busy && progress
                ? `Processed ${progress.done}/${progress.total} frames…${stopping ? " (stopping)" : ""}`
                : status}
            </p>
          )}
        </div>
      )}
    </div>
  );
}
