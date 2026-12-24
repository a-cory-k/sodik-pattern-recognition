import { useState } from "react";
import { api } from "./api";

interface TutorialProps {
  onClose: () => void;
}

interface MediaItem {
  src: string;
  caption: string;
}

interface TutorialStep {
  title: string;
  media?: MediaItem[];
  body: React.ReactNode;
}

const STEPS: TutorialStep[] = [
  {
    title: "Welcome",
    body: (
      <>
        <p>
          This tool wraps our detector + classifier models so you can review and correct railway sign
          annotations quickly, whether you're working from a folder of photos or frames pulled from a video.
        </p>
        <p>This short walkthrough covers the basics. You can reopen it anytime from the "Help" button.</p>
      </>
    ),
  },
  {
    title: "Finding your way around",
    media: [
      {
        src: "/tutorial/example-video-frame.jpg",
        caption: "A frame pulled from an imported video — the sidebar list works the same for photos and video frames.",
      },
    ],
    body: (
      <>
        <p>
          The <b>left sidebar</b> lists every image or frame. Use the search box and status filter to narrow it
          down, or the <b>◀ ▶ arrows</b> and the frame-number field in the toolbar to jump around quickly.
        </p>
        <p>
          Keyboard: <kbd>←</kbd> / <kbd>→</kbd> move to the previous/next frame in the current filtered list.
        </p>
        <p>
          Both side panels can be collapsed (the small ◀/▶ button in their corner) if you want more room for the
          image itself.
        </p>
      </>
    ),
  },
  {
    title: "Running a prediction",
    media: [
      {
        src: "/tutorial/example-sign.png",
        caption:
          "A sklonovnik (gradient) sign, boxed and labeled by Predict — the inset shows what the model actually saw. Vertices are draggable handles, just like in the editor.",
      },
    ],
    body: (
      <>
        <p>
          Hit <b>Predict</b> (or press <kbd>p</kbd>) to run the candidate-region detector and our classifier on
          the current image. You can pick which <b>model</b> (classifier checkpoint) and which{" "}
          <b>detector</b> (classical CV, or the trained YOLOv8 sign detector) to use from the
          dropdowns.
        </p>
        <p>
          Every candidate gets drawn as a colored polygon: green = looks like a real sign, red dashed = flagged
          as junk, blue = not yet classified. Toggle <b>hide junk</b> to declutter the view without deleting
          anything.
        </p>
      </>
    ),
  },
  {
    title: "Editing a polygon",
    body: (
      <>
        <p>Click a polygon to select it, then:</p>
        <ul>
          <li>Drag a <b>vertex</b> to reshape it.</li>
          <li>Drag anywhere on the <b>body</b> of the polygon to move the whole thing.</li>
          <li>
            <b>Double-click</b> an edge to add a new point there, or double-click a vertex to remove it (needs at
            least 3 points left).
          </li>
          <li>Scroll to zoom, drag empty background to pan.</li>
        </ul>
      </>
    ),
  },
  {
    title: "Drawing a new box from scratch",
    body: (
      <>
        <p>
          If the detector missed a sign, switch to <b>Draw points</b> mode in the toolbar. Click to place each
          point, click near your first point (or press <kbd>Enter</kbd>) to close the shape. <kbd>Escape</kbd>{" "}
          cancels. Switch back to <b>Edit</b> mode to resume the normal editing tools.
        </p>
        <p>
          A box you drew this way starts <b>unclassified</b> (shown in blue) — hit <b>Classify</b> on it in the
          right-hand list to send just that crop to the model and fill in its class + confidence.
        </p>
      </>
    ),
  },
  {
    title: "Following a sign across video frames",
    media: [
      {
        src: "/tutorial/interpolation-start-end.jpg",
        caption:
          "A real \"Praha-Liběn\" station sign, boxed on the first frame it appears in and again 25 frames later as the train rolls in closer.",
      },
      {
        src: "/tutorial/interpolation-middle.jpg",
        caption:
          "Frame 15, in between — nobody touched this frame. The dashed box was placed automatically, interpolated along a straight line between the two frames you actually boxed.",
      },
    ],
    body: (
      <>
        <p>
          For video frames, you don't have to box the same sign on every single frame. Box it on the{" "}
          <b>first</b> frame it appears in, select it, and click <b>Set track start</b>. Then jump to the{" "}
          <b>last</b> frame it's visible in, box it there too, and click <b>Interpolate to here</b> — every
          frame in between gets the box positioned automatically along a straight line between the two.
        </p>
        <p>Only works between two frames pulled from the same imported video.</p>
      </>
    ),
  },
  {
    title: "Cleaning up & undoing",
    body: (
      <>
        <p>
          <b>Delete junk</b> removes every polygon flagged as junk in one click. <b>Delete below threshold</b>{" "}
          removes everything under whatever confidence % you set next to it.
        </p>
        <p>
          Made a mistake? <kbd>⌘/Ctrl</kbd>+<kbd>Z</kbd> (or the <b>Undo</b> button) steps back through your last
          changes on the current image.
        </p>
      </>
    ),
  },
  {
    title: "Saving & exporting",
    body: (
      <>
        <p>
          Nothing is written to the shared database until you hit <b>Save</b> (or press <kbd>s</kbd>). Save is
          blocked while any box is still unclassified — classify or delete it first. A yellow dot on the Save
          button means you have unsaved changes on the current frame.
        </p>
        <p>
          When you're ready to hand off a batch of work, use <b>Export COCO JSON</b> in the sidebar.
        </p>
      </>
    ),
  },
];

export function Tutorial({ onClose }: TutorialProps) {
  const [step, setStep] = useState(0);
  const isLast = step === STEPS.length - 1;
  const current = STEPS[step];

  async function finish() {
    try {
      await api.completeTutorial();
    } catch {
      // non-fatal — worst case the tutorial just offers itself again next login
    }
    onClose();
  }

  return (
    <div className="tutorial-overlay">
      <div className="tutorial-card">
        <div className="tutorial-header">
          <span className="tutorial-step-count">
            {step + 1} / {STEPS.length}
          </span>
          <button className="tutorial-skip" onClick={finish}>
            Skip tutorial
          </button>
        </div>
        <h2>{current.title}</h2>
        {current.media?.map((m) => (
          <div className="tutorial-image-wrap" key={m.src}>
            <img src={m.src} alt={current.title} />
            <p className="tutorial-caption">{m.caption}</p>
          </div>
        ))}
        <div className="tutorial-body">{current.body}</div>
        <div className="tutorial-nav">
          <button disabled={step === 0} onClick={() => setStep((s) => s - 1)}>
            Back
          </button>
          {isLast ? (
            <button className="tutorial-primary" onClick={finish}>
              Got it, let's start
            </button>
          ) : (
            <button className="tutorial-primary" onClick={() => setStep((s) => s + 1)}>
              Next
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
