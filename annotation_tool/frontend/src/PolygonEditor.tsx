import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import { Circle, Layer, Line, Image as KonvaImage, Stage, Text } from "react-konva";
import type Konva from "konva";
import useImage from "use-image";
import { api } from "./api";
import type { Annotation } from "./types";

function pointToSegmentDistance(p: number[], a: number[], b: number[]): number {
  const [px, py] = p;
  const [ax, ay] = a;
  const [bx, by] = b;
  const dx = bx - ax;
  const dy = by - ay;
  const lenSq = dx * dx + dy * dy;
  let t = lenSq === 0 ? 0 : ((px - ax) * dx + (py - ay) * dy) / lenSq;
  t = Math.max(0, Math.min(1, t));
  const projX = ax + t * dx;
  const projY = ay + t * dy;
  return Math.hypot(px - projX, py - projY);
}

function nearestSegmentInsertIndex(polygon: number[][], point: number[]): number {
  let bestDist = Infinity;
  let bestIdx = polygon.length;
  for (let i = 0; i < polygon.length; i++) {
    const a = polygon[i];
    const b = polygon[(i + 1) % polygon.length];
    const d = pointToSegmentDistance(point, a, b);
    if (d < bestDist) {
      bestDist = d;
      bestIdx = i + 1;
    }
  }
  return bestIdx;
}

interface PolygonShapeProps {
  ann: Annotation;
  selected: boolean;
  scale: number;
  onSelect: () => void;
  onChange: (polygon: number[][]) => void;
}

function PolygonShape({ ann, selected, scale, onSelect, onChange }: PolygonShapeProps) {
  // holds the polygon as it was when the whole-body drag started, so
  // onDragMove always adds Konva's own cumulative offset to a fixed base
  // instead of a possibly-stale `ann.polygon` closure from the last render
  const dragBaseRef = useRef<number[][] | null>(null);
  const unclassified = !ann.category_name;
  const color = ann.is_garbage ? "#e5484d" : selected ? "#ffd60a" : unclassified ? "#5ac8fa" : "#30d158";
  const fillAlpha = selected ? 0.2 : 0.1;
  const rgb = ann.is_garbage ? "229,72,77" : selected ? "255,214,10" : unclassified ? "90,200,250" : "48,209,88";
  const flat = ann.polygon.flat();
  // junk polygons never show a category/score -- that only becomes visible
  // once someone unchecks "junk" in the sidebar (a real sign)
  const label = ann.is_garbage
    ? `junk${ann.source === "human" ? " *" : ""}`
    : `${ann.category_name || "unclassified"}${
        ann.score != null ? " " + Math.round(ann.score * 100) + "%" : ""
      }${ann.source === "human" ? " *" : ""}`;

  return (
    <>
      <Line
        points={flat}
        closed
        stroke={color}
        strokeWidth={(selected ? 3 : 2) / scale}
        dash={ann.is_garbage ? [8 / scale, 5 / scale] : undefined}
        fill={`rgba(${rgb},${fillAlpha})`}
        draggable
        onClick={onSelect}
        onTap={onSelect}
        onDragStart={(e) => {
          e.cancelBubble = true;
          dragBaseRef.current = ann.polygon;
          onSelect();
        }}
        onDragMove={(e) => {
          const base = dragBaseRef.current;
          if (!base) return;
          // Konva tracks the node's own cumulative offset since drag start;
          // resetting it mid-drag (as the previous version did) fights that
          // internal tracking and makes the shape rocket off to a huge
          // offset. Only read it here, reset once in onDragEnd instead.
          const dx = e.target.x();
          const dy = e.target.y();
          onChange(base.map(([x, y]) => [x + dx, y + dy]));
        }}
        onDragEnd={(e) => {
          dragBaseRef.current = null;
          e.target.position({ x: 0, y: 0 });
        }}
        onDblClick={(e) => {
          e.cancelBubble = true;
          const stage = e.target.getStage();
          const p = stage?.getRelativePointerPosition();
          if (!p) return;
          const insertIdx = nearestSegmentInsertIndex(ann.polygon, [p.x, p.y]);
          const next = [...ann.polygon.slice(0, insertIdx), [p.x, p.y], ...ann.polygon.slice(insertIdx)];
          onChange(next);
        }}
      />
      <Text
        x={ann.polygon[0][0]}
        y={ann.polygon[0][1] - 18 / scale}
        text={label}
        fill={color}
        fontSize={14 / scale}
        listening={false}
      />
      {ann.polygon.map((p, idx) => (
        <Circle
          key={idx}
          x={p[0]}
          y={p[1]}
          radius={6 / scale}
          fill={color}
          stroke="#0b0d10"
          strokeWidth={1 / scale}
          draggable
          onDragStart={(e) => {
            e.cancelBubble = true;
            onSelect();
          }}
          onDragMove={(e) => {
            e.cancelBubble = true;
            const next = ann.polygon.map((pt, i) => (i === idx ? [e.target.x(), e.target.y()] : pt));
            onChange(next);
          }}
          onDblClick={(e) => {
            e.cancelBubble = true;
            if (ann.polygon.length <= 3) return;
            onChange(ann.polygon.filter((_, i) => i !== idx));
          }}
          onClick={onSelect}
        />
      ))}
    </>
  );
}

export type EditorMode = "edit" | "draw";

interface PolygonEditorProps {
  imageId: number;
  width: number;
  height: number;
  annotations: Annotation[];
  hideJunk?: boolean;
  mode?: EditorMode;
  selectedIndex: number | null;
  onSelect: (index: number) => void;
  onPolygonChange: (index: number, polygon: number[][]) => void;
  onDrawComplete?: (polygon: number[][]) => void;
}

export interface PolygonEditorHandle {
  fitView: () => void;
  finishDraw: () => void;
  cancelDraw: () => void;
}

const CLOSE_LOOP_RADIUS_PX = 10;

export const PolygonEditor = forwardRef<PolygonEditorHandle, PolygonEditorProps>(function PolygonEditor(
  {
    imageId,
    width,
    height,
    annotations,
    hideJunk = false,
    mode = "edit",
    selectedIndex,
    onSelect,
    onPolygonChange,
    onDrawComplete,
  },
  ref,
) {
  const [objectUrl, setObjectUrl] = useState<string>("");
  const [image] = useImage(objectUrl);
  const containerRef = useRef<HTMLDivElement>(null);
  const [scale, setScale] = useState(1);
  const [pos, setPos] = useState({ x: 0, y: 0 });
  const [containerSize, setContainerSize] = useState({ width: 800, height: 600 });
  const [draftPoints, setDraftPoints] = useState<number[][]>([]);

  useEffect(() => {
    if (mode !== "draw") setDraftPoints([]);
  }, [mode]);

  useEffect(() => {
    let cancelled = false;
    let created: string | null = null;
    api.fetchImageObjectUrl(imageId).then((url) => {
      if (cancelled) {
        URL.revokeObjectURL(url);
        return;
      }
      created = url;
      setObjectUrl(url);
    });
    return () => {
      cancelled = true;
      if (created) URL.revokeObjectURL(created);
    };
  }, [imageId]);

  const fitView = () => {
    const el = containerRef.current;
    if (!el) return;
    const fitScale = Math.min(el.clientWidth / width, el.clientHeight / height, 1);
    setScale(fitScale);
    setPos({
      x: (el.clientWidth - width * fitScale) / 2,
      y: (el.clientHeight - height * fitScale) / 2,
    });
    setContainerSize({ width: el.clientWidth, height: el.clientHeight });
  };

  function finishDraw() {
    if (draftPoints.length >= 3) onDrawComplete?.(draftPoints);
    setDraftPoints([]);
  }

  function cancelDraw() {
    setDraftPoints([]);
  }

  useImperativeHandle(ref, () => ({ fitView, finishDraw, cancelDraw }));

  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(fitView, [width, height, imageId]);

  const handleWheel = (e: Konva.KonvaEventObject<WheelEvent>) => {
    e.evt.preventDefault();
    const stage = e.target.getStage();
    if (!stage) return;
    const pointer = stage.getPointerPosition();
    if (!pointer) return;
    const oldScale = scale;
    const mousePointTo = { x: (pointer.x - pos.x) / oldScale, y: (pointer.y - pos.y) / oldScale };
    const direction = e.evt.deltaY > 0 ? -1 : 1;
    const newScale = direction > 0 ? oldScale * 0.9 : oldScale * 1.1;
    setScale(newScale);
    setPos({ x: pointer.x - mousePointTo.x * newScale, y: pointer.y - mousePointTo.y * newScale });
  };

  function handleStageClick(e: Konva.KonvaEventObject<MouseEvent | TouchEvent>) {
    if (mode === "draw") {
      const stage = e.target.getStage();
      const p = stage?.getRelativePointerPosition();
      if (!p) return;
      if (draftPoints.length >= 3) {
        const [fx, fy] = draftPoints[0];
        if (Math.hypot(p.x - fx, p.y - fy) < CLOSE_LOOP_RADIUS_PX / scale) {
          finishDraw();
          return;
        }
      }
      setDraftPoints((prev) => [...prev, [p.x, p.y]]);
      return;
    }
    if (e.target === e.target.getStage()) onSelect(-1);
  }

  return (
    <div ref={containerRef} style={{ width: "100%", height: "100%", overflow: "hidden", background: "#15181c" }}>
      <Stage
        width={containerSize.width}
        height={containerSize.height}
        scaleX={scale}
        scaleY={scale}
        x={pos.x}
        y={pos.y}
        draggable={mode !== "draw"}
        onWheel={handleWheel}
        onDragEnd={(e) => {
          if (e.target === e.target.getStage()) setPos({ x: e.target.x(), y: e.target.y() });
        }}
        onClick={handleStageClick}
        onDblClick={() => {
          if (mode === "draw") finishDraw();
        }}
      >
        <Layer listening={mode !== "draw"}>
          {image && <KonvaImage image={image} width={width} height={height} listening={false} />}
          {annotations.map((ann, i) => {
            if (hideJunk && ann.is_garbage) return null;
            return (
              <PolygonShape
                key={i}
                ann={ann}
                selected={i === selectedIndex}
                scale={scale}
                onSelect={() => onSelect(i)}
                onChange={(poly) => onPolygonChange(i, poly)}
              />
            );
          })}
          {mode === "draw" && draftPoints.length > 0 && (
            <>
              <Line points={draftPoints.flat()} stroke="#ffd60a" strokeWidth={2 / scale} listening={false} />
              {draftPoints.map((p, i) => (
                <Circle
                  key={i}
                  x={p[0]}
                  y={p[1]}
                  radius={(i === 0 ? 7 : 5) / scale}
                  fill={i === 0 ? "#ff453a" : "#ffd60a"}
                  stroke="#0b0d10"
                  strokeWidth={1 / scale}
                  listening={false}
                />
              ))}
            </>
          )}
        </Layer>
      </Stage>
    </div>
  );
});
