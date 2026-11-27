/**
 * Edge that leaves its source sideways, runs vertically along a fixed "lane" x, and
 * enters the target from the same side. Used for the vertical spine (so the trunk goes
 * around an expanded stage's subtree instead of through it) and for the feedback loop.
 *
 *   source ─┐            ┌─ source
 *           │   or       │
 *   target ◄┘            └► target
 */
import { memo } from 'react';
import { BaseEdge, EdgeLabelRenderer } from '@xyflow/react';

/** polyline through `pts` with rounded corners of radius r */
function roundedPath(pts, r) {
  let d = `M ${pts[0].x} ${pts[0].y}`;
  for (let i = 1; i < pts.length - 1; i++) {
    const [a, b, c] = [pts[i - 1], pts[i], pts[i + 1]];
    const r1 = Math.min(r, Math.hypot(b.x - a.x, b.y - a.y) / 2, Math.hypot(c.x - b.x, c.y - b.y) / 2);
    const p1 = { x: b.x - Math.sign(b.x - a.x) * r1, y: b.y - Math.sign(b.y - a.y) * r1 };
    const p2 = { x: b.x + Math.sign(c.x - b.x) * r1, y: b.y + Math.sign(c.y - b.y) * r1 };
    d += ` L ${p1.x} ${p1.y} Q ${b.x} ${b.y} ${p2.x} ${p2.y}`;
  }
  const last = pts[pts.length - 1];
  return d + ` L ${last.x} ${last.y}`;
}

function LaneEdge({ id, sourceX, sourceY, targetX, targetY, style, markerEnd, data }) {
  const lane = data?.laneX ?? Math.min(sourceX, targetX) - 40;
  const path = roundedPath(
    [{ x: sourceX, y: sourceY }, { x: lane, y: sourceY }, { x: lane, y: targetY }, { x: targetX, y: targetY }],
    16,
  );
  return (
    <>
      <BaseEdge id={id} path={path} style={style} markerEnd={markerEnd} />
      {data?.label && (
        <EdgeLabelRenderer>
          <div
            className="branch-label"
            style={{ transform: `translate(-50%, -50%) translate(${lane}px, ${(sourceY + targetY) / 2}px)`, writingMode: 'vertical-rl' }}
          >
            {data.label}
          </div>
        </EdgeLabelRenderer>
      )}
    </>
  );
}

export default memo(LaneEdge);
