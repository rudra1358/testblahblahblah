/**
 * Edge for decision branches: the label sits just above the child node instead of the
 * edge midpoint, so labels of sibling branches never overlap.
 */
import { memo } from 'react';
import { BaseEdge, EdgeLabelRenderer, getSmoothStepPath } from '@xyflow/react';

function BranchEdge({ id, sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, style, markerEnd, data }) {
  const [path] = getSmoothStepPath({ sourceX, sourceY, sourcePosition, targetX, targetY, targetPosition, borderRadius: 10 });
  return (
    <>
      <BaseEdge id={id} path={path} style={style} markerEnd={markerEnd} />
      {data?.label && (
        <EdgeLabelRenderer>
          <div
            className={`branch-label ${data.dim ? 'dim' : ''} ${data.hl ? 'hl' : ''}`}
            style={{ transform: `translate(-50%, -100%) translate(${targetX}px, ${targetY - 8}px)`, maxWidth: data.maxWidth }}
            title={data.full}
          >
            {data.label}
          </div>
        </EdgeLabelRenderer>
      )}
    </>
  );
}

export default memo(BranchEdge);
