/**
 * One custom React Flow node used for every kind. Shape/colour/icon depend on `kind`
 * so stages, decisions, algorithms, metrics, math and tools are easy to tell apart.
 */
import { memo } from 'react';
import { Handle, Position } from '@xyflow/react';
import { ChevronDown, ChevronRight, Check } from 'lucide-react';
import { KIND_META, STAGE_ICONS } from '../icons.js';
import { GRAPH } from '../../data/flow/graph.js';

const handles = (
  <>
    <Handle type="target" position={Position.Top} id="t" className="h" />
    <Handle type="source" position={Position.Bottom} id="b" className="h" />
    <Handle type="target" position={Position.Left} id="l" className="h" />
    <Handle type="source" position={Position.Right} id="r" className="h" />
    <Handle type="source" position={Position.Bottom} id="bl" className="h" style={{ left: 16 }} />
    <Handle type="source" position={Position.Top} id="ts" className="h" style={{ left: '35%' }} />
    <Handle type="target" position={Position.Top} id="tt" className="h" style={{ left: '65%' }} />
    <Handle type="source" position={Position.Left} id="ls" className="h" />
    <Handle type="target" position={Position.Right} id="rt" className="h" /> 
  </>
);

function FlowNode({ data }) {
  const { node, color, expanded, childCount, state, done, onToggle } = data;
  const kind = node.kind;
  const refKind = kind === 'ref' ? GRAPH.nodes[node.ref]?.kind : null;
  const meta = KIND_META[kind] || KIND_META.topic;
  const Icon = kind === 'stage' ? STAGE_ICONS[node.icon] || meta.icon : (refKind && KIND_META[refKind]?.icon) || meta.icon;
  const cls = ['fn', `fn-${kind}`, state && `is-${state}`, node.adv && 'is-adv'].filter(Boolean).join(' ');

  return (
    <div className={cls} style={{ '--c': color, width: data.w, minHeight: data.h }} title={kind === 'ref' ? `Opens: ${GRAPH.nodes[node.ref]?.title}` : node.title}>
      {handles}
      {kind === 'stage' && <span className="fn-num">{node.num}</span>}
      <span className="fn-icon"><Icon size={kind === 'stage' ? 18 : 15} /></span>
      <span className="fn-body">
        {kind === 'decision' && <span className="fn-cap">Decision</span>}
        {kind === 'stage' && <span className="fn-cap">Stage {node.num}</span>}
        <span className="fn-title">{node.title}</span>
      </span>
      {done && <span className="fn-done" title="Marked as understood"><Check size={12} /></span>}
      {node.adv && <span className="fn-adv" title="Advanced topic">A</span>}
      {childCount > 0 && (
        <button
          type="button"
          className="fn-toggle nodrag"
          onClick={(e) => { e.stopPropagation(); onToggle(node.id); }}
          aria-label={expanded ? 'Collapse branch' : 'Expand branch'}
          title={expanded ? 'Collapse' : `Expand (${childCount})`}
        >
          {expanded ? <ChevronDown size={14} /> : <><ChevronRight size={14} /><span>{childCount}</span></>}
        </button>
      )}
    </div>
  );
}

export default memo(FlowNode);
