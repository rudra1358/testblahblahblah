/**
 * Renders content strings with a tiny inline markup:
 *   `code`   **bold**   $inline math$   [[topic-id|label]] (link to another topic)
 */
import { Fragment, memo } from 'react';
import { Tex } from './Tex.jsx';
import { GRAPH } from '../data/flow/graph.js';
import { useApp } from '../state/AppState.jsx';

const TOKEN = /(\$[^$]+\$|`[^`]+`|\*\*[^*]+\*\*|\[\[[^\]]+\]\])/g;

function TopicLink({ id, label }) {
  const { select } = useApp();
  if (!GRAPH.nodes[id]) return <span>{label || id}</span>;
  return <button type="button" className="inline-link" onClick={() => select(id)}>{label || GRAPH.nodes[id].title}</button>;
}

export const RichText = memo(function RichText({ text, as: As = 'span', className }) {
  if (!text) return null;
  const parts = String(text).split(TOKEN);
  return (
    <As className={className}>
      {parts.map((p, i) => {
        if (!p) return null;
        if (p.startsWith('$') && p.endsWith('$') && p.length > 2) return <Tex key={i} tex={p.slice(1, -1)} />;
        if (p.startsWith('`') && p.endsWith('`')) return <code key={i}>{p.slice(1, -1)}</code>;
        if (p.startsWith('**') && p.endsWith('**')) return <strong key={i}>{p.slice(2, -2)}</strong>;
        if (p.startsWith('[[') && p.endsWith(']]')) {
          const [id, label] = p.slice(2, -2).split('|');
          return <TopicLink key={i} id={id} label={label} />;
        }
        return <Fragment key={i}>{p}</Fragment>;
      })}
    </As>
  );
});
