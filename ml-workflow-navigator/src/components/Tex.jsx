/** KaTeX rendering with graceful fallback (a bad formula never crashes the page). */
import { memo, useMemo } from 'react';
import katex from 'katex';

export const Tex = memo(function Tex({ tex, block = false }) {
  const html = useMemo(() => {
    try {
      return katex.renderToString(tex, { displayMode: block, throwOnError: false, strict: 'ignore', output: 'html' });
    } catch {
      return null;
    }
  }, [tex, block]);
  if (html === null) return <code>{tex}</code>;
  return block
    ? <div className="tex-block" dangerouslySetInnerHTML={{ __html: html }} />
    : <span className="tex-inline" dangerouslySetInnerHTML={{ __html: html }} />;
});
