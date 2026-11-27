/**
 * Code block with a small, dependency-free syntax highlighter (Python-first,
 * with basic support for bash / yaml / dockerfile / sql) and a copy button.
 */
import { memo, useMemo, useState } from 'react';
import { Check, Copy } from 'lucide-react';

const PY_KW = new Set('False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield match case'.split(' '));
const PY_BUILTIN = new Set('print len range enumerate zip list dict set tuple int float str bool sum min max abs round sorted isinstance type open super map filter any all np pd plt sns self'.split(' '));
const SHELL_KW = new Set('FROM RUN COPY WORKDIR CMD ENTRYPOINT EXPOSE ENV ARG USER LABEL ADD SELECT FROM WHERE GROUP BY ORDER JOIN ON AS LIMIT INSERT UPDATE DELETE CREATE TABLE AND OR NOT NULL COUNT AVG SUM INTO VALUES HAVING LEFT INNER'.split(' '));

const TOKENS = /("""[\s\S]*?"""|'''[\s\S]*?'''|f?"(?:\\.|[^"\\\n])*"|f?'(?:\\.|[^'\\\n])*'|#[^\n]*|--[^\n]*|\b\d+(?:\.\d+)?(?:e-?\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b|@[A-Za-z_.]+)/g;

function highlight(code, lang) {
  const out = [];
  let last = 0;
  let m;
  TOKENS.lastIndex = 0;
  while ((m = TOKENS.exec(code))) {
    if (m.index > last) out.push([null, code.slice(last, m.index)]);
    const t = m[0];
    let cls = null;
    if (/^(f?"|f?'|"""|''')/.test(t)) cls = 'tok-str';
    else if (t.startsWith('#') && lang !== 'sql') cls = 'tok-com';
    else if (t.startsWith('--') && lang === 'sql') cls = 'tok-com';
    else if (t.startsWith('--')) cls = null;
    else if (t.startsWith('@')) cls = 'tok-dec';
    else if (/^\d/.test(t)) cls = 'tok-num';
    else if (lang === 'python' && PY_KW.has(t)) cls = 'tok-kw';
    else if (lang !== 'python' && SHELL_KW.has(t)) cls = 'tok-kw';
    else if (lang === 'python' && PY_BUILTIN.has(t)) cls = 'tok-bi';
    else if (code[m.index + t.length] === '(') cls = 'tok-fn';
    out.push([cls, t]);
    last = m.index + t.length;
  }
  if (last < code.length) out.push([null, code.slice(last)]);
  return out;
}

export const CodeBlock = memo(function CodeBlock({ code, lang = 'python', title }) {
  const [copied, setCopied] = useState(false);
  const parts = useMemo(() => highlight(code, lang), [code, lang]);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard unavailable (http / permissions) */
    }
  };
  return (
    <div className="code-block">
      <div className="code-head">
        <span>{title || lang}</span>
        <button type="button" onClick={copy} className="icon-btn sm" aria-label="Copy code">
          {copied ? <Check size={14} /> : <Copy size={14} />}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>
      </div>
      <pre><code>{parts.map(([cls, t], i) => (cls ? <span key={i} className={cls}>{t}</span> : t))}</code></pre>
    </div>
  );
});
