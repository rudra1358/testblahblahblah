/** Print the ids an author must write for a partition, with context.
 *  usage: node scripts/list-partition.mjs <partition> */
import { GRAPH } from '../src/data/flow/graph.js';
import { idsOfPartition, PARTITIONS } from './partitions.mjs';
const name = process.argv[2];
if (!PARTITIONS[name]) { console.error('Unknown partition. Options:', Object.keys(PARTITIONS).join(', ')); process.exit(1); }
for (const id of idsOfPartition(name)) {
  const n = GRAPH.nodes[id];
  const path = [];
  let p = n.parent; while (p) { path.unshift(GRAPH.nodes[p].title); p = GRAPH.nodes[p].parent; }
  let line = `${id}  [${n.kind}${n.adv ? ', advanced' : ''}] "${n.title}"  stage=${n.stage ?? 's1'}  path: ${path.join(' > ')}`;
  if (n.branchLabel) line += `\n    reached via branch: "${n.branchLabel}"`;
  if (n.options) line += '\n' + n.options.map(o => `    option: "${o.label}" -> ${o.to}${o.reason ? ' — ' + o.reason : ''}`).join('\n');
  console.log(line);
}
