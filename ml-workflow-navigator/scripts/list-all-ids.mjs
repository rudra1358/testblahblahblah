/** Print every content id with kind and title (to pick valid related/next/mathConcepts ids).
 *  usage: node scripts/list-all-ids.mjs [stageFilter e.g. s7] */
import { GRAPH } from '../src/data/flow/graph.js';
const f = process.argv[2];
for (const id of GRAPH.contentIds) {
  const n = GRAPH.nodes[id];
  if (f && n.stage !== f) continue;
  console.log(`${id}\t${n.kind}\t${n.stage ?? ''}\t${n.title}`);
}
