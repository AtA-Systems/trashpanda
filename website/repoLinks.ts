import {statSync} from 'node:fs';
import path from 'node:path';
import {deployment} from './site';

const root = path.resolve(__dirname, '..');
const docs = path.join(root, 'docs');
const inDocs = (target: string) => target === docs || target.startsWith(docs + path.sep);

type Node = {type: string; url?: string; value?: string; depth?: number; children?: Node[]};

// The frozen AIME protocol uses an inline label, but later protocols link to
// #replay. Promote that label before Docusaurus generates heading IDs.
function promoteReplayLabel(tree: Node) {
  const blocks = tree.children ?? [];
  const index = blocks.findIndex(block => block.type === 'paragraph' &&
    block.children?.[0]?.value?.startsWith('Replay: '));
  if (index < 0) return;
  const text = blocks[index].children![0];
  text.value = text.value!.slice('Replay: '.length);
  blocks.splice(index, 0, {type: 'heading', depth: 2, children: [{type: 'text', value: 'Replay'}]});
}

// Keep frozen GitHub Markdown intact.
export default function repoLinks() {
  return (tree: Node, file: {path: string}) => {
    if (!file.path || !inDocs(file.path)) return;
    if (file.path === path.join(docs, 'experiments', 'COG-EXP-022-protocol.md')) {
      promoteReplayLabel(tree);
    }
    function visit(node: Node) {
      node.children?.forEach(visit);
      if (node.type !== 'link' && node.type !== 'definition') return;
      const url = node.url;
      if (!url || /^(?:[a-z][\w+.-]*:|[/?#])/i.test(url)) return;
      const pathname = url.split(/[?#]/, 1)[0];
      const target = path.resolve(path.dirname(file.path), decodeURIComponent(pathname));
      if (inDocs(target)) return;
      const relative = path.relative(root, target);
      if (relative.startsWith('..') || path.isAbsolute(relative)) throw Error(`Outside repository: ${url}`);
      const kind = statSync(target).isDirectory() ? 'tree' : 'blob';
      const encoded = relative.split(path.sep).map(encodeURIComponent).join('/');
      node.url = `${deployment.repository}/${kind}/main/${encoded}${url.slice(pathname.length)}`;
    }
    visit(tree);
  };
}
