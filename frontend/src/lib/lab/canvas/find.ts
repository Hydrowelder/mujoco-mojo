// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// finding a node on the Signal Lab's canvas by what it is called or what it is set to

export interface FindableNode {
  id: number;
  title: string;
  // the node's type, `Category/name`
  type: string;
  // what it is set to, as one line: the signal it reads, its label, its expression
  text: string;
  // the color it shows in, as CSS
  color?: string;
}

// how many are listed
export const FIND_LIMIT = 50;

const words = (text: string): string => text.toLowerCase().replaceAll("_", " ");

// the kind of node, such as `signal in`, which is not always its title once it is renamed
export function kindOf(type: string): string {
  return words(type.split("/").pop() ?? type);
}

// the nodes that have every word of the query in their title, kind or settings: the ones whose title has them all first,
// then in the order they were made. an empty query lists them all
export function findNodes(nodes: FindableNode[], query: string): FindableNode[] {
  const terms = words(query).split(/\s+/).filter(Boolean);
  const ranked = nodes.flatMap((node): [number, FindableNode][] => {
    const title = words(node.title);
    const all = (text: string): boolean => terms.every((term) => text.includes(term));
    if (all(title)) return [[terms.length && title.startsWith(terms[0] ?? "") ? 0 : 1, node]];
    return all(`${title} ${kindOf(node.type)} ${words(node.text)}`) ? [[2, node]] : [];
  });
  return ranked.sort(([a, x], [b, y]) => a - b || x.id - y.id).map(([, node]) => node);
}
