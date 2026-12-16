// wires a node the picker has just added to the slots it was asked for

export interface WireNode {
  type?: string;
  // gives nothing when either end has no such slot
  connect(slot: number, target: WireNode, targetSlot: number): unknown;
}

export interface WireEnd {
  node: WireNode;
  slot: number;
}

// `from` is the output to feed the node, `to` the input it feeds. both are given for a node added on a wire
export function wireNewNode(node: WireNode, from: WireEnd | null, to: WireEnd | null) {
  // an Inspector's first input is what its signals are plotted against, not one of them
  const input = node.type === "Display/inspector" ? 1 : 0;
  const fed = from ? from.node.connect(from.slot, node, input) : null;
  // into a wire's far end only when its source reaches the node, so a node with no input
  // (a Constant) or no output (an Inspector) never takes the wire away
  if (to && (!from || fed)) node.connect(0, to.node, to.slot);
}
