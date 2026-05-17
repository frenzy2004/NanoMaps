const TWO_PI = Math.PI * 2;

export const vascularModelProfiles = {
  curated: {
    label: "Curated NanoMaps demo",
    shortLabel: "Curated",
    detail: "Hand-authored challenge maps used by the original NanoMaps prototype."
  },
  svvascularize: {
    label: "svVascularize-style hemodynamic tree",
    shortLabel: "svVascularize",
    detail: "Procedural arterial tree with Murray-law radii, terminal demand, pressure drops, and flow-derived speeds.",
    depth: 5,
    rootRadius: 0.017,
    minRadius: 0.0038,
    branchiness: 0.18,
    targetDemand: 4.8,
    terminalDemand: 0.78,
    spread: 0.68,
    length: 0.19,
    lengthDecay: 0.74,
    perfusionScale: 1.35,
    collateralChance: 0.08
  },
  vascusynth: {
    label: "VascuSynth-style terminal growth",
    shortLabel: "VascuSynth",
    detail: "Demand-weighted synthetic vascular tree with dense terminals and oxygen-map inspired growth bias.",
    depth: 6,
    rootRadius: 0.0165,
    minRadius: 0.0032,
    branchiness: 0.34,
    targetDemand: 5.4,
    terminalDemand: 0.62,
    spread: 0.82,
    length: 0.16,
    lengthDecay: 0.72,
    perfusionScale: 1.18,
    collateralChance: 0.04
  },
  vmtk: {
    label: "VMTK-style centerline graph",
    shortLabel: "VMTK",
    detail: "Centerline-like arterial graph with smoothed branches and a few collateral graph edges.",
    depth: 5,
    rootRadius: 0.016,
    minRadius: 0.0035,
    branchiness: 0.12,
    targetDemand: 4.2,
    terminalDemand: 0.72,
    spread: 0.56,
    length: 0.18,
    lengthDecay: 0.76,
    perfusionScale: 1.24,
    collateralChance: 0.24
  }
};

export function buildV2VascularGraph(options = {}) {
  const {
    territory = "brain",
    engine = "svvascularize",
    tumorPosition = 0,
    treeSeed = 0,
    tumorPositions = []
  } = options;
  const profile = vascularModelProfiles[engine] || vascularModelProfiles.svvascularize;
  const rng = mulberry32(seedFor(territory, engine, treeSeed, tumorPosition));
  const territoryInfo = makeTerritoryInfo(territory, tumorPosition, tumorPositions);
  const graph = growProceduralTree(territoryInfo, profile, rng);

  if (engine === "vmtk") {
    addCenterlineCollateralEdges(graph, profile, rng);
  }

  solveHemodynamics(graph, profile, rng);
  graph.metadata = {
    engine,
    engineLabel: profile.label,
    territory,
    territoryLabel: territoryInfo.label,
    sourcePattern: profile.detail,
    repoIdeas: repoIdeasFor(engine),
    hemodynamics: graph.hemodynamics
  };
  return graph;
}

function seedFor(territory, engine, treeSeed, tumorPosition) {
  const text = `${territory}:${engine}`;
  let hash = 2166136261;
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0) + treeSeed * 1009 + tumorPosition * 131;
}

function mulberry32(seed) {
  return function random() {
    let t = seed += 0x6d2b79f5;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function smoothstep(t) {
  const x = clamp(t, 0, 1);
  return x * x * (3 - 2 * x);
}

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function angleTo(a, b) {
  return Math.atan2(b.y - a.y, b.x - a.x);
}

function makeTerritoryInfo(territory, tumorPosition, tumorPositions) {
  if (territory === "liver") {
    return {
      label: "hepatic arterial tree",
      root: { x: 0.07, y: 0.5, label: "hepatic artery" },
      entry: { x: 0.2, y: 0.5, label: "porta hepatis" },
      target: { x: 0.84, y: 0.6, label: "tumor lobe" },
      rootAngle: 0.02,
      bounds: { minX: 0.06, maxX: 0.94, minY: 0.12, maxY: 0.88 },
      terminalLabels: ["segment II", "segment III", "segment VI", "segment VIII", "healthy lobe"],
      terminalOrgan: "liver"
    };
  }

  if (territory === "coronary") {
    return {
      label: "coronary centerline tree",
      root: { x: 0.08, y: 0.43, label: "coronary ostium" },
      entry: { x: 0.23, y: 0.4, label: "LAD trunk" },
      target: { x: 0.82, y: 0.34, label: "target plaque" },
      rootAngle: -0.08,
      bounds: { minX: 0.06, maxX: 0.94, minY: 0.15, maxY: 0.82 },
      terminalLabels: ["diagonal bed", "septal bed", "distal bed", "off-target branch"],
      terminalOrgan: "other"
    };
  }

  const tumor = tumorPositions[tumorPosition] || { x: 0.91, y: 0.37, label: "High-flow branch cluster" };
  return {
    label: "brain M2/M3 arterial tree",
    root: { x: 0.07, y: 0.64, label: "ICA inlet" },
    entry: { x: 0.2, y: 0.56, label: "internal carotid" },
    target: { x: tumor.x, y: tumor.y, label: "glioblastoma basin" },
    rootAngle: -0.16,
    bounds: { minX: 0.06, maxX: 0.94, minY: 0.13, maxY: 0.82 },
    terminalLabels: ["cortical outlet", "deep collateral", "healthy tissue", "posterior bed"],
    terminalOrgan: "brain"
  };
}

function growProceduralTree(territory, profile, rng) {
  const nodes = [];
  const edges = [];
  const branchNodes = [];
  let idCounter = 0;

  const rootId = addNode(nodes, "root", territory.root.x, territory.root.y, territory.root.label, false, {
    demand: profile.terminalDemand,
    organ: territory.terminalOrgan
  });
  const entryId = addNode(nodes, "entry", territory.entry.x, territory.entry.y, territory.entry.label, false, {
    demand: profile.terminalDemand
  });
  edges.push(makeEdge(rootId, entryId, profile.rootRadius, 0.02, profile.perfusionScale));

  const target = {
    id: "target",
    x: territory.target.x,
    y: territory.target.y,
    label: territory.target.label,
    target: true,
    demand: profile.targetDemand,
    organ: "tumor"
  };

  const startAngle = angleTo(territory.entry, target) * 0.55 + territory.rootAngle * 0.45;

  function addBranch(parentId, origin, angle, length, depth, targetLine, parentDemand) {
    if (depth <= 0 || length < 0.035) {
      const label = terminalLabel(territory, idCounter);
      const terminalPoint = boundedPoint(origin, angle, Math.max(0.026, length * 0.72), territory.bounds);
      const nodeId = addNode(nodes, `term${idCounter++}`, terminalPoint.x, terminalPoint.y, label, false, {
        demand: parentDemand * (0.7 + rng() * 0.7),
        organ: territory.terminalOrgan
      });
      edges.push(makeEdge(parentId, nodeId, profile.minRadius, 0, parentDemand));
      return;
    }

    const splitCount = rng() < profile.branchiness && depth < profile.depth - 1 ? 3 : 2;
    const targetIndex = targetLine ? Math.floor(splitCount / 2) : -1;

    for (let i = 0; i < splitCount; i += 1) {
      const branchT = splitCount === 1 ? 0.5 : i / (splitCount - 1);
      const signed = branchT * 2 - 1;
      const pull = targetLine && i === targetIndex ? 0.74 : 0.18;
      const desired = angleTo(origin, target);
      const spread = profile.spread * (0.62 + rng() * 0.72) * (1 + (profile.depth - depth) * 0.04);
      const nextAngle = angle * (1 - pull) + desired * pull + signed * spread + (rng() - 0.5) * 0.28;
      const localLength = length * (0.84 + rng() * 0.34) * (targetLine && i === targetIndex ? 1.08 : 0.92);
      const point = boundedPoint(origin, nextAngle, localLength, territory.bounds);
      const nodeId = addNode(nodes, `n${idCounter++}`, point.x, point.y, branchLabel(territory, depth, i), false, {
        demand: parentDemand
      });
      branchNodes.push(nodeId);
      const curve = (rng() - 0.5) * 0.085 + signed * 0.025;
      edges.push(makeEdge(parentId, nodeId, profile.minRadius, curve, parentDemand));

      const childDemand = parentDemand * (targetLine && i === targetIndex ? 0.78 : 0.46 + rng() * 0.25);
      addBranch(
        nodeId,
        point,
        nextAngle,
        localLength * profile.lengthDecay,
        depth - 1,
        targetLine && i === targetIndex,
        childDemand
      );
    }
  }

  addBranch(entryId, territory.entry, startAngle, profile.length, profile.depth, true, profile.targetDemand + 2.4);

  const feeder = nearestNode(nodes, target, (node) => node.id !== "root" && node.id !== "entry");
  nodes.push(target);
  const feederCurve = (target.y - feeder.y) * 0.08;
  edges.push(makeEdge(feeder.id, target.id, profile.minRadius, feederCurve, profile.targetDemand * 1.18));

  return {
    nodes,
    edges,
    targetId: target.id,
    branchNodes
  };
}

function addNode(nodes, id, x, y, label, target = false, extra = {}) {
  const node = { id, x, y, label, target, ...extra };
  nodes.push(node);
  return id;
}

function makeEdge(from, to, radius, curve = 0, flow = 1) {
  return { from, to, radius, curve, flow };
}

function boundedPoint(origin, angle, length, bounds) {
  const x = clamp(origin.x + Math.cos(angle) * length, bounds.minX, bounds.maxX);
  const y = clamp(origin.y + Math.sin(angle) * length, bounds.minY, bounds.maxY);
  return { x, y };
}

function branchLabel(territory, depth, index) {
  if (territory.label.includes("brain")) {
    const level = Math.max(1, 6 - depth);
    return level <= 1 ? "M1 trunk" : `M${Math.min(4, level)} branch ${index + 1}`;
  }
  if (territory.label.includes("hepatic")) {
    return depth > 3 ? "lobar artery" : `segmental branch ${index + 1}`;
  }
  return depth > 3 ? "LAD branch" : `distal branch ${index + 1}`;
}

function terminalLabel(territory, index) {
  const labels = territory.terminalLabels;
  return labels[index % labels.length];
}

function nearestNode(nodes, point, predicate = () => true) {
  let best = nodes.find(predicate) || nodes[0];
  let bestD = Infinity;
  nodes.forEach((node) => {
    if (!predicate(node)) return;
    const d = distance(node, point);
    if (d < bestD) {
      best = node;
      bestD = d;
    }
  });
  return best;
}

function addCenterlineCollateralEdges(graph, profile, rng) {
  const candidates = graph.nodes.filter((node) => !node.target && node.id !== "root" && node.id !== "entry");
  const added = new Set();
  candidates.forEach((node, index) => {
    if (rng() > profile.collateralChance) return;
    const neighbor = nearestNode(candidates, node, (candidate) => {
      if (candidate.id === node.id) return false;
      if (Math.abs(candidate.x - node.x) > 0.26) return false;
      if (Math.abs(candidate.y - node.y) > 0.22) return false;
      return candidate.x > node.x || index % 3 === 0;
    });
    if (!neighbor || neighbor.id === node.id) return;
    const key = [node.id, neighbor.id].sort().join(":");
    if (added.has(key)) return;
    added.add(key);
    graph.edges.push(makeEdge(node.id, neighbor.id, profile.minRadius * 0.82, (rng() - 0.5) * 0.04, 0.24));
  });
}

function solveHemodynamics(graph, profile, rng) {
  const nodeMap = new Map(graph.nodes.map((node) => [node.id, node]));
  const outgoing = new Map(graph.nodes.map((node) => [node.id, []]));
  graph.edges.forEach((edge) => {
    if (!outgoing.has(edge.from)) outgoing.set(edge.from, []);
    outgoing.get(edge.from).push(edge);
  });

  const memo = new Map();
  function downstreamDemand(nodeId, stack = new Set()) {
    if (memo.has(nodeId)) return memo.get(nodeId);
    const node = nodeMap.get(nodeId);
    if (!node) return profile.terminalDemand;
    if (node.target) return profile.targetDemand;
    if (stack.has(nodeId)) return profile.terminalDemand * 0.25;
    const next = outgoing.get(nodeId) || [];
    if (!next.length) {
      const demand = node.demand || profile.terminalDemand * (0.75 + rng() * 0.6);
      memo.set(nodeId, demand);
      return demand;
    }
    stack.add(nodeId);
    const demand = next.reduce((acc, edge) => acc + downstreamDemand(edge.to, stack), 0);
    stack.delete(nodeId);
    const adjusted = Math.max(profile.terminalDemand * 0.35, demand);
    memo.set(nodeId, adjusted);
    return adjusted;
  }

  let maxFlow = 0;
  graph.edges.forEach((edge) => {
    const from = nodeMap.get(edge.from);
    const to = nodeMap.get(edge.to);
    const d = Math.max(0.035, distance(from, to));
    const downstream = downstreamDemand(edge.to);
    edge.lengthHint = d;
    edge.flow = Math.max(0.04, downstream * profile.perfusionScale * (0.86 + rng() * 0.22));
    maxFlow = Math.max(maxFlow, edge.flow);
  });

  graph.edges.forEach((edge) => {
    const flowRatio = edge.flow / Math.max(0.01, maxFlow);
    const murrayRadius = profile.rootRadius * Math.pow(flowRatio, 1 / 3);
    const lengthPenalty = 1 - clamp(edge.lengthHint * 0.18, 0, 0.08);
    edge.radius = clamp(murrayRadius * lengthPenalty, profile.minRadius, profile.rootRadius);
    edge.pressureDrop = edge.flow * edge.lengthHint / Math.max(0.000001, edge.radius ** 4) * 0.0000022;
    edge.wallShear = edge.flow / Math.max(0.000001, edge.radius ** 3);
    edge.oxygenation = clamp(0.58 + 0.28 * flowRatio + (rng() - 0.5) * 0.08, 0.35, 0.98);
    edge.targetAffinity = nodeMap.get(edge.to)?.target ? 1 : 1 / Math.max(0.05, distance(nodeMap.get(edge.to), nodeMap.get(graph.targetId)));
  });

  assignPressure("root", 92, outgoing, nodeMap, new Set());

  const shearValues = graph.edges.map((edge) => edge.wallShear);
  const maxShear = Math.max(...shearValues, 1);
  graph.edges.forEach((edge) => {
    edge.wallShearNorm = edge.wallShear / maxShear;
    edge.pressureGradient = edge.pressureDrop / Math.max(0.04, edge.lengthHint);
  });

  graph.hemodynamics = {
    maxFlow,
    meanFlow: graph.edges.reduce((acc, edge) => acc + edge.flow, 0) / Math.max(1, graph.edges.length),
    maxShear,
    terminalDemand: downstreamDemand("root"),
    pressureRoot: 92,
    pressureTarget: nodeMap.get(graph.targetId)?.pressure ?? 70
  };
}

function assignPressure(nodeId, pressure, outgoing, nodeMap, seen) {
  const node = nodeMap.get(nodeId);
  if (!node || seen.has(nodeId)) return;
  seen.add(nodeId);
  node.pressure = pressure;
  const next = outgoing.get(nodeId) || [];
  next.forEach((edge) => {
    edge.pressureIn = pressure;
    edge.pressureOut = Math.max(28, pressure - edge.pressureDrop);
    assignPressure(edge.to, edge.pressureOut, outgoing, nodeMap, seen);
  });
  seen.delete(nodeId);
}

function repoIdeasFor(engine) {
  if (engine === "vascusynth") return ["sfu-mial/VascuSynth", "synthetic terminal demand maps"];
  if (engine === "vmtk") return ["vmtk/vmtk", "megdec/vascularmd", "centerline-to-surface graph thinking"];
  return ["SimVascular/svVascularize", "INSIGNEO/openBF", "1D hemodynamic flow fields"];
}
