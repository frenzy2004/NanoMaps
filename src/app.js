import { sources } from "./sources.js";
import { buildV2VascularGraph, vascularModelProfiles } from "./vascular-models.js";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const canvas = document.getElementById("simCanvas");
const ctx = canvas.getContext("2d");
const sceneCanvas = document.getElementById("sceneCanvas");
const canvasWrap = document.querySelector(".canvas-wrap");

const WORLD_MM = 84;
const TWO_PI = Math.PI * 2;
const WORLD3D = { x: 96, y: 62, z: 52 };
const state = {
  playing: false,
  time: 0,
  lastFrame: performance.now(),
  scenario: "brain",
  vascularEngine: "svvascularize",
  estimator: "tapf",
  graph: null,
  rng: mulberry32(42),
  robot: null,
  particles: [],
  particleCount: 640,
  injectionCount: 80,
  swarm: [],
  outcomes: {},
  onTargetHistory: [],
  stopWhenDone: true,
  simulationSpeed: 8,
  tumorPosition: 0,
  treeSeed: 0,
  sceneMode: "3d",
  noiseMm: 1.2,
  dropout: 0.42,
  steering: 0.64,
  pulsatility: 0.31,
  tortuosity: 0.58,
  microDensity: 0.72,
  imagingView: "fused",
  clinicalRendering: true,
  activeSensing: true,
  forceScan: false,
  observation: null,
  lastObservationTime: -99,
  lastImageTime: -99,
  freezeEstimate: { x: 0.08, y: 0.68 },
  kalman: { x: 0.08, y: 0.68, vx: 0, vy: 0, covariance: 0.02 },
  absorbed: 0,
  delivered: 0,
  entropy: 0,
  confidence: 0,
  meanErrorMm: 0,
  branchStates: 0,
  duty: [],
  imagingNow: false
};

const outcomeKeys = ["tumor", "liver", "spleen", "lung", "kidney", "brain", "other"];
const outcomeColors = {
  tumor: "#21f59a",
  liver: "#ff6b5f",
  spleen: "#b58aff",
  lung: "#6fa8ff",
  kidney: "#ffc43d",
  brain: "#ff8a3d",
  other: "#6b7280"
};

const tumorPositions = [
  { label: "High-flow branch cluster", anchor: "m3b", x: 0.91, y: 0.37 },
  { label: "Upper lateral cluster", anchor: "m3a", x: 0.88, y: 0.22 },
  { label: "Anterior branch cluster", anchor: "circleA", x: 0.42, y: 0.37 },
  { label: "Upper medial cluster", anchor: "m2a", x: 0.73, y: 0.28 },
  { label: "Contralateral cluster", anchor: "basilar", x: 0.43, y: 0.78 },
  { label: "Lower lateral cluster", anchor: "m3c", x: 0.91, y: 0.58 },
  { label: "Posterior cluster", anchor: "posterior", x: 0.69, y: 0.75 },
  { label: "Lower medial cluster", anchor: "m2b", x: 0.74, y: 0.57 },
  { label: "Deep central cluster", anchor: "deep", x: 0.75, y: 0.66 }
];

const threeLabelOverrides = {
  root: "ICA inlet",
  ica: "Internal carotid",
  circleA: "Anterior circle",
  circleB: "Communicating arc",
  basilar: "Basilar branch",
  posterior: "Posterior branch",
  m1: "M1 trunk",
  m2a: "M2 superior",
  m2b: "M2 inferior",
  m3a: "M3 cortical",
  m3b: "Tumor feeder",
  m3c: "Off-target branch",
  deep: "Deep collateral",
  target: "Glioblastoma basin",
  sinkA: "Cortical outlet",
  sinkC: "Healthy tissue"
};

const els = {
  modeReadout: document.getElementById("modeReadout"),
  clockReadout: document.getElementById("clockReadout"),
  confidenceReadout: document.getElementById("confidenceReadout"),
  targetReadout: document.getElementById("targetReadout"),
  obsReadout: document.getElementById("obsReadout"),
  entropyReadout: document.getElementById("entropyReadout"),
  errorReadout: document.getElementById("errorReadout"),
  playPauseButton: document.getElementById("playPauseButton"),
  resetButton: document.getElementById("resetButton"),
  newTreeButton: document.getElementById("newTreeButton"),
  estimatorSelect: document.getElementById("estimatorSelect"),
  scenarioSelect: document.getElementById("scenarioSelect"),
  vascularEngineSelect: document.getElementById("vascularEngineSelect"),
  sceneModeSelect: document.getElementById("sceneModeSelect"),
  viewSelect: document.getElementById("viewSelect"),
  tumorPositionSelect: document.getElementById("tumorPositionSelect"),
  particleSlider: document.getElementById("particleSlider"),
  noiseSlider: document.getElementById("noiseSlider"),
  dropoutSlider: document.getElementById("dropoutSlider"),
  steeringSlider: document.getElementById("steeringSlider"),
  pulseSlider: document.getElementById("pulseSlider"),
  tortuositySlider: document.getElementById("tortuositySlider"),
  microSlider: document.getElementById("microSlider"),
  speedSlider: document.getElementById("speedSlider"),
  activeSensingToggle: document.getElementById("activeSensingToggle"),
  realismToggle: document.getElementById("realismToggle"),
  stopWhenDoneToggle: document.getElementById("stopWhenDoneToggle"),
  particleLabel: document.getElementById("particleLabel"),
  noiseLabel: document.getElementById("noiseLabel"),
  dropoutLabel: document.getElementById("dropoutLabel"),
  steeringLabel: document.getElementById("steeringLabel"),
  pulseLabel: document.getElementById("pulseLabel"),
  tortuosityLabel: document.getElementById("tortuosityLabel"),
  microLabel: document.getElementById("microLabel"),
  speedControlLabel: document.getElementById("speedControlLabel"),
  inTransitMetric: document.getElementById("inTransitMetric"),
  deliveredMetric: document.getElementById("deliveredMetric"),
  clearedMetric: document.getElementById("clearedMetric"),
  injectedMetric: document.getElementById("injectedMetric"),
  organChart: document.getElementById("organChart"),
  targetChart: document.getElementById("targetChart"),
  modelSummary: document.getElementById("modelSummary"),
  vascularStats: document.getElementById("vascularStats"),
  sourceList: document.getElementById("sourceList")
};

const threeState = {
  renderer: null,
  scene: null,
  camera: null,
  controls: null,
  vessels: null,
  micro: null,
  labels: null,
  dynamic: null,
  swarmMesh: null,
  swarmGlowMesh: null,
  truthMesh: null,
  estimateMesh: null,
  targetMesh: null,
  beliefPoints: null,
  rebuildNeeded: true,
  tempMatrix: new THREE.Matrix4(),
  tempObject: new THREE.Object3D()
};

function mulberry32(seed) {
  return function random() {
    let t = seed += 0x6d2b79f5;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rng = state.rng) {
  const u = Math.max(1e-9, rng());
  const v = Math.max(1e-9, rng());
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(TWO_PI * v);
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function smoothstep(t) {
  return t * t * (3 - 2 * t);
}

function pseudo(index, salt = 0) {
  const value = Math.sin(index * 127.1 + salt * 311.7) * 43758.5453123;
  return value - Math.floor(value);
}

function makeGraph(kind) {
  if (state.vascularEngine !== "curated") {
    const generated = buildV2VascularGraph({
      territory: kind,
      engine: state.vascularEngine,
      tumorPosition: state.tumorPosition,
      treeSeed: state.treeSeed,
      tumorPositions
    });
    return finalizeGraph(generated.nodes, generated.edges, generated.targetId, generated.metadata);
  }
  if (kind === "liver") return buildLiverGraph();
  if (kind === "coronary") return buildCoronaryGraph();
  return buildBrainGraph();
}

function finalizeGraph(nodes, edges, targetId, metadata = {}) {
  const nodeMap = new Map(nodes.map((node) => [node.id, node]));
  const edgeMap = new Map();
  const outgoing = new Map(nodes.map((node) => [node.id, []]));

  edges.forEach((edge, index) => {
    const from = nodeMap.get(edge.from);
    const to = nodeMap.get(edge.to);
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const mid = { x: (from.x + to.x) / 2, y: (from.y + to.y) / 2 };
    const normal = { x: -dy, y: dx };
    const normalLen = Math.hypot(normal.x, normal.y) || 1;
    const curve = edge.curve || 0;
    edge.id = edge.id || `e${index}`;
    edge.length = Math.hypot(dx, dy);
    const seedIndex = index + state.treeSeed * 19;
    edge.phase = pseudo(seedIndex, 4) * TWO_PI;
    edge.depth = 0.18 + pseudo(seedIndex, 9) * 0.72;
    edge.taper = 0.58 + pseudo(seedIndex, 13) * 0.22;
    edge.tortuosity = (0.012 + pseudo(seedIndex, 21) * 0.02) * (edge.length < 0.2 ? 0.6 : 1);
    edge.control = {
      x: mid.x + (normal.x / normalLen) * curve,
      y: mid.y + (normal.y / normalLen) * curve
    };
    edge.flow = edge.flow || Math.pow(edge.radius, 4) / Math.max(0.08, edge.length);
    edge.pressureDrop = edge.pressureDrop || edge.flow * edge.length / Math.max(0.000001, edge.radius ** 4) * 0.0000016;
    edge.wallShear = edge.wallShear || edge.flow / Math.max(0.000001, edge.radius ** 3);
    edge.oxygenation = edge.oxygenation ?? clamp(0.52 + Math.sqrt(edge.flow) * 0.08, 0.35, 0.96);
    edge.speedMm = 0.95 + edge.radius * 6.5 + Math.sqrt(edge.flow) * 0.24;
    edgeMap.set(edge.id, edge);
    outgoing.get(edge.from).push(edge);
  });

  nodes.forEach((item, index) => {
    const touches = edges.filter((edge) => edge.from === item.id || edge.to === item.id);
    const avgDepth = touches.length
      ? touches.reduce((acc, edge) => acc + edge.depth, 0) / touches.length
      : 0.5 + (pseudo(index, 52) - 0.5) * 0.3;
    item.depth = clamp(avgDepth + (pseudo(index + state.treeSeed * 7, 54) - 0.5) * 0.18, 0.08, 0.92);
  });

  const target = nodeMap.get(targetId);
  const microVessels = makeMicroVessels(nodes, edges, nodeMap, outgoing, targetId);
  const flowStats = summarizeFlow(edges);
  return { nodes, edges, nodeMap, edgeMap, outgoing, target, targetId, microVessels, metadata: { ...metadata, flowStats } };
}

function summarizeFlow(edges) {
  const maxFlow = Math.max(...edges.map((edge) => edge.flow || 0), 0);
  const meanFlow = edges.reduce((acc, edge) => acc + (edge.flow || 0), 0) / Math.max(1, edges.length);
  const maxPressureDrop = Math.max(...edges.map((edge) => edge.pressureDrop || 0), 0);
  const maxShear = Math.max(...edges.map((edge) => edge.wallShear || 0), 0);
  return { maxFlow, meanFlow, maxPressureDrop, maxShear };
}

function makeMicroVessels(nodes, edges, nodeMap, outgoing, targetId) {
  const terminalNodes = nodes.filter((item) => (outgoing.get(item.id) || []).length === 0 || item.target);
  const bedCenters = [
    ...new Map(
      [...terminalNodes, nodeMap.get(targetId)]
        .filter(Boolean)
        .map((item) => [item.id, item])
    ).values()
  ];
  const micro = [];
  bedCenters.forEach((center, bedIndex) => {
    const count = center.target ? 28 : 4;
    const centerDepth = center.depth ?? 0.5;
    for (let i = 0; i < count; i += 1) {
      const angle = pseudo(i + bedIndex * 31, 5) * TWO_PI;
      const length = center.target
        ? 0.02 + pseudo(i + bedIndex * 31, 8) * 0.062
        : 0.012 + pseudo(i + bedIndex * 31, 8) * 0.028;
      const bend = (pseudo(i + bedIndex * 31, 12) - 0.5) * (center.target ? 0.032 : 0.014);
      const p0 = { x: center.x, y: center.y };
      const p1 = {
        x: clamp(center.x + Math.cos(angle) * length * 0.45 + Math.cos(angle + 1.6) * bend, 0.02, 0.98),
        y: clamp(center.y + Math.sin(angle) * length * 0.45 + Math.sin(angle + 1.6) * bend, 0.04, 0.96)
      };
      const p2 = {
        x: clamp(center.x + Math.cos(angle) * length + Math.cos(angle + 1.6) * bend * 1.8, 0.02, 0.98),
        y: clamp(center.y + Math.sin(angle) * length + Math.sin(angle + 1.6) * bend * 1.8, 0.04, 0.96)
      };
      micro.push({
        points: [p0, p1, p2],
        radius: (center.target ? 0.0026 : 0.0022) * (0.72 + pseudo(i + bedIndex * 31, 15) * 0.55),
        depth: clamp(centerDepth + (pseudo(i + bedIndex * 31, 18) - 0.5) * (center.target ? 0.18 : 0.08), 0.04, 0.96),
        phase: pseudo(i + bedIndex * 31, 23) * TWO_PI,
        target: center.target
      });
    }
  });

  edges.forEach((edge, index) => {
    const sprouts = edge.radius > 0.008 ? 2 : 1;
    for (let i = 0; i < sprouts; i += 1) {
      const u = 0.18 + pseudo(index * 11 + i, 4) * 0.72;
      const base = rawPositionFromMap(edge, u, nodeMap);
      const tan = rawTangentFromMap(edge, u, nodeMap);
      const side = pseudo(index * 11 + i, 7) > 0.5 ? 1 : -1;
      const len = 0.012 + pseudo(index * 11 + i, 11) * 0.024;
      const normal = { x: -tan.y * side, y: tan.x * side };
      micro.push({
        points: [
          base,
          { x: clamp(base.x + normal.x * len * 0.55 + tan.x * len * 0.2, 0.02, 0.98), y: clamp(base.y + normal.y * len * 0.55 + tan.y * len * 0.2, 0.04, 0.96) },
          { x: clamp(base.x + normal.x * len, 0.02, 0.98), y: clamp(base.y + normal.y * len, 0.04, 0.96) }
        ],
        radius: edge.radius * 0.22,
        depth: clamp(edge.depth + (pseudo(index * 11 + i, 14) - 0.5) * 0.1, 0.04, 0.96),
        phase: pseudo(index * 11 + i, 19) * TWO_PI,
        target: false
      });
    }
  });
  return micro;
}

function buildBrainGraph() {
  const tumor = tumorPositions[state.tumorPosition] || tumorPositions[0];
  const nodes = [
    node("root", 0.08, 0.66, "ICA inlet"),
    node("ica", 0.18, 0.57, "internal carotid"),
    node("circleA", 0.3, 0.51, "anterior circle"),
    node("circleB", 0.42, 0.53, "communicating arc"),
    node("basilar", 0.31, 0.73, "basilar"),
    node("posterior", 0.52, 0.72, "posterior branch"),
    node("m1", 0.52, 0.47, "M1"),
    node("m2a", 0.64, 0.34, "M2 superior"),
    node("m2b", 0.65, 0.51, "M2 inferior"),
    node("m3a", 0.78, 0.24, "M3 cortical"),
    node("m3b", 0.82, 0.38, "tumor feeder"),
    node("m3c", 0.8, 0.56, "off-target"),
    node("deep", 0.71, 0.67, "deep collateral"),
    node("target", tumor.x, tumor.y, "glioblastoma basin", true),
    node("sinkA", 0.9, 0.22, "cortex"),
    node("sinkC", 0.91, 0.58, "healthy tissue")
  ];
  const edges = [
    edge("root", "ica", 0.016, 0.11, 6.2),
    edge("ica", "circleA", 0.014, -0.04, 4.4),
    edge("circleA", "circleB", 0.012, 0.04, 3.8),
    edge("circleB", "m1", 0.013, -0.04, 4.9),
    edge("m1", "m2a", 0.01, -0.03, 2.7),
    edge("m1", "m2b", 0.0105, 0.05, 3.1),
    edge("m2a", "m3a", 0.007, -0.02, 1.4),
    edge("m2a", "m3b", 0.0068, 0.04, 1.3),
    edge("m2b", "m3b", 0.0072, -0.03, 1.6),
    edge("m2b", "m3c", 0.0082, 0.03, 2.1),
    edge(tumor.anchor, "target", 0.0058, 0.01, 0.9),
    edge("m3a", "sinkA", 0.005, -0.02, 0.7),
    edge("m3c", "sinkC", 0.0058, 0.03, 0.9),
    edge("circleA", "basilar", 0.008, 0.02, 0.8),
    edge("basilar", "posterior", 0.009, -0.02, 1.0),
    edge("posterior", "circleB", 0.007, 0.04, 0.55),
    edge("posterior", "deep", 0.0068, -0.02, 1.1),
    edge("deep", "m3c", 0.0055, 0.02, 0.6)
  ];
  return finalizeGraph(nodes, edges, "target");
}

function buildLiverGraph() {
  const nodes = [
    node("root", 0.08, 0.5, "hepatic artery"),
    node("porta", 0.22, 0.5, "porta hepatis"),
    node("left", 0.38, 0.35, "left lobe"),
    node("right", 0.39, 0.62, "right lobe"),
    node("seg2", 0.58, 0.23, "segment II"),
    node("seg3", 0.59, 0.41, "segment III"),
    node("seg6", 0.6, 0.61, "segment VI"),
    node("seg8", 0.62, 0.76, "segment VIII"),
    node("tumor", 0.83, 0.61, "tumor lobe", true),
    node("healthyA", 0.84, 0.27, "healthy lobe"),
    node("healthyB", 0.84, 0.77, "healthy lobe")
  ];
  const edges = [
    edge("root", "porta", 0.018, 0.04, 8.2),
    edge("porta", "left", 0.013, -0.04, 3.5),
    edge("porta", "right", 0.014, 0.05, 4.5),
    edge("left", "seg2", 0.008, -0.03, 1.4),
    edge("left", "seg3", 0.009, 0.04, 1.7),
    edge("right", "seg6", 0.009, -0.03, 2.2),
    edge("right", "seg8", 0.01, 0.04, 2.4),
    edge("seg6", "tumor", 0.006, -0.03, 1.2),
    edge("seg2", "healthyA", 0.0055, 0.01, 0.8),
    edge("seg8", "healthyB", 0.0065, 0.02, 1.0),
    edge("seg3", "tumor", 0.0052, -0.05, 0.52)
  ];
  return finalizeGraph(nodes, edges, "tumor");
}

function buildCoronaryGraph() {
  const nodes = [
    node("root", 0.09, 0.42, "coronary ostium"),
    node("lad", 0.25, 0.39, "LAD"),
    node("diag1", 0.42, 0.26, "diagonal"),
    node("mid", 0.43, 0.45, "mid LAD"),
    node("septal", 0.57, 0.56, "septal"),
    node("distal", 0.61, 0.38, "distal LAD"),
    node("tumor", 0.82, 0.34, "target plaque", true),
    node("side", 0.77, 0.62, "off-target branch"),
    node("sink", 0.88, 0.2, "distal bed")
  ];
  const edges = [
    edge("root", "lad", 0.014, -0.02, 5.8),
    edge("lad", "diag1", 0.008, -0.04, 1.7),
    edge("lad", "mid", 0.012, 0.03, 4.2),
    edge("mid", "septal", 0.0065, 0.04, 1.0),
    edge("mid", "distal", 0.0095, -0.02, 2.6),
    edge("distal", "tumor", 0.0056, -0.03, 1.1),
    edge("septal", "side", 0.005, 0.02, 0.7),
    edge("distal", "sink", 0.0048, -0.04, 0.8),
    edge("side", "distal", 0.0042, -0.02, 0.35)
  ];
  return finalizeGraph(nodes, edges, "tumor");
}

function node(id, x, y, label, target = false) {
  return { id, x, y, label, target };
}

function edge(from, to, radius, curve, flow) {
  return { from, to, radius, curve, flow };
}

function resetSimulation() {
  state.playing = false;
  els.playPauseButton.textContent = "Start";
  state.particleCount = Math.max(360, state.injectionCount * 8);
  const seedBase = state.scenario === "brain" ? 42 : state.scenario === "liver" ? 89 : 133;
  const engineOffset = { curated: 0, svvascularize: 401, vascusynth: 733, vmtk: 911 }[state.vascularEngine] || 0;
  const seed = seedBase + engineOffset + state.treeSeed * 101 + state.tumorPosition * 17;
  state.rng = mulberry32(seed);
  state.graph = makeGraph(state.scenario);
  threeState.rebuildNeeded = true;
  state.time = 0;
  state.absorbed = 0;
  state.delivered = 0;
  state.outcomes = Object.fromEntries(outcomeKeys.map((key) => [key, 0]));
  state.onTargetHistory = [];
  state.duty = [];
  state.observation = null;
  state.lastObservationTime = -99;
  state.lastImageTime = -99;
  const first = state.graph.outgoing.get("root")[0];
  state.robot = { edge: first.id, u: 0.04, speedMm: first.speedMm };
  const start = positionOnEdge(first, 0.04);
  state.freezeEstimate = { ...start };
  state.kalman = { x: start.x, y: start.y, vx: 0, vy: 0, covariance: 0.018 };
  initParticles();
  initSwarm();
  updateMetrics();
  drawDashboardCharts();
}

function initParticles() {
  const first = state.graph.outgoing.get("root")[0];
  state.particles = Array.from({ length: state.particleCount }, () => ({
    edge: first.id,
    u: clamp(0.04 + gaussian() * 0.01, 0, 1),
    weight: 1 / state.particleCount
  }));
}

function initSwarm() {
  const first = state.graph.outgoing.get("root")[0];
  state.swarm = Array.from({ length: state.injectionCount }, (_, index) => ({
    id: index,
    edge: first.id,
    u: clamp(0.01 + state.rng() * 0.06, 0, 0.2),
    status: "transit",
    organ: null,
    speedMm: first.speedMm * (0.78 + state.rng() * 0.42),
    delay: state.rng() * 0.35
  }));
}

function positionOnEdge(edge, u) {
  const raw = rawPositionOnEdge(edge, u);
  if (!state.clinicalRendering) return raw;
  const t = clamp(u, 0, 1);
  const tangent = rawTangent(edge, t);
  const normal = { x: -tangent.y, y: tangent.x };
  const envelope = Math.sin(Math.PI * t);
  const anatomicalWobble = Math.sin(t * Math.PI * 2.15 + edge.phase) * edge.tortuosity * state.tortuosity;
  const pulseShift = Math.sin(state.time * 4.2 + edge.phase) * state.pulsatility * 0.0025 * envelope;
  return {
    x: raw.x + normal.x * envelope * anatomicalWobble + normal.x * pulseShift,
    y: raw.y + normal.y * envelope * anatomicalWobble + normal.y * pulseShift
  };
}

function rawPositionOnEdge(edge, u) {
  return rawPositionFromMap(edge, u, state.graph.nodeMap);
}

function rawPositionFromMap(edge, u, nodeMap) {
  const to = nodeMap.get(edge.to);
  const start = nodeMap.get(edge.from);
  const t = clamp(u, 0, 1);
  const mt = 1 - t;
  return {
    x: mt * mt * start.x + 2 * mt * t * edge.control.x + t * t * to.x,
    y: mt * mt * start.y + 2 * mt * t * edge.control.y + t * t * to.y
  };
}

function edgeTangent(edge, u) {
  return rawTangent(edge, u);
}

function rawTangent(edge, u) {
  return rawTangentFromMap(edge, u, state.graph.nodeMap);
}

function rawTangentFromMap(edge, u, nodeMap) {
  const from = nodeMap.get(edge.from);
  const to = nodeMap.get(edge.to);
  const t = clamp(u, 0, 1);
  const dx = 2 * (1 - t) * (edge.control.x - from.x) + 2 * t * (to.x - edge.control.x);
  const dy = 2 * (1 - t) * (edge.control.y - from.y) + 2 * t * (to.y - edge.control.y);
  const len = Math.hypot(dx, dy) || 1;
  return { x: dx / len, y: dy / len };
}

function depthOnEdge(edge, u) {
  const from = state.graph.nodeMap.get(edge.from);
  const to = state.graph.nodeMap.get(edge.to);
  const bend = Math.sin(u * Math.PI) * (edge.depth - 0.5) * 0.18;
  return clamp(lerp(from.depth ?? edge.depth, to.depth ?? edge.depth, u) + bend, 0.04, 0.96);
}

function pointTo3D(point, depth = 0.5) {
  return new THREE.Vector3(
    (point.x - 0.5) * WORLD3D.x,
    (0.52 - point.y) * WORLD3D.y,
    (depth - 0.5) * WORLD3D.z
  );
}

function edgePoint3D(edge, u) {
  const p = positionOnEdge(edge, u);
  const d = depthOnEdge(edge, u) + Math.sin(u * Math.PI * 2 + edge.phase) * state.tortuosity * 0.035;
  return pointTo3D(p, d);
}

function initThree() {
  if (threeState.renderer) return;
  threeState.renderer = new THREE.WebGLRenderer({
    canvas: sceneCanvas,
    antialias: true,
    alpha: false
  });
  threeState.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  threeState.renderer.setClearColor(0x05080b, 1);
  threeState.renderer.outputColorSpace = THREE.SRGBColorSpace;

  threeState.scene = new THREE.Scene();
  threeState.scene.fog = new THREE.FogExp2(0x05080b, 0.006);
  threeState.camera = new THREE.PerspectiveCamera(48, 1, 0.1, 800);
  threeState.camera.position.set(-28, 42, 104);

  threeState.controls = new OrbitControls(threeState.camera, sceneCanvas);
  threeState.controls.enableDamping = true;
  threeState.controls.dampingFactor = 0.08;
  threeState.controls.target.set(5, 0, 0);
  threeState.controls.minDistance = 34;
  threeState.controls.maxDistance = 190;

  threeState.scene.add(new THREE.HemisphereLight(0xd8e8ff, 0x52151b, 2.2));
  const key = new THREE.DirectionalLight(0xffffff, 3.4);
  key.position.set(-30, 45, 40);
  threeState.scene.add(key);
  const rim = new THREE.PointLight(0x69d7cf, 3.2, 240);
  rim.position.set(45, 24, -40);
  threeState.scene.add(rim);

  addAxisSystem();
}

function addAxisSystem() {
  const axisGroup = new THREE.Group();
  axisGroup.name = "xyz-axis";
  const axisMatX = new THREE.LineBasicMaterial({ color: 0xff5f6b });
  const axisMatY = new THREE.LineBasicMaterial({ color: 0x21f59a });
  const axisMatZ = new THREE.LineBasicMaterial({ color: 0x6fa8ff });
  axisGroup.add(axisLine(new THREE.Vector3(-52, -34, -34), new THREE.Vector3(52, -34, -34), axisMatX));
  axisGroup.add(axisLine(new THREE.Vector3(-52, -34, -34), new THREE.Vector3(-52, 32, -34), axisMatY));
  axisGroup.add(axisLine(new THREE.Vector3(-52, -34, -34), new THREE.Vector3(-52, -34, 34), axisMatZ));
  const origin = new THREE.Vector3(-48, -30, -30);
  axisGroup.add(new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), origin, 38, 0xff5f6b, 5, 3));
  axisGroup.add(new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), origin, 30, 0x21f59a, 5, 3));
  axisGroup.add(new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), origin, 34, 0x6fa8ff, 5, 3));
  axisGroup.add(makeLabelSprite("X", 0xff5f6b, new THREE.Vector3(56, -34, -34), 5));
  axisGroup.add(makeLabelSprite("Y", 0x21f59a, new THREE.Vector3(-52, 36, -34), 5));
  axisGroup.add(makeLabelSprite("Z", 0x6fa8ff, new THREE.Vector3(-52, -34, 38), 5));
  const grid = new THREE.GridHelper(116, 24, 0x33404c, 0x1d2630);
  grid.position.y = -34;
  grid.rotation.y = Math.PI / 2;
  axisGroup.add(grid);
  threeState.scene.add(axisGroup);
}

function axisLine(a, b, material) {
  return new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]), material);
}

function labelColor(color) {
  return `#${color.toString(16).padStart(6, "0")}`;
}

function labelRgba(color, alpha) {
  const r = (color >> 16) & 255;
  const g = (color >> 8) & 255;
  const b = color & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function roundedLabelRect(labelCtx, x, y, width, height, radius) {
  const r = Math.min(radius, width / 2, height / 2);
  labelCtx.beginPath();
  labelCtx.moveTo(x + r, y);
  labelCtx.lineTo(x + width - r, y);
  labelCtx.quadraticCurveTo(x + width, y, x + width, y + r);
  labelCtx.lineTo(x + width, y + height - r);
  labelCtx.quadraticCurveTo(x + width, y + height, x + width - r, y + height);
  labelCtx.lineTo(x + r, y + height);
  labelCtx.quadraticCurveTo(x, y + height, x, y + height - r);
  labelCtx.lineTo(x, y + r);
  labelCtx.quadraticCurveTo(x, y, x + r, y);
  labelCtx.closePath();
}

function makeLabelSprite(text, color, position, scale = 4) {
  const labelCanvas = document.createElement("canvas");
  labelCanvas.width = 512;
  labelCanvas.height = 128;
  const labelCtx = labelCanvas.getContext("2d");
  labelCtx.clearRect(0, 0, labelCanvas.width, labelCanvas.height);
  let fontSize = 35;
  labelCtx.font = `800 ${fontSize}px Inter, Arial, sans-serif`;
  while (labelCtx.measureText(text).width > 430 && fontSize > 22) {
    fontSize -= 1;
    labelCtx.font = `800 ${fontSize}px Inter, Arial, sans-serif`;
  }
  const textWidth = labelCtx.measureText(text).width;
  const boxWidth = Math.min(486, textWidth + 54);
  const boxHeight = 62;
  const boxX = (labelCanvas.width - boxWidth) / 2;
  const boxY = 32;
  roundedLabelRect(labelCtx, boxX, boxY, boxWidth, boxHeight, 14);
  labelCtx.fillStyle = "rgba(3, 8, 13, 0.82)";
  labelCtx.fill();
  labelCtx.lineWidth = 2;
  labelCtx.strokeStyle = labelRgba(color, 0.58);
  labelCtx.stroke();
  labelCtx.beginPath();
  labelCtx.arc(boxX + 22, boxY + boxHeight / 2, 5, 0, TWO_PI);
  labelCtx.fillStyle = labelColor(color);
  labelCtx.fill();
  labelCtx.textAlign = "center";
  labelCtx.textBaseline = "middle";
  labelCtx.fillStyle = "#f4f8ff";
  labelCtx.shadowColor = labelRgba(color, 0.7);
  labelCtx.shadowBlur = 8;
  labelCtx.fillText(text, 266, 64);
  const texture = new THREE.CanvasTexture(labelCanvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
    map: texture,
    transparent: true,
    depthTest: false,
    depthWrite: false
  }));
  sprite.position.copy(position);
  sprite.scale.set(scale * 4, scale, 1);
  sprite.renderOrder = 30;
  return sprite;
}

function threeLabelText(nodeItem) {
  return threeLabelOverrides[nodeItem.id] || nodeItem.label;
}

function threeLabelOffset(nodeItem) {
  const offsets = {
    circleA: new THREE.Vector3(-2.5, 7.5, 5),
    circleB: new THREE.Vector3(-1, -7.2, 5),
    posterior: new THREE.Vector3(1, -7, 4),
    m1: new THREE.Vector3(0, 7, 3),
    m2a: new THREE.Vector3(1, 7, 5),
    m2b: new THREE.Vector3(1, -7, 5),
    m3b: new THREE.Vector3(4, 6.5, 6),
    target: new THREE.Vector3(5, 9, 7)
  };
  return (offsets[nodeItem.id] || new THREE.Vector3(0, 6.5, 4)).clone();
}

function addThreeLabel(text, color, anchor, offset, scale = 3) {
  const labelPos = anchor.clone().add(offset);
  const sprite = makeLabelSprite(text, color, labelPos, scale);
  threeState.labels.add(sprite);

  const leaderMat = new THREE.LineBasicMaterial({
    color,
    transparent: true,
    opacity: 0.34,
    depthTest: false,
    depthWrite: false
  });
  const leader = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([anchor, labelPos.clone().lerp(anchor, 0.2)]),
    leaderMat
  );
  leader.renderOrder = 29;
  threeState.labels.add(leader);
}

function shouldLabelNode(nodeItem, outgoing, labelCount = 0) {
  if (nodeItem.target) return true;
  if (state.vascularEngine === "curated") return outgoing.length > 1;
  if (nodeItem.id === "root" || nodeItem.id === "entry") return true;
  if (labelCount >= 12) return false;
  if (outgoing.length >= 3) return true;
  const label = nodeItem.label.toLowerCase();
  return outgoing.length > 1 && (
    label.includes("trunk") ||
    label.includes("lobar") ||
    label.includes("lad") ||
    (nodeItem.pressure || 0) > 84
  );
}

function connectedEdgeCount(nodeId) {
  if (!state.graph) return 0;
  return state.graph.edges.filter((edge) => edge.from === nodeId || edge.to === nodeId).length;
}

function vesselJoinOverlap(edge, endKey) {
  const nodeId = edge[endKey];
  const degree = connectedEdgeCount(nodeId);
  if (degree <= 1) {
    if (nodeId === "root") return 0.78;
    return nodeId === state.graph.targetId ? 0.08 : 0.28;
  }
  return clamp((edge.radius * 1.8) / Math.max(edge.length, 0.01), 0.022, 0.07);
}

function edgePoint3DExtended(edge, u) {
  if (u >= 0 && u <= 1) return edgePoint3D(edge, u);

  const sample = 0.045;
  if (u < 0) {
    const end = edgePoint3D(edge, 0);
    const inside = edgePoint3D(edge, sample);
    const distance = (end.distanceTo(inside) / sample) * Math.abs(u);
    return end.clone().addScaledVector(end.clone().sub(inside).normalize(), distance);
  }

  const end = edgePoint3D(edge, 1);
  const inside = edgePoint3D(edge, 1 - sample);
  const distance = (end.distanceTo(inside) / sample) * (u - 1);
  return end.clone().addScaledVector(end.clone().sub(inside).normalize(), distance);
}

function buildJoinedVesselPath(edge) {
  const start = -vesselJoinOverlap(edge, "from");
  const end = 1 + vesselJoinOverlap(edge, "to");
  const points = [];
  for (let i = 0; i <= 30; i += 1) {
    const t = i / 30;
    points.push(edgePoint3DExtended(edge, lerp(start, end, t)));
  }
  return points;
}

function buildVesselTubeGeometry(edge, points, radius, radialSegments = 14) {
  const positions = [];
  const uvs = [];
  const indices = [];
  const startTerminal = connectedEdgeCount(edge.from) <= 1;
  const endTerminal = connectedEdgeCount(edge.to) <= 1;
  const taperRings = 6;
  const ringCount = points.length;

  for (let i = 0; i < ringCount; i += 1) {
    const prev = points[Math.max(0, i - 1)];
    const current = points[i];
    const next = points[Math.min(ringCount - 1, i + 1)];
    const tangent = next.clone().sub(prev).normalize();
    const ref = Math.abs(tangent.y) < 0.86 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(0, 0, 1);
    const normal = new THREE.Vector3().crossVectors(tangent, ref).normalize();
    const binormal = new THREE.Vector3().crossVectors(tangent, normal).normalize();

    const t = i / Math.max(1, ringCount - 1);
    let scale = lerp(1, edge.taper, clamp(t, 0, 1));
    if (startTerminal) scale *= Math.max(0.04, smoothstep(clamp(i / taperRings, 0, 1)));
    if (endTerminal) scale *= Math.max(0.04, smoothstep(clamp((ringCount - 1 - i) / taperRings, 0, 1)));
    const ringRadius = radius * scale;

    for (let j = 0; j < radialSegments; j += 1) {
      const angle = (j / radialSegments) * TWO_PI;
      const radial = normal.clone().multiplyScalar(Math.cos(angle)).add(binormal.clone().multiplyScalar(Math.sin(angle)));
      const p = current.clone().addScaledVector(radial, ringRadius);
      positions.push(p.x, p.y, p.z);
      uvs.push(t, j / radialSegments);
    }
  }

  for (let i = 0; i < ringCount - 1; i += 1) {
    for (let j = 0; j < radialSegments; j += 1) {
      const a = i * radialSegments + j;
      const b = i * radialSegments + ((j + 1) % radialSegments);
      const c = (i + 1) * radialSegments + j;
      const d = (i + 1) * radialSegments + ((j + 1) % radialSegments);
      indices.push(a, c, b, b, c, d);
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setIndex(indices);
  geom.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geom.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geom.computeVertexNormals();
  geom.computeBoundingSphere();
  return geom;
}

function rebuildThreeScene() {
  initThree();
  clearThreeGroup(threeState.vessels);
  clearThreeGroup(threeState.micro);
  clearThreeGroup(threeState.labels);
  clearThreeGroup(threeState.dynamic);

  threeState.vessels = new THREE.Group();
  threeState.micro = new THREE.Group();
  threeState.labels = new THREE.Group();
  threeState.dynamic = new THREE.Group();
  threeState.scene.add(threeState.vessels, threeState.micro, threeState.labels, threeState.dynamic);

  const vesselMat = new THREE.MeshStandardMaterial({
    color: 0xd55a5f,
    emissive: 0x4b1117,
    emissiveIntensity: 0.28,
    roughness: 0.22,
    metalness: 0.08,
    side: THREE.FrontSide,
    transparent: true,
    opacity: 0.34,
    depthWrite: false
  });
  const targetVesselMat = new THREE.MeshStandardMaterial({
    color: 0xff8a6f,
    emissive: 0x45160e,
    emissiveIntensity: 0.38,
    roughness: 0.2,
    metalness: 0.05,
    side: THREE.FrontSide,
    transparent: true,
    opacity: 0.38,
    depthWrite: false
  });
  state.graph.edges.forEach((edge) => {
    const points = buildJoinedVesselPath(edge);
    const tube = buildVesselTubeGeometry(edge, points, Math.max(0.22, edge.radius * 155), 14);
    const mesh = new THREE.Mesh(tube, edge.to === state.graph.targetId ? targetVesselMat : vesselMat);
    mesh.userData.edgeId = edge.id;
    threeState.vessels.add(mesh);
  });

  const maxMicro = Math.floor(state.graph.microVessels.length * state.microDensity);
  const microMat = new THREE.LineBasicMaterial({
    color: 0x9f4650,
    transparent: true,
    opacity: 0.12,
    depthWrite: false
  });
  const targetMicroMat = new THREE.LineBasicMaterial({
    color: 0xff9b73,
    transparent: true,
    opacity: 0.24,
    depthWrite: false
  });
  for (let i = 0; i < maxMicro; i += 1) {
    const vessel = state.graph.microVessels[i];
    const step = vessel.target ? 0.014 : 0.007;
    const points = vessel.points.map((p, index) => pointTo3D(p, clamp(vessel.depth + (index - 1) * step, 0, 1)));
    const geom = new THREE.BufferGeometry().setFromPoints(points);
    threeState.micro.add(new THREE.Line(geom, vessel.target ? targetMicroMat : microMat));
  }

  const targetPos = pointTo3D(state.graph.target, state.graph.target.depth ?? 0.6);
  threeState.targetMesh = makeTumorBasinMesh();
  threeState.targetMesh.position.copy(targetPos);
  threeState.dynamic.add(threeState.targetMesh);
  addThreeLabel(threeLabelText(state.graph.target), 0xffd36e, targetPos, threeLabelOffset(state.graph.target), 3.1);

  let labelCount = 0;
  state.graph.nodes.forEach((nodeItem) => {
    const outgoing = state.graph.outgoing.get(nodeItem.id) || [];
    if (nodeItem.target || !shouldLabelNode(nodeItem, outgoing, labelCount)) return;
    labelCount += 1;
    const anchor = pointTo3D(nodeItem, nodeItem.depth ?? 0.5);
    addThreeLabel(threeLabelText(nodeItem), 0xa9d4ff, anchor, threeLabelOffset(nodeItem), 2.35);
  });

  threeState.swarmMesh = new THREE.InstancedMesh(
    new THREE.SphereGeometry(0.66, 14, 8),
    new THREE.MeshStandardMaterial({ color: 0xfff16d, emissive: 0xffb000, emissiveIntensity: 1.2, roughness: 0.22 }),
    Math.max(260, state.injectionCount)
  );
  threeState.dynamic.add(threeState.swarmMesh);
  threeState.swarmGlowMesh = new THREE.InstancedMesh(
    new THREE.SphereGeometry(1.18, 14, 8),
    new THREE.MeshBasicMaterial({ color: 0xffd84a, transparent: true, opacity: 0.22, depthWrite: false }),
    Math.max(260, state.injectionCount)
  );
  threeState.dynamic.add(threeState.swarmGlowMesh);
  threeState.truthMesh = makeTrackerMarker();
  threeState.truthMesh.renderOrder = 25;
  threeState.dynamic.add(threeState.truthMesh);
  threeState.estimateMesh = new THREE.Mesh(
    new THREE.BoxGeometry(2.1, 2.1, 2.1),
    new THREE.MeshStandardMaterial({ color: 0xe6b552, emissive: 0x3f2b00 })
  );
  threeState.dynamic.add(threeState.estimateMesh);

  const beliefGeom = new THREE.BufferGeometry();
  beliefGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(520 * 3), 3));
  threeState.beliefPoints = new THREE.Points(
    beliefGeom,
    new THREE.PointsMaterial({ color: 0x69d7cf, size: 1.25, transparent: true, opacity: 0.36, depthWrite: false })
  );
  threeState.dynamic.add(threeState.beliefPoints);

  threeState.rebuildNeeded = false;
  updateThreeDynamic();
}

function makeTumorBasinMesh() {
  const group = new THREE.Group();
  const count = 86;
  const positions = new Float32Array(count * 3);
  for (let i = 0; i < count; i += 1) {
    const theta = pseudo(i, 41) * TWO_PI;
    const phi = Math.acos(2 * pseudo(i, 43) - 1);
    const r = Math.pow(pseudo(i, 47), 0.42);
    const shellBreak = 0.68 + pseudo(i, 49) * 0.42;
    positions[i * 3] = Math.sin(phi) * Math.cos(theta) * r * shellBreak * 8.6;
    positions[i * 3 + 1] = Math.cos(phi) * r * 3.2 + (pseudo(i, 53) - 0.5) * 2.2;
    positions[i * 3 + 2] = Math.sin(phi) * Math.sin(theta) * r * shellBreak * 5.2;
  }

  const basinGeom = new THREE.BufferGeometry();
  basinGeom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  group.add(new THREE.Points(
    basinGeom,
    new THREE.PointsMaterial({
      color: 0xffc84f,
      size: 0.82,
      transparent: true,
      opacity: 0.38,
      depthWrite: false
    })
  ));

  const segmentCount = 42;
  const strands = new Float32Array(segmentCount * 2 * 3);
  for (let i = 0; i < segmentCount; i += 1) {
    const p = i * 6;
    const sx = (pseudo(i, 59) - 0.5) * 15.4;
    const sy = (pseudo(i, 61) - 0.5) * 6.6;
    const sz = (pseudo(i, 67) - 0.5) * 9.2;
    const angle = pseudo(i, 71) * TWO_PI;
    const length = 1.2 + pseudo(i, 73) * 3.2;
    strands[p] = sx;
    strands[p + 1] = sy;
    strands[p + 2] = sz;
    strands[p + 3] = sx + Math.cos(angle) * length;
    strands[p + 4] = sy + (pseudo(i, 79) - 0.5) * 1.4;
    strands[p + 5] = sz + Math.sin(angle) * length;
  }
  const strandGeom = new THREE.BufferGeometry();
  strandGeom.setAttribute("position", new THREE.BufferAttribute(strands, 3));
  group.add(new THREE.LineSegments(
    strandGeom,
    new THREE.LineBasicMaterial({
      color: 0xffc84f,
      transparent: true,
      opacity: 0.18,
      depthWrite: false
    })
  ));

  return group;
}

function makeTrackerMarker() {
  const marker = new THREE.Group();
  const mat = new THREE.LineBasicMaterial({
    color: 0xdffcff,
    transparent: true,
    opacity: 0.9,
    depthTest: false,
    depthWrite: false
  });
  const haloMat = new THREE.LineBasicMaterial({
    color: 0x69d7cf,
    transparent: true,
    opacity: 0.34,
    depthTest: false,
    depthWrite: false
  });
  const arms = [
    [new THREE.Vector3(-2.4, 0, 0), new THREE.Vector3(-0.55, 0, 0)],
    [new THREE.Vector3(0.55, 0, 0), new THREE.Vector3(2.4, 0, 0)],
    [new THREE.Vector3(0, -2.4, 0), new THREE.Vector3(0, -0.55, 0)],
    [new THREE.Vector3(0, 0.55, 0), new THREE.Vector3(0, 2.4, 0)]
  ];
  arms.forEach(([a, b]) => {
    const arm = new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]), mat);
    arm.renderOrder = 25;
    marker.add(arm);
  });

  const halo = new THREE.LineLoop(
    new THREE.BufferGeometry().setFromPoints(
      Array.from({ length: 40 }, (_, index) => {
        const a = (index / 40) * TWO_PI;
        return new THREE.Vector3(Math.cos(a) * 1.45, Math.sin(a) * 1.45, 0);
      })
    ),
    haloMat
  );
  halo.renderOrder = 24;
  marker.add(halo);
  return marker;
}

function clearThreeGroup(group) {
  if (!group) return;
  group.traverse((object) => {
    if (object.geometry) object.geometry.dispose();
    if (object.material) {
      if (Array.isArray(object.material)) object.material.forEach((mat) => mat.dispose());
      else object.material.dispose();
    }
  });
  if (group.parent) group.parent.remove(group);
}

function updateThreeDynamic() {
  if (!threeState.renderer || !state.graph || threeState.rebuildNeeded) return;
  const hidden = new THREE.Vector3(9999, 9999, 9999);
  state.swarm.forEach((bot, index) => {
    if (!threeState.swarmMesh || index >= threeState.swarmMesh.count) return;
    let position = hidden;
    let scale = 0.001;
    if (bot.status === "transit" && bot.delay <= 0) {
      const edge = state.graph.edgeMap.get(bot.edge);
      if (edge) {
        position = edgePoint3D(edge, bot.u);
        scale = bot.id === 0 ? 1.18 : 0.82;
      }
    }
    threeState.tempObject.position.copy(position);
    threeState.tempObject.scale.setScalar(scale);
    threeState.tempObject.updateMatrix();
    threeState.swarmMesh.setMatrixAt(index, threeState.tempObject.matrix);
  });
  if (threeState.swarmMesh) threeState.swarmMesh.instanceMatrix.needsUpdate = true;
  state.swarm.forEach((bot, index) => {
    if (!threeState.swarmGlowMesh || index >= threeState.swarmGlowMesh.count) return;
    let position = hidden;
    let scale = 0.001;
    if (bot.status === "transit" && bot.delay <= 0) {
      const edge = state.graph.edgeMap.get(bot.edge);
      if (edge) {
        position = edgePoint3D(edge, bot.u);
        scale = bot.id === 0 ? 1.05 : 0.72;
      }
    }
    threeState.tempObject.position.copy(position);
    threeState.tempObject.scale.setScalar(scale);
    threeState.tempObject.updateMatrix();
    threeState.swarmGlowMesh.setMatrixAt(index, threeState.tempObject.matrix);
  });
  if (threeState.swarmGlowMesh) threeState.swarmGlowMesh.instanceMatrix.needsUpdate = true;

  const truePos = truePosition3D();
  if (threeState.truthMesh) threeState.truthMesh.position.copy(truePos);
  if (threeState.estimateMesh) threeState.estimateMesh.position.copy(estimatePosition3D());

  if (threeState.beliefPoints) {
    const stride = Math.max(1, Math.ceil(state.particles.length / 520));
    const attr = threeState.beliefPoints.geometry.getAttribute("position");
    let cursor = 0;
    state.particles.forEach((particle, index) => {
      if (index % stride !== 0 || cursor >= 520) return;
      const edge = state.graph.edgeMap.get(particle.edge);
      const pos = edge ? edgePoint3D(edge, particle.u) : hidden;
      attr.setXYZ(cursor, pos.x, pos.y, pos.z);
      cursor += 1;
    });
    for (; cursor < 520; cursor += 1) attr.setXYZ(cursor, hidden.x, hidden.y, hidden.z);
    attr.needsUpdate = true;
  }
}

function truePosition3D() {
  const edge = state.graph.edgeMap.get(state.robot.edge);
  return edge ? edgePoint3D(edge, state.robot.u) : new THREE.Vector3();
}

function estimatePosition3D() {
  if (state.estimator === "freeze" || state.estimator === "kalman") {
    return pointTo3D(estimatePosition(), 0.5);
  }
  let accum = new THREE.Vector3();
  state.particles.forEach((particle) => {
    const edge = state.graph.edgeMap.get(particle.edge);
    if (!edge) return;
    accum.addScaledVector(edgePoint3D(edge, particle.u), particle.weight);
  });
  return accum;
}

function branchWeights(nodeId, steering) {
  const outgoing = state.graph.outgoing.get(nodeId) || [];
  if (!outgoing.length) return [];
  const alpha = 1.3;
  const weights = outgoing.map((edge) => {
    const to = state.graph.nodeMap.get(edge.to);
    const flowBias = Math.pow(Math.max(0.001, edge.flow), alpha);
    const targetBias = 1 / Math.pow(distance(to, state.graph.target) + 0.045, 1.25);
    const pressureBias = 1 + clamp(edge.pressureGradient || 0, 0, 1.8) * 0.18;
    const shearPenalty = 1 / (1 + clamp(edge.wallShearNorm || 0, 0, 2) * 0.12);
    const radiusBias = 1 + edge.radius * 18;
    return {
      edge,
      raw: ((1 - steering) * flowBias + steering * targetBias) * radiusBias * pressureBias * shearPenalty
    };
  });
  const sum = weights.reduce((acc, item) => acc + item.raw, 0) || 1;
  return weights.map((item) => ({ edge: item.edge, probability: item.raw / sum }));
}

function chooseBranch(nodeId, steering) {
  const weights = branchWeights(nodeId, steering);
  if (!weights.length) return null;
  let r = state.rng();
  for (const item of weights) {
    r -= item.probability;
    if (r <= 0) return item.edge;
  }
  return weights[weights.length - 1].edge;
}

function moveOnGraph(agent, dt, options = {}) {
  const edge = state.graph.edgeMap.get(agent.edge);
  if (!edge) return;
  const pulse = 1 + state.pulsatility * Math.sin(state.time * 4.6 + edge.length * 9);
  const imagingBrake = state.imagingNow ? 0.42 : 1;
  const process = options.processNoise ? gaussian() * 0.006 : 0;
  const speedMm = edge.speedMm * pulse * imagingBrake;
  agent.speedMm = speedMm;
  agent.u += (speedMm * dt) / Math.max(0.1, edge.length * WORLD_MM) + process;

  while (agent.u >= 1) {
    const terminal = state.graph.nodeMap.get(edge.to);
    if (terminal.target) {
      if (options.truth) {
        state.absorbed += 1;
        state.delivered += 1;
      }
      respawn(agent);
      return;
    }

    const next = chooseBranch(edge.to, options.truth ? state.steering : state.steering * 0.92);
    if (!next) {
      respawn(agent);
      return;
    }
    agent.edge = next.id;
    agent.u = agent.u - 1;
    return;
  }
}

function moveSwarm(dt) {
  let inTransit = 0;
  state.swarm.forEach((bot) => {
    if (bot.status !== "transit") return;
    if (bot.delay > 0) {
      bot.delay -= dt;
      inTransit += 1;
      return;
    }
    moveSwarmBot(bot, dt);
    if (bot.status === "transit") inTransit += 1;
  });

  if (inTransit === 0 && state.stopWhenDone) {
    state.playing = false;
    els.playPauseButton.textContent = "Start";
  }
  if (inTransit === 0 && !state.stopWhenDone) {
    initSwarm();
  }
}

function moveSwarmBot(bot, dt) {
  const edge = state.graph.edgeMap.get(bot.edge);
  if (!edge) return;
  const pulse = 1 + state.pulsatility * Math.sin(state.time * 4.6 + edge.length * 9 + bot.id * 0.2);
  const speedMm = edge.speedMm * pulse * (0.72 + state.steering * 0.42) * (0.86 + pseudo(bot.id, 33) * 0.28);
  bot.speedMm = speedMm;
  bot.u += (speedMm * dt) / Math.max(0.1, edge.length * WORLD_MM);

  while (bot.u >= 1 && bot.status === "transit") {
    const terminal = state.graph.nodeMap.get(edge.to);
    const outgoing = state.graph.outgoing.get(edge.to) || [];
    if (terminal.target || outgoing.length === 0) {
      const organ = terminal.target ? "tumor" : classifyClearanceOrgan(terminal, bot);
      bot.status = organ === "tumor" ? "delivered" : "cleared";
      bot.organ = organ;
      state.outcomes[organ] += 1;
      if (organ === "tumor") {
        state.absorbed += 1;
        state.delivered += 1;
      }
      return;
    }
    const next = chooseBranch(edge.to, state.steering * 0.86 + pseudo(bot.id, 41) * 0.08);
    if (!next) {
      const organ = classifyClearanceOrgan(terminal, bot);
      bot.status = "cleared";
      bot.organ = organ;
      state.outcomes[organ] += 1;
      return;
    }
    bot.edge = next.id;
    bot.u -= 1;
    return;
  }
}

function classifyClearanceOrgan(nodeItem, bot) {
  if (nodeItem.organ) return nodeItem.organ;
  const label = `${nodeItem.id} ${nodeItem.label}`.toLowerCase();
  if (state.scenario === "brain" && (label.includes("cortex") || label.includes("deep") || label.includes("posterior"))) return "brain";
  if (state.scenario === "coronary" && label.includes("distal")) return "other";
  if (state.scenario === "liver" && label.includes("lobe")) return "liver";
  const r = pseudo(bot.id + Math.floor(state.time * 10), 71);
  if (r < 0.38) return "liver";
  if (r < 0.55) return "spleen";
  if (r < 0.72) return "kidney";
  if (r < 0.86) return "lung";
  if (r < 0.93) return "brain";
  return "other";
}

function respawn(agent) {
  const first = state.graph.outgoing.get("root")[0];
  agent.edge = first.id;
  agent.u = 0.01 + state.rng() * 0.04;
}

function shouldImage() {
  if (state.forceScan) return true;
  const age = state.time - state.lastImageTime;
  if (age < 0.42) return false;
  if (!state.activeSensing) return age > 1.5;

  const edge = state.graph.edgeMap.get(state.robot.edge);
  const remainingMm = Math.max(0, (1 - state.robot.u) * edge.length * WORLD_MM);
  const nearBifurcation = remainingMm < 8 && (state.graph.outgoing.get(edge.to) || []).length > 1;
  const stale = state.time - state.lastObservationTime > 2.2;
  return nearBifurcation || state.entropy > 0.95 || stale;
}

function makeObservation() {
  state.forceScan = false;
  state.lastImageTime = state.time;
  state.imagingNow = true;
  const dropped = state.rng() < state.dropout;
  if (dropped) {
    state.observation = { dropped: true, time: state.time, x: null, y: null };
    return null;
  }
  const truePos = truePosition();
  const sigma = state.noiseMm / WORLD_MM;
  const obs = {
    x: truePos.x + gaussian() * sigma,
    y: truePos.y + gaussian() * sigma,
    sigma,
    dropped: false,
    time: state.time
  };
  state.observation = obs;
  state.lastObservationTime = state.time;
  return obs;
}

function truePosition() {
  return positionOnEdge(state.graph.edgeMap.get(state.robot.edge), state.robot.u);
}

function updateParticles(dt) {
  state.particles.forEach((particle) => moveOnGraph(particle, dt, { processNoise: true }));
}

function applyObservation(obs) {
  if (!obs || obs.dropped) return;
  const sigma2 = Math.max(0.00001, obs.sigma * obs.sigma);
  let sum = 0;
  state.particles.forEach((particle) => {
    const pos = positionOnEdge(state.graph.edgeMap.get(particle.edge), particle.u);
    const d2 = (pos.x - obs.x) ** 2 + (pos.y - obs.y) ** 2;
    const graphPenalty = edgeVisibilityPenalty(pos);
    particle.weight = Math.exp(-d2 / (2 * sigma2)) * graphPenalty + 1e-9;
    sum += particle.weight;
  });
  state.particles.forEach((particle) => {
    particle.weight /= sum || 1;
  });
  if (state.estimator === "rbpf") {
    branchAwareResample();
  } else {
    systematicResample();
  }
  updateBaselines(obs);
}

function edgeVisibilityPenalty(pos) {
  let nearest = 1;
  for (const edge of state.graph.edges) {
    const mid = positionOnEdge(edge, 0.5);
    nearest = Math.min(nearest, distance(pos, mid));
  }
  return nearest < 0.35 ? 1 : 0.45;
}

function systematicResample() {
  const n = state.particles.length;
  const cumulative = [];
  let sum = 0;
  state.particles.forEach((particle) => {
    sum += particle.weight;
    cumulative.push(sum);
  });
  const step = 1 / n;
  let u = state.rng() * step;
  let index = 0;
  const next = [];
  for (let i = 0; i < n; i += 1) {
    while (u > cumulative[index] && index < cumulative.length - 1) index += 1;
    next.push({
      edge: state.particles[index].edge,
      u: clamp(state.particles[index].u + gaussian() * 0.004, 0, 0.999),
      weight: 1 / n
    });
    u += step;
  }
  state.particles = next;
}

function branchAwareResample() {
  const n = state.particles.length;
  const groups = new Map();
  state.particles.forEach((particle) => {
    if (!groups.has(particle.edge)) groups.set(particle.edge, []);
    groups.get(particle.edge).push(particle);
  });
  const masses = [...groups.entries()].map(([edgeId, particles]) => ({
    edgeId,
    particles,
    mass: particles.reduce((acc, particle) => acc + particle.weight, 0)
  })).filter((group) => group.mass > 0.0005);

  const minPerBranch = Math.min(28, Math.floor(n / Math.max(1, masses.length)));
  let quotas = masses.map((group) => ({
    ...group,
    quota: Math.max(minPerBranch, Math.round(group.mass * n))
  }));
  let total = quotas.reduce((acc, group) => acc + group.quota, 0);
  while (total > n) {
    quotas.sort((a, b) => b.quota - a.quota);
    quotas[0].quota -= 1;
    total -= 1;
  }
  while (total < n) {
    quotas.sort((a, b) => b.mass - a.mass);
    quotas[0].quota += 1;
    total += 1;
  }

  const next = [];
  quotas.forEach((group) => {
    const localSum = group.particles.reduce((acc, particle) => acc + particle.weight, 0) || 1;
    const local = group.particles.map((particle) => ({ ...particle, localWeight: particle.weight / localSum }));
    for (let i = 0; i < group.quota; i += 1) {
      next.push(sampleWeighted(local));
    }
  });
  state.particles = next.slice(0, n).map((particle) => ({
    edge: particle.edge,
    u: clamp(particle.u + gaussian() * 0.003, 0, 0.999),
    weight: 1 / n
  }));
}

function sampleWeighted(items) {
  let r = state.rng();
  for (const item of items) {
    r -= item.localWeight;
    if (r <= 0) return item;
  }
  return items[items.length - 1];
}

function updateBaselines(obs) {
  const priorX = state.kalman.x;
  const priorY = state.kalman.y;
  const gain = clamp(0.72 - state.noiseMm * 0.09, 0.38, 0.72);
  state.kalman.x = lerp(priorX, obs.x, gain);
  state.kalman.y = lerp(priorY, obs.y, gain);
  state.kalman.vx = state.kalman.x - priorX;
  state.kalman.vy = state.kalman.y - priorY;
  state.kalman.covariance = clamp(state.kalman.covariance * 0.75 + obs.sigma * 0.6, 0.004, 0.06);
  state.freezeEstimate = { x: obs.x, y: obs.y };
}

function predictBaselines(dt) {
  state.kalman.x += state.kalman.vx * dt * 2.8;
  state.kalman.y += state.kalman.vy * dt * 2.8;
  state.kalman.vx *= 0.985;
  state.kalman.vy *= 0.985;
  state.kalman.covariance = clamp(state.kalman.covariance + 0.0005 * dt * (1 + state.dropout * 3), 0.004, 0.09);
}

function estimatePosition() {
  if (state.estimator === "freeze") return state.freezeEstimate;
  if (state.estimator === "kalman") return { x: state.kalman.x, y: state.kalman.y };
  let x = 0;
  let y = 0;
  state.particles.forEach((particle) => {
    const pos = positionOnEdge(state.graph.edgeMap.get(particle.edge), particle.u);
    x += pos.x * particle.weight;
    y += pos.y * particle.weight;
  });
  return { x, y };
}

function branchDistribution() {
  if (state.estimator === "freeze" || state.estimator === "kalman") {
    return new Map([["continuous", 1]]);
  }
  const map = new Map();
  state.particles.forEach((particle) => {
    map.set(particle.edge, (map.get(particle.edge) || 0) + particle.weight);
  });
  return map;
}

function updateMetrics() {
  const dist = branchDistribution();
  const masses = [...dist.values()].filter((mass) => mass > 0.01);
  state.branchStates = masses.length;
  state.confidence = masses.length ? Math.max(...masses) : 0;
  state.entropy = masses.reduce((acc, mass) => acc - mass * Math.log2(Math.max(1e-9, mass)), 0);
  const estimate = estimatePosition();
  const truth = truePosition();
  state.meanErrorMm = distance(estimate, truth) * WORLD_MM;
}

function targetProbability() {
  if (state.estimator === "freeze" || state.estimator === "kalman") {
    return clamp(1 - distance(estimatePosition(), state.graph.target) / 0.35, 0, 1);
  }
  let mass = 0;
  state.particles.forEach((particle) => {
    const edge = state.graph.edgeMap.get(particle.edge);
    const pos = positionOnEdge(edge, particle.u);
    if (distance(pos, state.graph.target) < 0.12 || edge.to === state.graph.targetId) {
      mass += particle.weight;
    }
  });
  return clamp(mass, 0, 1);
}

function tick(now) {
  const elapsed = Math.min(0.05, (now - state.lastFrame) / 1000);
  state.lastFrame = now;
  if (state.playing) {
    const dt = elapsed * (state.simulationSpeed / 3);
    state.imagingNow = false;
    if (shouldImage()) {
      const obs = makeObservation();
      applyObservation(obs);
      state.duty.push(1);
    } else {
      state.duty.push(0);
    }
    if (state.duty.length > 160) state.duty.shift();
    state.time += dt;
    moveOnGraph(state.robot, dt, { truth: true });
    moveSwarm(dt);
    updateParticles(dt);
    predictBaselines(dt);
    updateMetrics();
  }
  render();
  updateHud();
  requestAnimationFrame(tick);
}

function resizeCanvas() {
  const rect = canvasWrap.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(800, Math.floor(rect.width * dpr));
  canvas.height = Math.max(520, Math.floor(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (threeState.renderer && threeState.camera) {
    const width = Math.max(1, Math.floor(rect.width));
    const height = Math.max(1, Math.floor(rect.height));
    threeState.renderer.setSize(width, height, false);
    threeState.camera.aspect = width / height;
    threeState.camera.updateProjectionMatrix();
  }
}

function render() {
  canvasWrap.classList.toggle("is-3d", state.sceneMode === "3d");
  if (state.sceneMode === "3d") {
    renderThree();
    return;
  }
  const rect = canvas.getBoundingClientRect();
  const w = rect.width;
  const h = rect.height;
  ctx.clearRect(0, 0, w, h);
  drawBackground(w, h);
  drawTarget(w, h);
  if (state.clinicalRendering && state.imagingView !== "mri") drawMicroVessels(w, h, true);
  drawVessels(w, h);
  if (state.clinicalRendering && state.imagingView !== "mri") drawMicroVessels(w, h, false);
  drawObservation(w, h);
  drawSwarm(w, h);
  drawBelief(w, h);
  drawTruth(w, h);
  drawEstimator(w, h);
  drawBranchLabels(w, h);
  if (state.clinicalRendering) drawImagingOverlay(w, h);
}

function renderThree() {
  initThree();
  resizeCanvas();
  if (threeState.rebuildNeeded) rebuildThreeScene();
  updateThreeDynamic();
  if (threeState.controls) threeState.controls.update();
  if (threeState.targetMesh) {
    const pulse = 1 + Math.sin(state.time * 3.2) * 0.045;
    threeState.targetMesh.scale.setScalar(pulse);
  }
  if (threeState.truthMesh && threeState.camera) {
    threeState.truthMesh.quaternion.copy(threeState.camera.quaternion);
  }
  threeState.renderer.render(threeState.scene, threeState.camera);
}

function screen(pos, w, h) {
  return { x: pos.x * w, y: pos.y * h };
}

function drawBackground(w, h) {
  const mri = state.imagingView === "mri";
  const gradient = ctx.createLinearGradient(0, 0, w, h);
  gradient.addColorStop(0, mri ? "#101516" : "#171211");
  gradient.addColorStop(0.48, mri ? "#151b1c" : "#211814");
  gradient.addColorStop(1, mri ? "#0d1112" : "#111211");
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, w, h);

  if (state.clinicalRendering) {
    drawTissueTexture(w, h);
  }

  ctx.save();
  ctx.globalAlpha = mri ? 0.24 : 0.13;
  ctx.strokeStyle = mri ? "#425154" : "#6b5a4b";
  ctx.lineWidth = 1;
  const voxel = Math.max(42, Math.min(w, h) * (state.noiseMm / 80 + 0.016));
  for (let x = 0; x < w; x += voxel) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
  }
  for (let y = 0; y < h; y += voxel) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }
  ctx.restore();

  ctx.save();
  ctx.globalAlpha = 0.2;
  for (let i = 0; i < 52; i += 1) {
    const x = ((i * 97) % 1000) / 1000 * w;
    const y = ((i * 53) % 800) / 800 * h;
    ctx.fillStyle = i % 3 === 0 ? "#35231f" : "#2a211d";
    ctx.fillRect(x, y, 2 + (i % 5), 1);
  }
  ctx.restore();
}

function drawTissueTexture(w, h) {
  ctx.save();
  const count = Math.floor((w * h) / 6500);
  for (let i = 0; i < count; i += 1) {
    const x = pseudo(i, 1) * w;
    const y = pseudo(i, 2) * h;
    const rx = 12 + pseudo(i, 3) * 65;
    const ry = 8 + pseudo(i, 4) * 42;
    const alpha = state.imagingView === "mri" ? 0.035 : 0.055;
    ctx.fillStyle = `rgba(${44 + pseudo(i, 6) * 30}, ${31 + pseudo(i, 7) * 24}, ${27 + pseudo(i, 8) * 18}, ${alpha})`;
    ctx.beginPath();
    ctx.ellipse(x, y, rx, ry, pseudo(i, 5) * Math.PI, 0, TWO_PI);
    ctx.fill();
  }
  ctx.globalAlpha = state.imagingView === "mri" ? 0.18 : 0.11;
  ctx.strokeStyle = state.imagingView === "mri" ? "#344345" : "#4c332f";
  for (let i = 0; i < 34; i += 1) {
    const y = (i / 34) * h + Math.sin(i * 1.7) * 8;
    ctx.beginPath();
    ctx.moveTo(0, y);
    for (let x = 0; x <= w; x += 36) {
      ctx.lineTo(x, y + Math.sin(x * 0.013 + i) * 6);
    }
    ctx.stroke();
  }
  ctx.restore();
}

function drawMicroVessels(w, h, behind) {
  const maxCount = Math.floor(state.graph.microVessels.length * state.microDensity);
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (let i = 0; i < maxCount; i += 1) {
    const vessel = state.graph.microVessels[i];
    const isBehind = vessel.depth < 0.55;
    if (isBehind !== behind) continue;
    const points = vessel.points.map((point, index) => {
      const drift = Math.sin(state.time * 3.4 + vessel.phase + index) * state.pulsatility * 0.0015;
      return screen({ x: point.x + drift, y: point.y - drift * 0.4 }, w, h);
    });
    const width = clamp(vessel.radius * Math.min(w, h) * 1.1, 0.8, 2.8);
    ctx.globalAlpha = behind ? 0.22 : vessel.target ? 0.58 : 0.38;
    ctx.strokeStyle = vessel.target ? "#d97b61" : "#743239";
    ctx.lineWidth = width + (behind ? 0 : 0.4);
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    ctx.quadraticCurveTo(points[1].x, points[1].y, points[2].x, points[2].y);
    ctx.stroke();
  }
  ctx.restore();
}

function drawTarget(w, h) {
  const target = screen(state.graph.target, w, h);
  ctx.save();
  ctx.translate(target.x, target.y);
  ctx.rotate(-0.25);
  const radius = Math.min(w, h) * 0.09;
  const grd = ctx.createRadialGradient(0, 0, 4, 0, 0, radius);
  grd.addColorStop(0, "rgba(241, 196, 103, 0.42)");
  grd.addColorStop(0.46, "rgba(216, 180, 92, 0.17)");
  grd.addColorStop(1, "rgba(216, 180, 92, 0)");
  ctx.fillStyle = grd;
  ctx.beginPath();
  ctx.ellipse(0, 0, radius * 1.1, radius * 0.72, 0, 0, TWO_PI);
  ctx.fill();
  ctx.strokeStyle = "rgba(246, 212, 132, 0.48)";
  ctx.setLineDash([7, 8]);
  ctx.lineWidth = 1.4;
  ctx.stroke();
  ctx.restore();
}

function drawVessels(w, h) {
  const pulsePhase = state.time * 2.3;
  state.graph.edges.forEach((edge, index) => {
    const baseWidth = clamp(edge.radius * Math.min(w, h) * 1.2, 3.6, 18);
    const pulse = 1 + Math.sin(state.time * 4.8 + edge.phase) * state.pulsatility * 0.18;
    const width = baseWidth * pulse;
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.globalAlpha = state.imagingView === "mri" ? 0.72 : 1;
    drawVesselPath(edge, w, h, width + 7, "rgba(0,0,0,0.43)", true);
    drawTaperedVessel(edge, w, h, width, index);
    drawVesselPath(edge, w, h, Math.max(1, width * 0.18), "rgba(255, 225, 196, 0.16)", false, 0.18);

    const markerU = (pulsePhase * (0.08 + edge.flow * 0.012) + index * 0.19) % 1;
    const marker = screen(positionOnEdge(edge, markerU), w, h);
    if (state.imagingView !== "mri") {
      ctx.fillStyle = "rgba(255, 202, 151, 0.72)";
      ctx.beginPath();
      ctx.ellipse(marker.x, marker.y, Math.max(1.8, width * 0.25), Math.max(0.8, width * 0.1), edgeTangent(edge, markerU).y, 0, TWO_PI);
      ctx.fill();
    }
    ctx.restore();
  });
}

function drawVesselPath(edge, w, h, lineWidth, strokeStyle, shadow = false, alpha = 1) {
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = lineWidth;
  if (shadow) {
    ctx.shadowColor = "rgba(0,0,0,0.5)";
    ctx.shadowBlur = 10;
  }
  ctx.beginPath();
  for (let i = 0; i <= 22; i += 1) {
    const p = screen(positionOnEdge(edge, i / 22), w, h);
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  }
  ctx.stroke();
  ctx.restore();
}

function drawTaperedVessel(edge, w, h, width, index) {
  const segments = 20;
  for (let i = 0; i < segments; i += 1) {
    const u0 = i / segments;
    const u1 = (i + 1) / segments;
    const p0 = screen(positionOnEdge(edge, u0), w, h);
    const p1 = screen(positionOnEdge(edge, u1), w, h);
    const local = 1 - smoothstep((u0 + u1) / 2) * (1 - edge.taper);
    const oxygen = clamp((edge.oxygenation ?? 0.65) + 0.07 * Math.sin(state.time * 2 + edge.phase + u0 * 4), 0.25, 1);
    const shearGlow = clamp(edge.wallShearNorm || 0, 0, 1);
    ctx.strokeStyle = edge.to === state.graph.targetId
      ? `rgba(232, ${98 + oxygen * 72}, ${75 + oxygen * 44}, 0.96)`
      : `rgba(${105 + oxygen * 72 + shearGlow * 16}, ${26 + oxygen * 38}, ${38 + oxygen * 30}, 0.93)`;
    ctx.lineWidth = Math.max(1.5, width * local);
    ctx.beginPath();
    ctx.moveTo(p0.x, p0.y);
    ctx.lineTo(p1.x, p1.y);
    ctx.stroke();
  }
}

function drawObservation(w, h) {
  const obs = state.observation;
  if (!obs || obs.dropped || state.time - obs.time > 2.3) return;
  const p = screen(obs, w, h);
  const r = obs.sigma * WORLD_MM / WORLD_MM * Math.min(w, h);
  ctx.save();
  ctx.strokeStyle = "rgba(105, 215, 207, 0.62)";
  ctx.fillStyle = "rgba(105, 215, 207, 0.07)";
  ctx.lineWidth = 1.5;
  ctx.setLineDash([5, 6]);
  ctx.beginPath();
  ctx.arc(p.x, p.y, Math.max(18, r), 0, TWO_PI);
  ctx.fill();
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "rgba(105, 215, 207, 0.9)";
  ctx.beginPath();
  ctx.arc(p.x, p.y, 3, 0, TWO_PI);
  ctx.fill();
  ctx.restore();
}

function drawSwarm(w, h) {
  if (!state.swarm.length || state.imagingView === "mri") return;
  ctx.save();
  state.swarm.forEach((bot) => {
    if (bot.status !== "transit" || bot.delay > 0) return;
    const edge = state.graph.edgeMap.get(bot.edge);
    if (!edge) return;
    const pos = screen(positionOnEdge(edge, bot.u), w, h);
    const tint = bot.id % 3 === 0 ? "rgba(255, 207, 67, 0.82)" : "rgba(255, 238, 158, 0.64)";
    ctx.fillStyle = tint;
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, bot.id === 0 ? 2.6 : 1.7, 0, TWO_PI);
    ctx.fill();
  });
  ctx.restore();
}

function drawBelief(w, h) {
  if (state.estimator === "freeze" || state.estimator === "kalman") return;
  ctx.save();
  const stride = Math.max(1, Math.ceil(state.particles.length / 520));
  state.particles.forEach((particle, index) => {
    if (index % stride !== 0) return;
    const pos = screen(positionOnEdge(state.graph.edgeMap.get(particle.edge), particle.u), w, h);
    const alpha = state.estimator === "rbpf" ? 0.19 : 0.14;
    ctx.fillStyle = `rgba(105, 215, 207, ${alpha})`;
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, state.estimator === "rbpf" ? 1.8 : 1.55, 0, TWO_PI);
    ctx.fill();
  });
  ctx.restore();
}

function drawTruth(w, h) {
  const pos = screen(truePosition(), w, h);
  const t = state.time;
  ctx.save();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.36)";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.arc(pos.x, pos.y, 9 + Math.sin(t * 7) * 2.5, 0, TWO_PI);
  ctx.stroke();
  ctx.fillStyle = "#fffdf4";
  ctx.beginPath();
  ctx.arc(pos.x, pos.y, 4.2, 0, TWO_PI);
  ctx.fill();
  ctx.fillStyle = "rgba(105, 215, 207, 0.95)";
  ctx.beginPath();
  ctx.arc(pos.x, pos.y, 2.2, 0, TWO_PI);
  ctx.fill();

  if (!state.imagingNow) {
    const estimate = screen(estimatePosition(), w, h);
    const target = screen(state.graph.target, w, h);
    drawArrow(estimate.x, estimate.y, lerp(estimate.x, target.x, 0.16), lerp(estimate.y, target.y, 0.16), "rgba(105, 215, 207, 0.58)");
  }
  ctx.restore();
}

function drawEstimator(w, h) {
  const estimate = screen(estimatePosition(), w, h);
  ctx.save();
  if (state.estimator === "kalman") {
    const r = state.kalman.covariance * Math.min(w, h) * 1.8;
    ctx.fillStyle = "rgba(228, 111, 95, 0.09)";
    ctx.strokeStyle = "rgba(228, 111, 95, 0.58)";
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.ellipse(estimate.x, estimate.y, r * 1.45, r, 0.4, 0, TWO_PI);
    ctx.fill();
    ctx.stroke();
  }
  if (state.estimator === "freeze") {
    ctx.strokeStyle = "rgba(230, 181, 82, 0.64)";
    ctx.setLineDash([5, 7]);
    ctx.beginPath();
    ctx.arc(estimate.x, estimate.y, 15, 0, TWO_PI);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.fillStyle = state.estimator === "kalman" ? "#e46f5f" : "#e6b552";
  ctx.beginPath();
  ctx.rect(estimate.x - 4, estimate.y - 4, 8, 8);
  ctx.fill();
  ctx.restore();
}

function drawBranchLabels(w, h) {
  if (state.imagingView === "mri") return;
  ctx.save();
  ctx.font = "12px Inter, system-ui, sans-serif";
  ctx.textBaseline = "middle";
  let labelCount = 0;
  state.graph.nodes.forEach((nodeItem) => {
    const outgoing = state.graph.outgoing.get(nodeItem.id) || [];
    if (!shouldLabelNode(nodeItem, outgoing, labelCount)) return;
    labelCount += nodeItem.target ? 0 : 1;
    const p = screen(nodeItem, w, h);
    ctx.fillStyle = nodeItem.target ? "rgba(246, 212, 132, 0.96)" : "rgba(244, 239, 230, 0.72)";
    ctx.fillText(nodeItem.label, p.x + 9, p.y - 10);
  });
  ctx.restore();
}

function drawImagingOverlay(w, h) {
  if (state.imagingView === "cta") return;
  ctx.save();
  const voxel = clamp((state.noiseMm / WORLD_MM) * Math.min(w, h) * 3.4, 18, 42);
  ctx.globalAlpha = state.imagingView === "mri" ? 0.24 : 0.12;
  for (let y = 0; y < h; y += voxel) {
    for (let x = 0; x < w; x += voxel) {
      const n = pseudo(Math.floor(x / voxel) * 97 + Math.floor(y / voxel), 44);
      const shade = Math.floor(18 + n * 34);
      ctx.fillStyle = `rgb(${shade}, ${shade + 5}, ${shade + 6})`;
      ctx.fillRect(x, y, voxel + 1, voxel + 1);
    }
  }
  if (state.observation?.dropped && state.time - state.observation.time < 1.1) {
    ctx.globalAlpha = 0.28;
    ctx.fillStyle = "#020202";
    ctx.fillRect(0, 0, w, h);
    ctx.globalAlpha = 0.75;
    ctx.fillStyle = "#e46f5f";
    ctx.font = "13px Inter, system-ui, sans-serif";
    ctx.fillText("signal dropout", 28, h - 34);
  }
  ctx.globalAlpha = state.imagingView === "mri" ? 0.32 : 0.16;
  ctx.strokeStyle = "#7a8b8d";
  ctx.lineWidth = 1;
  for (let y = 0; y < h; y += voxel) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }
  for (let x = 0; x < w; x += voxel) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
  }
  ctx.restore();
}

function drawArrow(x0, y0, x1, y1, color) {
  const angle = Math.atan2(y1 - y0, x1 - x0);
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x1 - 8 * Math.cos(angle - 0.45), y1 - 8 * Math.sin(angle - 0.45));
  ctx.lineTo(x1 - 8 * Math.cos(angle + 0.45), y1 - 8 * Math.sin(angle + 0.45));
  ctx.closePath();
  ctx.fill();
}

function updateHud() {
  const targetMass = targetProbability();
  const duty = state.duty.length ? state.duty.reduce((a, b) => a + b, 0) / state.duty.length : 0;
  const obsAge = state.time - state.lastObservationTime;
  const obsText = state.imagingNow
    ? state.observation?.dropped ? "dropout" : "MRI/US lock"
    : obsAge < 99 ? `${obsAge.toFixed(1)} s old` : "none";

  els.modeReadout.textContent = estimatorLabel();
  els.clockReadout.textContent = `${state.time.toFixed(1)} s`;
  els.confidenceReadout.textContent = `${Math.round(state.confidence * 100)}%`;
  els.targetReadout.textContent = `${Math.round(targetMass * 100)}%`;
  els.obsReadout.textContent = obsText;
  els.entropyReadout.textContent = `${state.entropy.toFixed(2)} bits`;
  els.errorReadout.textContent = `${state.meanErrorMm.toFixed(2)} mm`;
  const counts = swarmCounts();
  els.inTransitMetric.textContent = `${counts.transit}`;
  els.deliveredMetric.textContent = `${counts.delivered}`;
  els.clearedMetric.textContent = `${counts.cleared}`;
  els.injectedMetric.textContent = `${state.injectionCount}`;
  const meta = state.graph.metadata || {};
  const flow = meta.flowStats || {};
  const engine = meta.engineLabel || vascularModelProfiles[state.vascularEngine]?.label || state.scenario;
  els.modelSummary.textContent = `${state.graph.nodes.length + state.graph.microVessels.length} nodes - ${state.graph.microVessels.length} terminals - ${engine} - imaging duty ${Math.round(duty * 100)}%`;
  if (els.vascularStats) {
    els.vascularStats.textContent = `engine=${vascularModelProfiles[state.vascularEngine]?.shortLabel || state.vascularEngine} | Qmax=${(flow.maxFlow || 0).toFixed(2)} | Qmean=${(flow.meanFlow || 0).toFixed(2)} | pressure drop=${(flow.maxPressureDrop || 0).toFixed(2)} | shear index=${(flow.maxShear || 0).toFixed(0)}`;
  }
  if (state.playing) {
    state.onTargetHistory.push(targetMass * 100);
    if (state.onTargetHistory.length > 150) state.onTargetHistory.shift();
  }
  drawDashboardCharts();
}

function swarmCounts() {
  return state.swarm.reduce((acc, bot) => {
    if (bot.status === "transit") acc.transit += 1;
    if (bot.status === "delivered") acc.delivered += 1;
    if (bot.status === "cleared") acc.cleared += 1;
    return acc;
  }, { transit: 0, delivered: 0, cleared: 0 });
}

function drawDashboardCharts() {
  drawOrganChart();
  drawTargetChart();
}

function prepareMiniCanvas(canvasEl) {
  const rect = canvasEl.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(260, Math.floor((rect.width || 330) * dpr));
  const height = Math.max(120, Math.floor((rect.height || 145) * dpr));
  if (canvasEl.width !== width || canvasEl.height !== height) {
    canvasEl.width = width;
    canvasEl.height = height;
  }
  const c = canvasEl.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { c, w: width / dpr, h: height / dpr };
}

function drawOrganChart() {
  if (!els.organChart) return;
  const { c, w, h } = prepareMiniCanvas(els.organChart);
  c.clearRect(0, 0, w, h);
  c.fillStyle = "#0b1118";
  c.fillRect(0, 0, w, h);
  c.strokeStyle = "rgba(99, 123, 150, 0.28)";
  c.beginPath();
  c.moveTo(18, h - 20);
  c.lineTo(w - 10, h - 20);
  c.stroke();
  const max = Math.max(1, ...outcomeKeys.map((key) => state.outcomes[key] || 0));
  const barW = (w - 42) / outcomeKeys.length;
  outcomeKeys.forEach((key, index) => {
    const value = state.outcomes[key] || 0;
    const pct = state.injectionCount ? value / state.injectionCount : 0;
    const bh = pct * (h - 42) * (state.injectionCount / Math.max(state.injectionCount, max));
    const x = 22 + index * barW;
    c.fillStyle = outcomeColors[key];
    c.fillRect(x, h - 20 - bh, Math.max(8, barW * 0.52), bh);
    c.fillStyle = "rgba(219, 229, 255, 0.65)";
    c.font = "9px ui-monospace, monospace";
    c.fillText(`${Math.round(pct * 100)}%`, x - 1, h - 24 - bh);
  });
}

function drawTargetChart() {
  if (!els.targetChart) return;
  const { c, w, h } = prepareMiniCanvas(els.targetChart);
  c.clearRect(0, 0, w, h);
  c.fillStyle = "#0b1118";
  c.fillRect(0, 0, w, h);
  c.strokeStyle = "rgba(99, 123, 150, 0.22)";
  c.beginPath();
  c.moveTo(16, h - 22);
  c.lineTo(w - 12, h - 22);
  c.stroke();
  const values = state.onTargetHistory.length ? state.onTargetHistory : [0];
  c.strokeStyle = "#21f59a";
  c.lineWidth = 2;
  c.beginPath();
  values.forEach((value, index) => {
    const x = 16 + (index / Math.max(1, values.length - 1)) * (w - 28);
    const y = h - 22 - clamp(value, 0, 100) / 100 * (h - 42);
    if (index === 0) c.moveTo(x, y);
    else c.lineTo(x, y);
  });
  c.stroke();
}

function estimatorLabel() {
  return {
    tapf: "NanoTrack TAPF",
    rbpf: "RBPF branch table",
    kalman: "Kalman baseline",
    freeze: "Freeze baseline"
  }[state.estimator];
}

function bindControls() {
  els.playPauseButton.addEventListener("click", () => {
    state.playing = !state.playing;
    els.playPauseButton.textContent = state.playing ? "Pause" : "Start";
  });
  els.resetButton.addEventListener("click", resetSimulation);
  els.newTreeButton.addEventListener("click", () => {
    state.treeSeed += 1;
    resetSimulation();
  });
  els.estimatorSelect.addEventListener("change", () => {
    state.estimator = els.estimatorSelect.value;
    updateMetrics();
  });
  els.scenarioSelect.addEventListener("change", () => {
    state.scenario = els.scenarioSelect.value;
    resetSimulation();
  });
  els.vascularEngineSelect.addEventListener("change", () => {
    state.vascularEngine = els.vascularEngineSelect.value;
    resetSimulation();
  });
  els.sceneModeSelect.addEventListener("change", () => {
    state.sceneMode = els.sceneModeSelect.value;
    resizeCanvas();
    threeState.rebuildNeeded = state.sceneMode === "3d";
  });
  els.viewSelect.addEventListener("change", () => {
    state.imagingView = els.viewSelect.value;
  });
  els.tumorPositionSelect.addEventListener("change", () => {
    state.tumorPosition = Number(els.tumorPositionSelect.value);
    resetSimulation();
  });
  els.particleSlider.addEventListener("input", () => {
    state.injectionCount = Number(els.particleSlider.value);
    state.particleCount = Math.max(360, state.injectionCount * 8);
    els.particleLabel.textContent = `${state.injectionCount}`;
    initParticles();
    initSwarm();
    state.outcomes = Object.fromEntries(outcomeKeys.map((key) => [key, 0]));
    state.onTargetHistory = [];
  });
  els.noiseSlider.addEventListener("input", () => {
    state.noiseMm = Number(els.noiseSlider.value);
    els.noiseLabel.textContent = `${state.noiseMm.toFixed(1)} mm`;
  });
  els.dropoutSlider.addEventListener("input", () => {
    state.dropout = Number(els.dropoutSlider.value);
    els.dropoutLabel.textContent = `${Math.round(state.dropout * 100)}%`;
  });
  els.steeringSlider.addEventListener("input", () => {
    state.steering = Number(els.steeringSlider.value);
    els.steeringLabel.textContent = `${Math.round(state.steering * 100)}%`;
  });
  els.pulseSlider.addEventListener("input", () => {
    state.pulsatility = Number(els.pulseSlider.value);
    els.pulseLabel.textContent = `${Math.round(state.pulsatility * 100)}%`;
  });
  els.tortuositySlider.addEventListener("input", () => {
    state.tortuosity = Number(els.tortuositySlider.value);
    els.tortuosityLabel.textContent = `${Math.round(state.tortuosity * 100)}%`;
    threeState.rebuildNeeded = true;
  });
  els.microSlider.addEventListener("input", () => {
    state.microDensity = Number(els.microSlider.value);
    els.microLabel.textContent = `${Math.round(state.microDensity * 100)}%`;
    threeState.rebuildNeeded = true;
  });
  els.speedSlider.addEventListener("input", () => {
    state.simulationSpeed = Number(els.speedSlider.value);
    els.speedControlLabel.textContent = `${state.simulationSpeed}/s`;
  });
  els.activeSensingToggle.addEventListener("change", () => {
    state.activeSensing = els.activeSensingToggle.checked;
  });
  els.realismToggle.addEventListener("change", () => {
    state.clinicalRendering = els.realismToggle.checked;
  });
  els.stopWhenDoneToggle.addEventListener("change", () => {
    state.stopWhenDone = els.stopWhenDoneToggle.checked;
  });

  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((item) => item.classList.remove("is-active"));
      document.querySelectorAll(".panel").forEach((item) => item.classList.remove("is-active"));
      tab.classList.add("is-active");
      document.getElementById(tab.dataset.panel).classList.add("is-active");
    });
  });
}

function renderSources() {
  els.sourceList.innerHTML = "";
  sources.forEach((source) => {
    const article = document.createElement("article");
    article.className = "source-item";
    const title = document.createElement("strong");
    title.textContent = source.title;
    const detail = document.createElement("p");
    detail.textContent = `${source.kind}: ${source.detail}`;
    article.append(title, detail);
    if (source.url) {
      const link = document.createElement("a");
      link.href = source.url;
      link.target = "_blank";
      link.rel = "noreferrer";
      link.textContent = source.url;
      article.appendChild(link);
    }
    if (source.path) {
      const path = document.createElement("p");
      path.textContent = source.path;
      article.appendChild(path);
    }
    els.sourceList.appendChild(article);
  });
}

window.addEventListener("resize", resizeCanvas);
bindControls();
renderSources();
resetSimulation();
resizeCanvas();
requestAnimationFrame(tick);
