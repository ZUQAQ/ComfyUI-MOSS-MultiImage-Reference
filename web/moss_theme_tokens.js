// Pure Blender 4.x node header color tokens & slider math (tested in Node 24).

export const BLENDER_NODE_COLORS = {
  // Input / Texture terracotta
  MossReferenceCards: { color: "#59332b", bgcolor: "#282828" },
  // Asset / Geometry data teal
  MossPresetManager: { color: "#26494c", bgcolor: "#282828" },
  // Modifier / Control blue
  MossGenerationControl: { color: "#2c4266", bgcolor: "#282828" },
  // Shader / Generator green
  MossCharacterPresetImage: { color: "#284a34", bgcolor: "#282828" },
  // Compositor / Paint violet
  MossRepaintStudio: { color: "#423057", bgcolor: "#282828" },
  // Conversational Instruction Edit slate-blue
  MossInstructionEdit: { color: "#3d5a73", bgcolor: "#282828" },
  // Utility / Scope / Switch slate
  MossFeatureScope: { color: "#3b4048", bgcolor: "#282828" },
  MossAutoFeatureScope: { color: "#3b4048", bgcolor: "#282828" },
  MossPoseSketch: { color: "#3b4048", bgcolor: "#282828" },
  MossModuleControl: { color: "#353940", bgcolor: "#282828" },
  MossWorkflowSwitch: { color: "#353940", bgcolor: "#282828" },
  MossPartsHint: { color: "#303338", bgcolor: "#282828" },
};

export function getBlenderNodeColors(nodeClass) {
  return Object.hasOwn(BLENDER_NODE_COLORS, nodeClass)
    ? { ...BLENDER_NODE_COLORS[nodeClass] }
    : null;
}

export function sliderPercent(value, min = 0, max = 100) {
  const lo = Number.isFinite(Number(min)) ? Number(min) : 0;
  const hi = Number.isFinite(Number(max)) ? Number(max) : 100;
  const val = Number.isFinite(Number(value)) ? Number(value) : lo;
  if (hi <= lo) return "0%";
  const pct = Math.max(0, Math.min(100, ((val - lo) / (hi - lo)) * 100));
  return `${pct.toFixed(1)}%`;
}
