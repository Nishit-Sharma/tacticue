export function isEvent(obj) {
  if (!obj || typeof obj !== "object") return false;
  if (typeof obj.timestamp_ms !== "number") return false;
  if (typeof obj.event_type !== "string") return false;
  if (obj.details && typeof obj.details !== "object") return false;
  return true;
}

export function isEventArray(arr) {
  return Array.isArray(arr) && arr.every(isEvent);
}

export function isMaskJson(obj) {
  if (!obj || typeof obj !== "object") return false;
  for (const k of Object.keys(obj)) {
    const poly = obj[k];
    if (!Array.isArray(poly)) return false;
    for (const pt of poly) {
      if (!Array.isArray(pt) || pt.length < 2) return false;
      if (typeof pt[0] !== "number" || typeof pt[1] !== "number") return false;
    }
  }
  return true;
}

function isRecord(value) {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

export function isWorkflowBatch(value) {
  return (
    isRecord(value) &&
    typeof value.id === "string" &&
    typeof value.status === "string" &&
    typeof value.progress === "number" &&
    typeof value.target_team === "string" &&
    typeof value.meta_window_id === "string" &&
    Array.isArray(value.sources) &&
    Array.isArray(value.map_games)
  );
}

export function isReviewQueue(value) {
  return (
    isRecord(value) &&
    typeof value.critical_count === "number" &&
    Array.isArray(value.items) &&
    value.items.every((item) => isRecord(item) && typeof item.key === "string")
  );
}

export function isDossier(value) {
  return (
    isRecord(value) &&
    typeof value.target_team === "string" &&
    typeof value.meta_window_id === "string" &&
    isRecord(value.emergency_brief) &&
    Array.isArray(value.map_playbooks) &&
    isRecord(value.pattern_library) &&
    isRecord(value.round_explorer) &&
    Array.isArray(value.unknowns)
  );
}



