/** Every map of a recording that has its own official match or lacks it. A recording with one map is one part. */
export function matchParts(found) {
  if (!found) return [];
  return found.maps?.length ? found.maps : [found];
}

/** Whether a person can choose a match that the app did not find. */
export function needsChoice(found) {
  return matchParts(found).some((part) => part.closest.length > 0 && !part.match);
}

/**
 * The step of a recording whose official match is being looked for right now, or undefined. The analyzer gives the step
 * a text only then: before that it fetches and reads the video, and without a GRID key it never searches.
 */
export function searchStep(source) {
  return source.stages.find((stage) => (
    stage.key === "official_match" && stage.status === "running" && typeof stage.detail === "string"
  ));
}
