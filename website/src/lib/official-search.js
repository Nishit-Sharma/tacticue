/**
 * The step of a recording whose official match is being looked for right now, or undefined. The analyzer gives the step
 * a text only then: before that it fetches and reads the video, and without a GRID key it never searches.
 */
export function searchStep(source) {
  return source.stages.find((stage) => (
    stage.key === "official_match" && stage.status === "running" && typeof stage.detail === "string"
  ));
}
