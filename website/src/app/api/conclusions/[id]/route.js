import { promises as fs } from "fs";

import { repoPath, resolveWithinRoot } from "../../_utils.js";

function safeDecode(value) {
  try {
    return decodeURIComponent(value);
  } catch {
    return value;
  }
}

async function readRegularJson(file) {
  if (!file || !(await fs.lstat(file)).isFile()) throw new Error();
  return JSON.parse(await fs.readFile(file, "utf-8"));
}

export async function GET(req, { params }) {
  const { id: rawId } = await params;
  const idParam = Array.isArray(rawId) ? rawId[0] : rawId || "";
  const id = idParam.includes("%") ? safeDecode(idParam) : idParam;

  const backend = process.env.NEXT_PUBLIC_BACKEND_URL || process.env.BACKEND_URL;
  if (backend) {
    try {
      const response = await fetch(
        `${backend.replace(/\/$/, "")}/analyses/${encodeURIComponent(id)}`,
        { cache: "no-store" }
      );
      if (response.ok) {
        const payload = await response.json();
        const rounds = Array.isArray(payload?.rounds) ? payload.rounds : [];
        return Response.json({
          roundSummaries: rounds
            .map((round) => typeof round?.details?.summary === "string" ? round.details.summary : null)
            .filter(Boolean),
          strategicConclusions: Array.isArray(payload?.conclusions)
            ? payload.conclusions.map((conclusion) =>
                typeof conclusion === "string" ? conclusion : conclusion?.text || JSON.stringify(conclusion)
              )
            : [],
        });
      }
    } catch {}
  }

  let roundSummaries = [];
  let strategicConclusions = [];
  const dataRoot = repoPath("data");
  const analysisDir = resolveWithinRoot(dataRoot, id);
  const reportDir = resolveWithinRoot(dataRoot, id, "report");
  let safeReportDir = null;
  try {
    const [analysisStat, reportStat] = await Promise.all([
      fs.lstat(analysisDir),
      fs.lstat(reportDir),
    ]);
    if (!analysisStat.isDirectory() || !reportStat.isDirectory()) throw new Error();
    safeReportDir = reportDir;
  } catch {}
  try {
    const parsed = await readRegularJson(resolveWithinRoot(safeReportDir, "round_summaries.json"));
    roundSummaries = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.round_summaries)
        ? parsed.round_summaries
        : [];
  } catch {}
  try {
    const parsed = await readRegularJson(resolveWithinRoot(safeReportDir, "strategic_conclusions.json"));
    strategicConclusions = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.conclusions)
        ? parsed.conclusions
        : [];
  } catch {}

  if (roundSummaries.length === 0) {
    try {
      const parsed = await readRegularJson(repoPath("round_summaries.json"));
      roundSummaries = Array.isArray(parsed)
        ? parsed
        : Array.isArray(parsed?.round_summaries)
          ? parsed.round_summaries
          : [];
    } catch {}
  }
  if (strategicConclusions.length === 0) {
    try {
      const parsed = await readRegularJson(repoPath("strategic_conclusions.json"));
      strategicConclusions = Array.isArray(parsed)
        ? parsed
        : Array.isArray(parsed?.conclusions)
          ? parsed.conclusions
          : [];
    } catch {}
  }
  return Response.json({ roundSummaries, strategicConclusions });
}
