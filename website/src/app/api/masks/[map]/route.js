import { promises as fs } from "fs";
import path from "path";

import { repoPath, resolveWithinRoot } from "../../_utils.js";

function candidateMaskDirs() {
  const dirs = [];
  if (process.env.DATA_MASKS_DIR) dirs.push(path.resolve(process.env.DATA_MASKS_DIR));
  dirs.push(repoPath("data/site_masks"));
  dirs.push(repoPath("site_masks"));
  return dirs;
}

export async function GET(req, { params }) {
  const raw = (await params)?.map;
  const name = String(Array.isArray(raw) ? raw[0] : raw || "")
    .replace(/\.json$/i, "")
    .toLowerCase();
  for (const dir of candidateMaskDirs()) {
    const file = resolveWithinRoot(dir, `${name}.json`);
    if (!file) continue;
    try {
      if (!(await fs.lstat(file)).isFile()) continue;
      const json = JSON.parse(await fs.readFile(file, "utf-8"));
      if (json && typeof json === "object") return Response.json({ mask: json });
    } catch {}
  }
  return Response.json({ mask: {}, message: "Mask not found." });
}
