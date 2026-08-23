import { promises as fs } from "fs";
import mime from "mime";

import { repoPath, resolveWithinRoot } from "../../../_utils.js";

const IMAGE_EXTENSION = /\.(png|jpe?g|gif|webp)$/i;

function safeDecode(value) {
  try {
    return decodeURIComponent(value);
  } catch {
    return value;
  }
}

async function visualizationDir(id) {
  const dataRoot = repoPath("data");
  const analysisDir = resolveWithinRoot(dataRoot, id);
  const folder = resolveWithinRoot(dataRoot, id, "visualizations");
  if (!analysisDir || !folder) return null;
  const [analysisStat, folderStat] = await Promise.all([
    fs.lstat(analysisDir),
    fs.lstat(folder),
  ]);
  return analysisStat.isDirectory() && folderStat.isDirectory() ? folder : null;
}

export async function GET(req, { params }) {
  const { id: rawId } = await params;
  const idParam = Array.isArray(rawId) ? rawId[0] : rawId || "";
  const id = idParam.includes("%") ? safeDecode(idParam) : idParam;
  let folder;
  try {
    folder = await visualizationDir(id);
  } catch {
    folder = null;
  }

  const img = new URL(req.url).searchParams.get("img");
  if (img) {
    try {
      const filePath = folder && IMAGE_EXTENSION.test(img)
        ? resolveWithinRoot(folder, img)
        : null;
      if (!filePath || !(await fs.lstat(filePath)).isFile()) throw new Error();
      const data = await fs.readFile(filePath);
      return new Response(data, {
        headers: {
          "Content-Type": mime.getType(filePath),
          "Cache-Control": "public, max-age=60",
        },
      });
    } catch {
      return Response.json({ error: "Image not found." }, { status: 404 });
    }
  }

  if (!folder) {
    return Response.json({ images: [], message: "No visualization folder." });
  }
  try {
    const files = await fs.readdir(folder, { withFileTypes: true });
    const images = files
      .filter((entry) => entry.isFile() && IMAGE_EXTENSION.test(entry.name))
      .map(({ name }) => ({
        name,
        url: `/api/analysis/${encodeURIComponent(id)}/visualizations?img=${encodeURIComponent(name)}`,
      }));
    return Response.json({ images });
  } catch {
    return Response.json({ images: [], message: "No visualization folder." });
  }
}
