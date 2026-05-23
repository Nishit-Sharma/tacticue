import { promises as fs } from "fs";
import path from "path";

function repoPath(rel) { return path.resolve(process.cwd(), "..", rel); }

export async function GET() {
  try {
    const backend = process.env.NEXT_PUBLIC_BACKEND_URL || null;
    if (backend) {
      try {
        const r = await fetch(`${backend.replace(/\/$/, "")}/analyses?limit=100`, { cache: "no-store" });
        if (r.ok) {
          const j = await r.json();
          const items = (Array.isArray(j) ? j : []).map((a)=> ({ id: a.ext_id, file: `${a.ext_id}_events_hybrid.json`, map: a.map || null, createdAt: a.created_ms || 0 }));
          items.sort((a, b) => b.createdAt - a.createdAt);
          return Response.json({ analysis: items });
        }
      } catch {}
    }
    const dataDir = repoPath("data");
    let entries = [];
    try { entries = await fs.readdir(dataDir, { withFileTypes: true }); } catch { entries = []; }
    const items = [];
    for (const ent of entries) {
      if (!ent.isDirectory()) continue;
      const id = ent.name;
      const reportDir = path.join(dataDir, id, "report");
      let files = [];
      try { files = await fs.readdir(reportDir); } catch { continue; }
      let report = files.find((f)=>f.toLowerCase() === `${id.toLowerCase()}_events_hybrid.json`);
      if (!report) {
        report = files.find((f)=>f.toLowerCase().endsWith("_events_hybrid.json"));
      }
      if (!report) continue;
      const stat = await fs.stat(path.join(reportDir, report)).catch(()=>null);
      items.push({ id, file: report, map: null, createdAt: stat ? stat.mtimeMs : 0 });
    }
    // Legacy fallback
    if (items.length === 0) {
      const legacy = repoPath("reports");
      let files = [];
      try { files = await fs.readdir(legacy); } catch { files = []; }
      for (const file of files.filter((f)=>f.toLowerCase().endsWith(".json"))) {
        const stat = await fs.stat(path.join(legacy, file)).catch(()=>null);
        items.push({ id: file.replace(/\.json$/i, ""), file, map: null, createdAt: stat ? stat.mtimeMs : 0 });
      }
    }
    items.sort((a, b) => b.createdAt - a.createdAt);
    return Response.json({ analysis: items });
  } catch (e) {
    return Response.json({ analysis: [], error: e.message });
  }
}


