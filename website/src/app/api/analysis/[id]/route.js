import { NextResponse } from "next/server";

export async function GET(req, { params }) {
  try {
    const { id: rawId } = await params;
    const id = decodeURIComponent(rawId);
    
    const backend = process.env.NEXT_PUBLIC_BACKEND_URL || "http://localhost:8000";
    
    const res = await fetch(`${backend.replace(/\/$/, "")}/analyses/${encodeURIComponent(id)}`, { 
      cache: "no-store" 
    });
    
    if (!res.ok) {
      return NextResponse.json({ error: "Not found" }, { status: 404 });
    }
    
    const data = await res.json();
    
    const events = Array.isArray(data?.events) ? data.events : [];
    events.sort((a, b) => (a?.timestamp_ms || 0) - (b?.timestamp_ms || 0));
    const rounds = Array.isArray(data?.rounds) ? data.rounds : [];
    const conclusions = Array.isArray(data?.conclusions) ? data.conclusions : [];
    const roundSummaries = rounds
      .map((r) => (r?.details && typeof r.details.summary === "string" ? r.details.summary : null))
      .filter(Boolean);

    const minTs = events.length > 0 ? events[0].timestamp_ms : 0;
    const maxTs = events.length > 0 ? events[events.length-1].timestamp_ms : 0;
    
    return NextResponse.json({
      id: data.ext_id || id,
      events: events,
      rounds,
      conclusions,
      roundSummaries,
      meta: {
        minTs,
        maxTs,
        durationMs: Math.max(0, maxTs - minTs),
        map: data.map || "ascent",
        count: events.length
      }
    });
    
  } catch (e) {
    return NextResponse.json({ error: e.message }, { status: 500 });
  }
}
