import { NextResponse } from "next/server";

const BACKEND_URL = process.env.BACKEND_URL || "http://localhost:8000";

export async function POST(req) {
  try {
    const body = await req.json();
    const { links, map } = body;

    if (!links || !Array.isArray(links) || links.length === 0) {
      return NextResponse.json(
        { error: "No links provided" },
        { status: 400 }
      );
    }

    const link = links[0]; // Currently handling single video
    
    // Validate URL
    if (!/^https?:\/\/(www\.)?(youtube\.com|youtu\.be|twitch\.tv)/.test(link)) {
        return NextResponse.json({ error: "Invalid video URL" }, { status: 400 });
    }

    // Submit to Backend
    const response = await fetch(`${BACKEND_URL}/analyses/job`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_url: link,
        map_name: map || "ascent"
      }),
    });

    if (!response.ok) {
      const err = await response.text();
      throw new Error(`Backend error: ${err}`);
    }

    const job = await response.json();
    return NextResponse.json(job);

  } catch (e) {
    console.error("Upload error:", e);
    return NextResponse.json(
      { error: e.message },
      { status: 500 }
    );
  }
}
