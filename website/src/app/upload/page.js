"use client";

import React, { useState, useEffect } from "react";
import { useRouter } from "next/navigation";
import { motion } from "motion/react";

export default function UploadPage() {
  const [links, setLinks] = useState("");
  const [map, setMap] = useState("ascent");
  const [jobId, setJobId] = useState(null);
  const [status, setStatus] = useState(null); // pending, processing, completed, failed
  const [error, setError] = useState(null);
  const router = useRouter();

  // Polling effect
  useEffect(() => {
    if (!jobId || status === "completed" || status === "failed") return;

    const interval = setInterval(async () => {
      try {
        // In a real app, you'd create a proxy endpoint for this too, 
        // or configure CORS on backend to allow direct access.
        // Here we assume Next.js proxy or direct access.
        const res = await fetch(`${process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8000'}/jobs/${jobId}`);
        const data = await res.json();
        
        setStatus(data.status);
        
        if (data.status === "completed" && data.result_id) {
          router.push(`/analysis/${data.result_id}`);
        } else if (data.status === "failed") {
          setError(data.error || "Analysis failed");
        }
      } catch (e) {
        console.error("Polling error", e);
      }
    }, 2000);

    return () => clearInterval(interval);
  }, [jobId, status, router]);

  async function handleSubmit(e) {
    e.preventDefault();
    setError(null);
    setStatus("submitting");
    
    const list = links
      .split("\n")
      .map((s) => s.trim())
      .filter((s) => s);

    if (list.length === 0) return;

    try {
      const res = await fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ links: list, map }),
      });
      
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.error || "Failed to start");
      }

      const data = await res.json();
      setJobId(data.job_id);
      setStatus(data.status);
    } catch (err) {
      setError(err.message);
      setStatus(null);
    }
  }

  return (
    <div className="min-h-screen flex items-center justify-center bg-bg p-4">
      <motion.div 
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        className="max-w-lg w-full card p-6 rounded-xl shadow-xl"
      >
        <h1 className="text-2xl font-bold mb-4">Run Analysis</h1>
        
        {!jobId ? (
          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label className="block text-sm font-medium mb-1 text-gray-300">Video Link (YouTube)</label>
              <textarea
                className="w-full px-3 py-2 bg-gray-900 border border-gray-700 rounded focus:outline-none focus:border-primary h-24"
                placeholder="https://youtube.com/..."
                value={links}
                onChange={(e) => setLinks(e.target.value)}
              />
            </div>
            
            <div>
              <label className="block text-sm font-medium mb-1 text-gray-300">Map</label>
              <select 
                value={map}
                onChange={(e) => setMap(e.target.value)}
                className="w-full px-3 py-2 bg-gray-900 border border-gray-700 rounded focus:outline-none focus:border-primary"
              >
                <option value="ascent">Ascent</option>
                <option value="bind">Bind</option>
                <option value="haven">Haven</option>
                <option value="split">Split</option>
              </select>
            </div>

            {error && (
              <div className="p-3 bg-red-900/30 border border-red-800 rounded text-red-200 text-sm">
                {error}
              </div>
            )}

            <button
              type="submit"
              disabled={!links || status === "submitting"}
              className="w-full py-2 bg-primary hover:bg-primary-hover text-white rounded font-medium transition-colors disabled:opacity-50"
            >
              {status === "submitting" ? "Starting..." : "Start Analysis"}
            </button>
          </form>
        ) : (
          <div className="text-center py-8 space-y-4">
            <div className="text-xl font-semibold capitalize">
              {status === "pending" ? "Queued" : status === "processing" ? "Processing" : status}
            </div>
            
            {status === "processing" && (
              <div className="w-full bg-gray-800 rounded-full h-2.5 overflow-hidden">
                <motion.div 
                  className="bg-blue-600 h-2.5 rounded-full"
                  initial={{ width: "0%" }}
                  animate={{ width: "100%" }}
                  transition={{ duration: 2, repeat: Infinity, ease: "linear" }}
                />
              </div>
            )}
            
            {status === "failed" && (
               <div className="text-red-400">{error}</div>
            )}
            
            <div className="text-sm text-gray-400">
              Job ID: {jobId}
            </div>
            
            {status === "failed" && (
                <button 
                    onClick={() => { setJobId(null); setStatus(null); }}
                    className="text-sm text-blue-400 hover:underline"
                >
                    Try again
                </button>
            )}
          </div>
        )}
      </motion.div>
    </div>
  );
}
