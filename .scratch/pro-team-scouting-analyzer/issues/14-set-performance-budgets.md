# Set performance budgets and benchmark protocol

Type: grilling
Status: resolved
Blocked by: 02, 07, 09, 13

## Question

What stage-by-stage latency, throughput, memory, energy, caching, and progressive-result budgets must the M5 Pro and NVIDIA paths satisfy; which representative corpus and profiling protocol prove them; and under what evidence may the provisional 30-minute first-map and 90-minute full-dossier ceilings change?

## Answer

On the local M5 Pro target, the provisional release budgets are a 20-30 minute coarse index of a nine-hour broadcast, the first relevant Map Game ready within 30 minutes, and the complete relevant dossier within 90 minutes. A fully cached rerun should be at least five times faster. Memory must remain within the machine's configured profile without sustained swap, and stages must bound temporary storage.

Benchmark decode, indexing, each deep extractor, fusion, analytics, and export separately and end to end on the reviewed long-broadcast corpus with cold and warm caches. Report wall time, processed-video-time ratio, peak memory, storage, cache hit rate, and accelerator utilization for Apple and NVIDIA profiles. Budgets change only from repeated measurements on representative sources, never from component microbenchmarks alone.
