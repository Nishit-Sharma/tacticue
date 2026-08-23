# Establish portable Apple and NVIDIA acceleration options

Type: research
Status: resolved
Blocked by:

## Question

Using primary platform and runtime documentation, which hardware video-decode and inference primitives can support an optimized M5 Pro path and an optimized NVIDIA/CUDA path while preserving shared model semantics, and what limitations would constrain later architecture choices?

## Answer

Use one reviewed PyTorch checkpoint and one versioned frame/model/output/postprocessing contract, but build two optimized deployment artifacts. The M5 Pro path should use VideoToolbox/Core Video with a direct Core ML ML Program; the NVIDIA path should keep frames on-device through NVDEC/CUDA and use ONNX Runtime's TensorRT provider with CUDA fallback. PyTorch MPS and PyTorch CUDA are bring-up and correctness fallbacks, not the optimized common runtime.

Begin with fixed or narrowly enumerated shapes and FP16, keep postprocessing semantics shared, and gate every accelerated artifact against a PyTorch CPU FP32 reference using reviewed frames and decoded-event metrics. Exact export compatibility, accelerator placement, copy cost, hardware profiles, precision drift, thermals, concurrency, and end-to-end throughput remain benchmark facts—not assumptions.

Full primary-source findings: [Portable Apple and NVIDIA acceleration options](../research/portable-acceleration-options.md).
