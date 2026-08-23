# Portable Apple and NVIDIA acceleration options

Research date: 2026-08-22

## Decision

Use **one semantic model contract with two optimized deployment artifacts**, not one runtime everywhere:

- Keep the reviewed PyTorch checkpoint as the model source of truth.
- Export a native Core ML `mlprogram` for the M5 Pro path and an ONNX model for the NVIDIA path.
- Keep preprocessing, tensor names/shapes, class ordering, coordinate conventions, confidence meaning, and postprocessing behavior in a versioned manifest shared by both exports.
- Treat PyTorch CPU FP32 as the reference implementation. An accelerated artifact is accepted only after it passes frame-level and detection-level parity checks against that reference on reviewed footage.
- Start with FP16 for accelerated inference. It maps naturally to Core ML's default ML Program precision and TensorRT's common fast path, while avoiding the platform-specific calibration semantics of early INT8 adoption. Add quantization only after a representative Ground Truth corpus proves both speed and accuracy.

The fastest pipelines should be platform-native around that contract:

| Stage | M5 Pro optimized path | NVIDIA optimized path |
| --- | --- | --- |
| Decode | VideoToolbox, directly or through FFmpeg | NVDEC through FFmpeg or the NVDECODE API |
| Frame representation | `CVPixelBuffer` | CUDA-resident YUV/RGB buffer |
| Crop/resize/color conversion | VideoToolbox/Core Video/Metal or model image preprocessing | NVDEC postprocessing/CUDA |
| Inference | Native Core ML ML Program using CPU/GPU/Neural Engine | TensorRT, normally through ONNX Runtime's TensorRT EP with CUDA EP fallback |
| Development fallback | PyTorch MPS, then CPU | PyTorch CUDA or ONNX Runtime CUDA, then CPU |

This preserves shared model meaning without pretending that ONNX Runtime CoreML, PyTorch MPS, or host-memory OpenCV is the fastest interface to every accelerator.

## Hardware video decode

### Apple M5 Pro

Apple lists the 2026 M5 Pro MacBook Pro with a hardware media engine for H.264, HEVC, ProRes/ProRes RAW, a video decode engine, and AV1 decode. It also has a 16-core Neural Engine, a 16- or 20-core GPU, and 307 GB/s unified-memory bandwidth. "M5 Pro" is therefore not one reproducible benchmark configuration: the exact GPU core count, memory capacity, laptop size, power mode, and thermal state must be recorded in the performance protocol. [Apple M5 Pro MacBook Pro technical specifications](https://support.apple.com/en-us/126318)

[VideoToolbox](https://developer.apple.com/documentation/videotoolbox) is Apple's low-level hardware encode/decode framework and produces Core Video pixel buffers. Hardware availability is a runtime fact: `VTIsHardwareDecodeSupported` tests codec support, and a required-hardware decompression session can still fail when the format/configuration is unsupported or decoder resources are busy. The worker therefore needs an explicit software-decode fallback and must report which path it actually used. [Runtime codec query](https://developer.apple.com/documentation/videotoolbox/vtishardwaredecodesupported%28_%3A%29) · [Require-hardware behavior](https://developer.apple.com/documentation/videotoolbox/kvtvideodecoderspecification_requirehardwareacceleratedvideodecoder)

FFmpeg exposes this path as `-hwaccel videotoolbox`. This is the smallest useful replacement for the current `cv2.VideoCapture` loop and is appropriate for the cheap broadcast-index pass or an initial Python implementation. FFmpeg cautions that hardware decode often still requires copying frames back to system memory, so merely enabling `-hwaccel` does not prove an end-to-end accelerated pipeline. [FFmpeg hardware-acceleration options](https://www.ffmpeg.org/ffmpeg.html)

For the eventual optimized deep-analysis path, VideoToolbox should hand off `CVPixelBuffer` frames to a native Core ML model whose input is `ImageType`. Apple documents `ImageType` as the efficient route for passing `CVPixelBuffer` into prediction and warns that converting image data to `MLMultiArray` can become a bottleneck. [Core ML image input and output](https://apple.github.io/coremltools/docs-guides/source/image-inputs.html) A small Swift/Objective-C worker or bridge is justified here; a Python/PIL/NumPy boundary gives up the main advantage.

### NVIDIA

NVIDIA's Video Codec SDK exposes NVDEC independently of the CUDA compute/graphics engines. Current NVIDIA documentation recommends FFmpeg's `-hwaccel cuda`/`-hwaccel nvdec` path for automatic codec selection and documents H.264, HEVC, AV1, VP8, VP9, MPEG variants, VC-1, and MJPEG support at the SDK level. Actual profiles, bit depths, chroma formats, resolutions, and concurrent throughput depend on the selected GPU and must be checked against its support matrix. [FFmpeg with NVIDIA hardware acceleration](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.1/ffmpeg-with-nvidia-gpu/index.html) · [NVDEC programming guide](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvdec-video-decoder-api-prog-guide/index.html)

The meaningful advantage over host OpenCV is keeping frames in device memory: NVIDIA documents NVDEC output in video memory, CUDA postprocessing, and direct consumption by GPU inference. With FFmpeg, `-hwaccel cuda -hwaccel_output_format cuda` retains hardware frames instead of immediately downloading them. [NVDEC programming guide](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvdec-video-decoder-api-prog-guide/index.html) · [FFmpeg/NVDEC device-frame examples](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.1/ffmpeg-with-nvidia-gpu/index.html)

No NVIDIA SKU has been selected. The cloud design cannot promise AV1 support, memory capacity, decode concurrency, FP16/INT8 throughput, or a dossier latency until a specific GPU profile is named.

## Inference choices and constraints

### PyTorch MPS: lowest-friction Apple fallback, not the optimized target

PyTorch's `mps` device runs tensor operations on the Apple GPU through MPS Graph and tuned Metal Performance Shaders kernels. It lets the existing PyTorch/Ultralytics model run with a device change and is therefore the best bring-up and debugging path. It does not use the Neural Engine. [PyTorch MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html)

Constraints that matter here:

- Operator coverage is not identical to CPU/CUDA. PyTorch exposes `PYTORCH_ENABLE_MPS_FALLBACK=1` for unsupported operations; fallback is useful for correctness but can hide CPU/GPU transitions and destroy throughput. Benchmark with fallback logging/placement visible, not just a successful result. [MPS environment variables](https://docs.pytorch.org/docs/stable/mps_environment_variables.html)
- MPS allocator limits are tied to the device's recommended working set. Disabling the high-watermark limit can cause system-wide out-of-memory failure, which is unacceptable for a long local job sharing unified memory with decode, UI, and caches. [MPS environment variables](https://docs.pytorch.org/docs/stable/mps_environment_variables.html)
- Profile GPU work with `torch.mps.profiler`, whose OS Signposts are visible in Xcode Instruments. Waiting for every operation to complete improves trace readability but changes performance, so it must not be enabled in production benchmarks. [PyTorch MPS profiler](https://docs.pytorch.org/docs/stable/generated/torch.mps.profiler.start.html)

Use MPS to establish correctness quickly and as a fallback when Core ML conversion fails. Do not freeze architecture around it until the actual detector graph shows full accelerated operator coverage and acceptable end-to-end frame-transfer cost.

### Native Core ML: preferred M5 Pro deployment

Core ML Tools recommends converting PyTorch directly to Core ML without an intermediate ONNX file. Core ML 7+ emits the modern ML Program format by default, and Core ML can schedule supported work across CPU, GPU, and Neural Engine. [Direct PyTorch conversion](https://apple.github.io/coremltools/docs-guides/source/convert-pytorch.html) · [ML Program format](https://apple.github.io/coremltools/docs-guides/source/target-conversion-formats.html)

The practical path is:

1. Put the PyTorch model in evaluation mode and capture/export only tensor computation.
2. Convert directly to `mlprogram`, with an `ImageType` input that embeds the exact color order, scale, bias, crop/letterbox behavior, and fixed or enumerated input shape.
3. Begin with FP16 compute and `ComputeUnit.ALL`; compare CPU-only FP32, CPU+GPU, CPU+Neural Engine, and all-units only as profiling variants.
4. Save/compile the model and cache the compiled form rather than paying compilation/specialization on every job.

Core ML ML Programs use FP16 by default, while FP32 can be requested for sensitive operations or the entire graph. A fully FP32 ML Program excludes the Neural Engine, so precision must be selected from measured accuracy rather than assumed. [Core ML typed execution](https://apple.github.io/coremltools/docs-guides/source/typed-execution.html)

Fixed shapes are preferable. If multiple detector resolutions or batches are genuinely required, use a small set of `EnumeratedShapes`; Apple says enumerated shapes allow on-device compilation to optimize each finite shape and provide the best flexible-shape performance. Unbounded flexibility makes optimization harder, and fully dynamic layers can prevent Neural Engine execution. [Core ML flexible input shapes](https://apple.github.io/coremltools/docs-guides/source/flexible-inputs.html)

Conversion is a compatibility gate, not a file-format step. Core ML Tools reports unsupported PyTorch operations when conversion fails, and the `torch.export` conversion path has historically had less translation coverage than mature traced paths. The exact saved detector must be exported and validated before this path is considered available. [Core ML conversion API](https://apple.github.io/coremltools/docs/source/coremltools.converters.convert.html) · [Core ML `torch.export` limitations](https://apple.github.io/coremltools/docs-guides/source/model-exporting.html)

Use Xcode's Core ML performance report or `MLComputePlan` to inspect per-operation device placement, unsupported-device reasons, and estimated cost. This is necessary because `ComputeUnit.ALL` permits multiple devices but does not guarantee that the whole graph runs on the Neural Engine. [MLComputePlan](https://developer.apple.com/documentation/coreml/mlcomputeplan-1w21n) · [Apple Core ML performance tooling](https://developer.apple.com/videos/play/wwdc2024/10161/)

Ultralytics supports `.pt` to Core ML `.mlpackage` export, so the existing detector family has a realistic direct path. The checked-in version is old and the saved weights are unknown, so latest-documentation success must not be assumed; pin an exporter version and run parity validation on this exact checkpoint. [Ultralytics Core ML integration](https://docs.ultralytics.com/integrations/coreml)

### ONNX Runtime CoreML EP: useful compatibility experiment, not the default Apple hot path

Current official macOS ONNX Runtime wheels include the CoreML Execution Provider. It can generate an ML Program, select all Apple compute units, accept dynamic inputs, profile the Core ML compute plan, and cache the compiled captured subgraph. [ONNX Runtime CoreML EP](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)

It is attractive because the same `.onnx` graph can also run on NVIDIA. Its limits make it a benchmark candidate rather than the architectural default:

- The EP documents a finite operator set with restrictions on convolution, resize, slice, pooling, constants, and other shapes/attributes; unsupported graph regions fall through to lower-priority providers. [CoreML EP supported operators](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html#supported-operators) · [ORT graph partitioning](https://onnxruntime.ai/docs/reference/high-level-design.html)
- Dynamic inputs are allowed but documented as potentially slower. Static shapes can be required explicitly. [CoreML EP options](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html#available-options-new-api)
- Captured-subgraph compilation can cost minutes unless `ModelCacheDirectory` is configured. [CoreML EP model caching](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)
- Provider fallback can make a nominally accelerated model slower due to CPU operations and transfers; ORT explicitly warns that CPU fallback can hurt GPU performance. [ORT execution-provider troubleshooting](https://onnxruntime.ai/docs/performance/tune-performance/troubleshooting.html)
- ORT's generic tensor API does not by itself establish the native VideoToolbox `CVPixelBuffer`-to-`ImageType` handoff that makes the direct Core ML route compelling.

Benchmark it because it may be sufficient for simple, static YOLO graphs and minimizes integration code. Reject it if placement, copies, or cold compilation miss the local budget.

### NVIDIA CUDA and TensorRT

PyTorch CUDA is the lowest-friction NVIDIA baseline. ONNX Runtime's CUDA EP is the next portability step, but its package must match the CUDA and cuDNN major versions in the deployment environment. [ONNX Runtime CUDA compatibility](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements)

For optimized inference, register providers in this order:

1. `TensorrtExecutionProvider`
2. `CUDAExecutionProvider`
3. `CPUExecutionProvider`

ONNX Runtime recommends CUDA fallback for nodes TensorRT does not support. Partitioning is operationally useful, but every TensorRT/CUDA or CUDA/CPU boundary should be visible in profiling because fallback and copies can erase the gain. [ONNX Runtime TensorRT EP](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html) · [ORT provider priority](https://onnxruntime.ai/docs/execution-providers/)

TensorRT constraints that should shape the model now:

- Not every ONNX operator or attribute combination is supported. Missing parsers may require graph simplification or a plugin; prefer ordinary supported operators over custom plugins because plugins create a second implementation to maintain. [TensorRT operator support](https://docs.nvidia.com/deeplearning/tensorrt/latest/api/operators.html) · [Parser diagnostics](https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/troubleshooting-error-messages.html)
- Runtime dimensions require min/opt/max optimization profiles. Wide ranges can consume much more memory, and some tactics are only available when min=opt=max. Use fixed image geometry and a small explicit batch/profile set unless measurements prove dynamic shapes worthwhile. [TensorRT dynamic shapes](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/dynamic-shapes-basics.html)
- FP16 is a reasonable first optimized baseline, but reduced precision can move confidence scores and numerically sensitive operations. Validate thresholds and detector quality per artifact. INT8 requires representative calibration or explicit Q/DQ semantics and should not be adopted from throughput numbers alone. [TensorRT precision control](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/precision-control.html) · [TensorRT quantization](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/quantized-types-schemes.html)
- Serialized TensorRT engines are tied to settings, runtime versions, shape profiles, and normally the GPU architecture. Cache them, but key and invalidate the cache by model hash, ONNX opset, precision, TensorRT/ORT/CUDA versions, GPU identity, and profile set. [TensorRT engine caching and portability](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html#tensorrt-ep-caches) · [TensorRT support matrix](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html)
- Use ORT I/O Binding or an equivalent CUDA-resident API. ORT documents that ordinary calls copy CPU inputs to the device and device outputs back to CPU, which can dominate reported inference time. [ONNX Runtime I/O Binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html)

Ultralytics provides direct exports to ONNX and TensorRT engine formats with fixed/dynamic shapes and FP16/INT8 options. Use that as a bring-up path, but retain the ONNX artifact plus export manifest as the portable NVIDIA input; never treat a generated `.engine` as portable. [Ultralytics export formats](https://docs.ultralytics.com/modes/export) · [Ultralytics TensorRT integration](https://docs.ultralytics.com/integrations/tensorrt)

## What must be shared

The portable boundary should be smaller than the runtime:

1. **Canonical checkpoint and export manifest** — source hash, model code/exporter versions, class list, task, opset/deployment target, expected input/output names and shapes.
2. **Frame contract** — source presentation timestamp; crop rectangle in source pixels; orientation; RGB/BGR order; range; resize/letterbox rule; interpolation; normalization; and mapping from model coordinates back to the source frame/minimap.
3. **Raw model-output contract** — boxes/logits/keypoints before provider-specific convenience objects.
4. **Shared deterministic postprocessing** — confidence calculation, thresholding, class mapping, coordinate unpadding, duplicate suppression, and result ordering. Keep NMS out of the exported graph by default because backend operator coverage and implementations differ; embed it only if a measured platform path requires it, then prove equivalent results.
5. **Parity corpus** — the same reviewed frames, including overlays, replays, transitions, rescaled broadcasts, and compression artifacts, evaluated by PyTorch CPU FP32, Core ML, MPS fallback, ONNX Runtime CUDA, and TensorRT where available.
6. **Acceptance metrics** — tensor tolerances are diagnostic; the release gate should compare decoded detections/events (class agreement, box error/IoU, confidence drift around operating thresholds, missed/extra observations) because accelerated floating-point execution is not expected to be bit-for-bit identical.

PyTorch's modern ONNX exporter uses `torch.export`, normalizes the captured tensor graph, records shape constraints, supports explicit `dynamic_shapes`, and can verify the result with ONNX Runtime. It is the correct common ONNX export route when the saved model supports it. [PyTorch ONNX exporter](https://docs.pytorch.org/docs/stable/onnx.html)

Core ML should still be converted directly from the same PyTorch source because Apple explicitly recommends direct conversion. Sharing a checkpoint, manifest, test frames, and observable output contract provides stronger semantic portability than routing both platforms through an avoidable intermediate runtime.

## Profiling implications

Measure the full progressive pipeline, not isolated model milliseconds:

- source download/demux
- decode and seek
- device/host transfers
- crop, resize, color conversion, and normalization
- inference warmup and steady state
- postprocessing
- detector fusion and persistence
- peak and sustained memory
- throughput after thermal steady state

On Apple, record VideoToolbox hardware selection, then use Xcode Core ML reports/`MLComputePlan` for device placement and MPS OS Signposts for the PyTorch fallback. On NVIDIA, use `trtexec --dumpProfile` for layer timings and Nsight Systems for CUDA kernels, stream concurrency, H2D/D2H copies, and Video Codec SDK activity. NVIDIA specifically recommends Nsight Systems when transfer or host launch overhead is suspected. [TensorRT performance benchmarking](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html) · [Nsight Systems video/CUDA tracing](https://docs.nvidia.com/nsight-systems/UserGuide/)

ONNX Runtime can emit per-operator JSON traces, but those traces must be paired with provider-placement logs and native tooling. [ONNX Runtime profiling](https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html)

Report cold start separately from warm throughput. Core ML and TensorRT compile/specialize models, and TensorRT's first build may perform extensive tactic profiling; cache performance and invalidation are part of the product budget, not setup trivia.

## Implications for the current repository

The present pipeline has no intentional accelerated path:

- [`hybrid_detector.py`](../../../cv_processing/hybrid_detector.py#L246) and [`optimized_template_matcher.py`](../../../cv_processing/optimized_template_matcher.py#L303) decode through `cv2.VideoCapture` into host BGR frames.
- [`hybrid_detector.py`](../../../cv_processing/hybrid_detector.py#L100) calls the Ultralytics model without selecting MPS or CUDA and immediately copies result tensors to CPU NumPy.
- Its capability check tests CUDA only, not MPS ([`hybrid_detector.py`](../../../cv_processing/hybrid_detector.py#L756)).
- The Docker image deliberately installs CPU-only PyTorch ([`backend/Dockerfile`](../../../backend/Dockerfile#L20)).
- The deep extractor currently samples about once per second ([`hybrid_detector.py`](../../../cv_processing/hybrid_detector.py#L423)), so raw decode, sampling, and transfer costs are entangled with detector timing.

These are prototype constraints, not components to wrap in a universal accelerator abstraction. The extraction-architecture ticket should first separate timestamped decode/sampling, platform preprocessing, model inference, and shared postprocessing; then implement only the Apple backend needed for the first release and leave the NVIDIA backend behind the same narrow semantic contract.

## Unknowns to resolve by benchmark or prototype

- Exact M5 Pro SKU, memory, chassis, macOS version, power mode, and acceptable sustained thermal conditions.
- Exact NVIDIA GPU, driver/CUDA/TensorRT/ORT versions, memory, codec/profile support, and expected job concurrency.
- The architecture and exporter compatibility of `data/model/oldmodel.pt`; whether its preprocessing and NMS are already baked into Ultralytics convenience code; and whether a retrained model replaces it.
- Whether direct Core ML conversion places the full detector on Neural Engine/GPU, and whether ORT CoreML produces a competitive fully accelerated partition.
- Whether the Python FFmpeg/VideoToolbox path is fast enough for the coarse pass and how much benefit a native `CVPixelBuffer` worker adds in the deep pass.
- Best fixed/enumerated image shapes and batch sizes for sparse VOD sampling versus dense tactical tracking.
- Accuracy drift at FP16 and any later Core ML compression or TensorRT INT8 setting on Valorant broadcast frames.
- End-to-end decode/inference overlap and number of concurrent streams that maximize throughput without memory pressure or thermal collapse.

Until those are measured, the provisional 30-minute first-Map-Game and 90-minute complete-dossier targets are requirements to test, not evidence that either hardware path can meet them.
