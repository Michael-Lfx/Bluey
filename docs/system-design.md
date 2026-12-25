# System design: a speed-oriented cross-vendor edge inference runtime

## 1. Product definition

Build a **runtime and orchestration layer** for local LLMs, not a universal kernel framework on day one. The product value should come from predictable low latency, high tokens/s, efficient device-memory use, correct backend selection, and reliable streaming across heterogeneous edge machines.

## 2. Architecture layers

```text
Application / SDK / CLI / OpenAI-compatible HTTP API
                         |
                 Session & Chat Layer
       chat templates / tokenizer / stop rules / tools
                         |
                Runtime / Scheduler
       admission / queues / batching / cancellation
       priorities / streaming / per-session state
                         |
                Execution Planner
       model placement / memory budgets / device choice
       precision policy / graph shape / fallback policy
                         |
                 Backend ABI
      load model / create context / prefill / decode
       sample / KV cache / synchronize / telemetry
          /             |             \
       ggml          vendor APIs       future custom
     (Metal etc.)  CUDA/HIP/OpenVINO   kernels
       \
        +---- CPU SIMD / GPU / NPU / unified memory
```

Keep tokenizer/chat-template handling above the device backend if the chosen backend supports a common model/tokenizer format. The backend owns tensor execution and device memory. The scheduler owns concurrency and admission. The planner owns placement and policy. These boundaries should remain testable without a GPU.

## 3. Backend strategy by hardware family

| Hardware family | Primary first-choice path | Secondary path / notes |
|---|---|---|
| Apple Silicon Mac | llama.cpp + Metal | CPU SIMD fallback; use native arm64 builds |
| NVIDIA DGX Spark (GB10) | llama.cpp CUDA for portability; evaluate NVIDIA TensorRT Edge-LLM as a tuned NVIDIA deployment backend | TensorRT Edge-LLM explicitly targets DGX Spark; not portable to AMD/Intel/Qualcomm |
| AMD Ryzen AI Max+ 395 / Strix Halo | llama.cpp HIP and Vulkan; benchmark both | Their relative wins can differ between prefill and decode; do not hard-code one as universally faster |
| Intel Core Ultra 285H / Series 3 388H | llama.cpp OpenVINO for CPU/GPU/NPU; SYCL/Vulkan where useful | Confirm the actual processor SKU and driver. NPU availability does not imply every model/op runs there |
| Qualcomm Snapdragon X Elite / X2 | llama.cpp OpenCL for Adreno GPU where validated; QAIRT QNN/Genie for Snapdragon NPU/LLM-specific deployment | This is the highest integration-risk area; SDK and model conversion are vendor-specific |

Do not promise that one model file and one backend setting will use every accelerator. Record actual selected device and reject silent fallback when the user explicitly requests an accelerator.

## 4. Performance model

Track at least these quantities:

- **TTFT** = queue + tokenization + prefill + first sample/stream event.
- **Prefill throughput** = prompt tokens / prefill seconds.
- **Decode throughput** = generated tokens / decode seconds, reported both per stream and aggregate under concurrency.
- **Peak and steady-state memory**: model weights, KV cache, temporary workspace, staging buffers, graph/pipeline allocations.
- **Energy/thermal behavior**: tokens per joule or tokens/s under sustained load, not only a short burst.

Important: the model's nominal FLOPs are not enough to predict decode performance. Decode often moves a large amount of weight and KV-cache data per emitted token; memory bandwidth and cache policy can dominate.

## 5. Data structures / APIs to stabilize first

```cpp
struct DeviceInfo {
    std::string id;
    std::string vendor;
    std::string name;
    uint64_t total_memory_bytes;
    uint64_t free_memory_bytes;
    std::vector<std::string> capabilities;
};

struct ModelDescriptor {
    std::string format;       // initially GGUF
    std::string architecture;
    uint64_t parameter_count;
    uint32_t layer_count;
    uint32_t context_train;
    std::vector<std::string> supported_precisions;
};

struct SessionOptions {
    uint32_t context_tokens;
    uint32_t max_new_tokens;
    uint32_t concurrency_priority;
    bool allow_cpu_fallback;
};

class IInferenceBackend {
public:
    virtual BackendCapabilities capabilities() const = 0;
    virtual LoadedModel load(const ModelDescriptor&, const PlacementPlan&) = 0;
    virtual Session create_session(const LoadedModel&, const SessionOptions&) = 0;
    virtual void prefill(Session&, TokenSpan) = 0;
    virtual Token decode_one(Session&, SamplingOptions) = 0;
    virtual void cancel(Session&) = 0;
};
```

Do not expose vendor handles or tensor structs in the public API. Add an escape hatch for backend-specific tuning only when evidence shows it is necessary.

## 6. Optimization sequence

1. Correct device detection and no-silent-fallback behavior.
2. Reproducible benchmark harness, phase timing, memory telemetry.
3. KV cache sizing, reuse and eviction.
4. Continuous batching / scheduler and fairness.
5. FlashAttention / fused kernels and quantized matmul selection, only where profiler evidence supports them.
6. Speculative decoding and multi-token prediction if target models/backends benefit.
7. Weight placement/offload (GPU, host RAM, NVMe) for models larger than fast memory.
8. Multi-device / distributed inference only after single-device scheduling and memory placement are mature.

## 7. How to study the reference projects

- **llama.cpp / ggml**: study GGUF loading, quantization kernels, backend registry, KV cache, graph planning, hybrid CPU/GPU offload, `llama-server` scheduling and benchmark tooling. Best first execution substrate for this prototype.
- **MLC LLM**: study ahead-of-time model compilation, model/library generation, TVM/TIR scheduling and cross-platform deployment. Strong candidate if compiler-driven portability is your desired differentiator.
- **OpenVINO GenAI**: study Intel-specific CPU/GPU/NPU pipelines, model conversion, compression, continuous batching and speculative decoding.
- **TensorRT Edge-LLM**: study NVIDIA deployment, engine building, precision/kernel optimization and hardware-specific serving for DGX Spark/Jetson/Drive.
- **Strata (`ro99/strata`)**: study memory-tier placement and sparse/MoE expert handling when model weights exceed VRAM/RAM. It is a C++20/CUDA specialized engine, not a generic multi-vendor base. There is also a separate `stratalab/strata-inference` Rust project; do not confuse the two.

## 8. Explicit non-goals for the first release

- Training or fine-tuning.
- General model-architecture parity with all Hugging Face models.
- Full VLM/audio pipeline.
- Universal NPU support.
- Custom kernels for every GPU family.
- NVMe expert paging before profiling a real MoE use case.
- Distributed inference / tensor parallelism across multiple devices.
