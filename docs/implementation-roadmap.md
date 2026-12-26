# Bluey implementation roadmap

## Completed in this source package

- Rename the project, namespaces, targets, executable, and public include root to Bluey.
- Establish a small public C++ API (`ModelInfo`, `GgufLoader`, `LoadedModel`, `TensorCatalog`, `TensorView`, logging facade).
- Move parser cursor, mmap implementation, and parsed-shard structures under `src/internal/`.
- Add configurable GGUF parser limits, duplicate tensor checks, shard version/alignment/metadata consistency checks, tensor bounds and overlap validation.
- Keep tensor bytes read-only and mmap-backed; `TensorView` retains the mapping lifetime independently.
- Add the optional GGML tensor-layout adapter and optional spdlog backend.
- Add an installable CMake package, inspector CLI, and synthetic regression test.

## Next milestone: ModelConfig and model-family registry

1. Add typed accessors for required metadata keys without deleting raw metadata.
2. Normalize common transformer fields into `ModelConfig`: architecture, layer count, embedding length, attention heads, KV heads, context length, vocabulary size, RoPE parameters, and MoE fields.
3. Add tensor-name lookup helpers for architecture-specific mappings.
4. Introduce `IModelFamily` with `supports(ModelInfo)`, `describe(ModelInfo)`, and `build_graph(...)` only after the metadata contract is tested.
5. Implement one model family first (Qwen-family GGUF variant selected from a real fixture).

## Following milestone: logical graph, not kernels

Build a backend-independent graph representation for RMSNorm, linear projection, RoPE, attention, residual, FFN/MoE, and output projection. Graph construction belongs to the model-family layer. The execution planner—not the GGUF loader—will decide CPU/GPU/NPU placement, fusion, memory residency, and transfers.

## Explicitly deferred

- Tokenizer and chat templates.
- Tensor dequantization and numerical tensor wrappers.
- CPU/GPU/NPU kernels and device scheduling.
- KV cache, continuous batching, SSD expert paging, and speculative decoding.
- Automatic split-shard discovery.

These are deferred to keep the current milestone focused on trustworthy model data and ownership semantics.
