# Bluey architecture decisions

## Language boundary

Bluey is a C++20 library. A future Rust serving layer communicates through a versioned C ABI or local IPC; Rust owns HTTP/session concerns, while C++ owns model data, memory, graph/runtime, and accelerator interoperability.

## Public API boundary

Only `include/bluey/` is public. It describes model metadata, GGUF loading, tensor lookup/views, and logging. The GGUF cursor/parser, mmap implementation, platform handles, and parser-specific intermediate structures live under `src/internal/` and are not installed.

## Hybrid GGUF parsing

Bluey owns the GGUF parser and normalized data structures. When GGML is installed, Bluey uses GGML's authoritative `ggml_type_size` and `ggml_blck_size` definitions to compute tensor storage sizes. Without GGML, a deliberately limited fallback table handles known types and leaves unknown types with `storage_bytes == 0`. No GGML types escape the public API. This avoids binding the public library ABI to ggml while still using its format/type knowledge where it matters.

## Logging

Bluey exposes a small logging facade. The implementation uses spdlog when available; an offline stderr fallback keeps the core buildable without fetching third-party code. Engine modules do not include spdlog headers directly.

## Memory and lifetime

GGUF files are mapped read-only. `TensorCatalog` owns the mappings, and `TensorView` holds a shared mapping owner so its byte span remains valid even if the `LoadedModel` wrapper is destroyed. No eager weight copy is performed. Unknown tensor encodings expose a conservative byte range up to the next tensor offset or end of shard; consumers must not assume this range is an exact encoded tensor size.

## Model semantics and graph construction

GGUF contains architecture metadata and tensor weights, not a complete executable graph. `ModelInfo` is a normalized artifact description. A future model-family extension interprets architecture metadata and maps tensor names to logical operations; the graph builder constructs the logical transformer graph; the planner maps operations to CPU/GPU/NPU providers.
