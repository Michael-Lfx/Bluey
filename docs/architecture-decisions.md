# Architecture decisions — initial GGUF loader

## Language boundary

The inference engine is C++20. The serving layer is planned as Rust and communicates with the engine through a versioned C ABI or a local IPC boundary. Rust owns HTTP concerns; C++ owns model memory, graph/runtime, and accelerator interoperability.

## Format vs model semantics

`formats/gguf` knows the GGUF binary format. It does not know transformer semantics.
`ModelInfo` is a normalized description of the artifact.
`models/` and `families/` interpret architecture metadata and build execution graphs.
`runtime/` schedules and executes those graphs.

## Memory

The loader uses read-only mmap. It does not eagerly copy all model weights into heap allocations. Tensor descriptors retain a shared mapping owner. The OS page cache is the initial backing/residency mechanism; a later explicit residency manager may stage selected ranges into RAM/GPU/NPU memory.

## Graph construction

GGUF stores architecture metadata and tensor weights, not a complete executable inference graph. A model-family implementation builds the logical graph from `ModelInfo` and the tensor catalog. The execution planner maps graph operations to providers.

## Why self-contained parsing first

The initial parser is dependency-free and useful for learning, tests, and deterministic metadata inspection. A future ggml-base adapter or differential test can be added. The normalized ModelInfo/ModelStore boundary must remain independent of whichever parser implementation is selected.
