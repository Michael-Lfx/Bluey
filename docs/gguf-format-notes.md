# GGUF loader notes

A GGUF file contains a fixed header, key/value metadata, tensor descriptors, alignment padding, then tensor payload bytes.

A tensor descriptor records a name, dimensionality, dimensions, GGML type ID, and offset relative to the tensor data section. The tensor data section begins at the metadata/descriptor end rounded up to `general.alignment` (default 32).

The logical element count is the product of dimensions. It is not generally equal to the number of bytes: quantized GGML formats pack blocks of logical elements and include scales/minima or other block metadata.

The loader preserves raw GGML type IDs. Only known layouts receive a calculated `storage_bytes`; unknown formats are not guessed. Before allocating or copying unknown tensors, resolve their layout through a tested type registry.

The mapping is read-only. A tensor's `absolute_offset` is a file offset, while `relative_offset` is relative to the data section. Keep these two meanings distinct in code and logs.
