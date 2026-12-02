# Benchmarks run on CUDA only

The `hf-bnb` runner refuses to start when `torch.cuda.is_available()` is false or when `device` does
not name a CUDA device. It raises instead of continuing.

Reduced-precision inference is the whole reason this runner exists, and bitsandbytes' CPU and Apple
Silicon paths are neither feature-equivalent nor numerically identical to its CUDA kernels. Falling
back to unquantized weights on another device would still produce plausible scores, which is the
worst outcome available: numbers that look like they belong to the 4-bit column and are not. A run
that cannot be quantized is a configuration error, so it is reported before any tokenizer or weight
is loaded.

A consequence worth stating, because the repository name invites the opposite reading: "mobile"
describes the **target model**, never the **host device**.
