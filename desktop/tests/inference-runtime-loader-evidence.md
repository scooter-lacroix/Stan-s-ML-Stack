# Exact runtime loader binding

The native Linux service uses the owner's published x86-64 archive
`llama-hip-8317454b64456fd372b21f6218f435376578b49c`
(SHA-256 `2a72d51c7a251d8d5c9c4f8085da0874f5981096932b8ad09aae95ac0fec31a7`).
It retains the already-verified read-only ELF and DSO file descriptors. Every
launch creates one 0700 aliases directory with the authenticated names and
SONAME links. The private loader path and working directory do not resolve
the mutable installed generation a second time; the OS still supplies
ROCm and other system dependencies. The child opens its actual aliases for reading, checks their verification-time
file stamps and then closes the temporary descriptors immediately before exec.
Descriptors remain close-on-exec and are not inherited by the worker.

Linux test coverage uses a tiny real ELF + SONAME library with the same
relative RUNPATH shape, and demonstrates that a normal installed generation
rename does not load successor bytes. It also verifies that a recorded
in-place alteration before exec refuses to start and that cleanup removes
only the owned aliases. This design does not claim a seal against an
administrator or a same-UID process mutating a loaded inode in place, and
does not override host proc restrictions.

An independent loader trace with the actual authenticated archive resolved
all nine needed owner-fork DSOs through the retained descriptor aliases.
The available host lacked the three ROCm DSOs
`libamdhip64.so.7`, `libhipblas.so.3`, and `librocblas.so.5`.
That was a loader trace, not a model, GPU, server/API, or installed-app run.
