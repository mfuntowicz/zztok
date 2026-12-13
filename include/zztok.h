/* zztok — exact byte-level BPE tokenizer engine for Qwen3.5 (and compatible
 * byte-level BPE models), C ABI v1.
 *
 * Ownership and lifetime:
 *   - A `zztok_model` is immutable after construction. Any number of workers
 *     may share one model concurrently; the model may outlive all workers.
 *   - A `zztok_worker` owns mutable scratch and cache state. It handles one
 *     call at a time and is NOT thread-safe; give each thread its own worker.
 *     Destroy the worker before the model.
 *   - Pointers are pointer+length pairs. IDs are fixed-width uint32. No Zig
 *     slices or allocator state crosses this boundary. No panics escape:
 *     every failure is a `zztok_status`.
 *
 * Buffer contract:
 *   - An output buffer that is too small yields ZZ_ERR_SPACE_LEFT and sets
 *     the corresponding `required_*` out parameter. A truncated success is
 *     never returned. Callers may pass NULL with cap 0 to probe capacity.
 *   - `text` must be valid UTF-8; checked entry points reject invalid UTF-8
 *     with ZZ_ERR_INVALID_ARG. The explicitly named valid_utf8 entry points
 *     assume validity instead of checking it. Empty text yields zero IDs.
 *   - Invalid token IDs in `decode` yield ZZ_ERR_INVALID_ID with no output.
 *
 * Threading: model construction and worker construction are not required to
 * be thread-safe against each other, but a constructed model is read-only
 * and safe to share. Workers are independent.
 */
#ifndef ZZTOK_H
#define ZZTOK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ZZTOK_ABI_VERSION 1u

typedef enum {
    ZZ_OK = 0,
    ZZ_ERR_NOMEM = 1,             /* allocation failed */
    ZZ_ERR_INVALID_ARG = 2,       /* null handle, invalid UTF-8, bad option */
    ZZ_ERR_BAD_IMAGE = 3,         /* corrupted or incompatible compiled image */
    ZZ_ERR_UNSUPPORTED_MODEL = 4, /* pipeline/grammar not supported: fail closed */
    ZZ_ERR_SPACE_LEFT = 5,        /* output buffer too small; required_* set */
    ZZ_ERR_INVALID_ID = 6,        /* decode saw an out-of-range token id */
    ZZ_ERR_IO = 7                 /* file read/write failure */
} zztok_status;

typedef struct zztok_model zztok_model;
typedef struct zztok_worker zztok_worker;

/* Backend selection for workers. 2 is reserved for the NEON path (M2);
 * requesting an unavailable backend yields ZZ_ERR_INVALID_ARG (fail closed,
 * never a silent downgrade). */
#define ZZTOK_BACKEND_AUTO 0u
#define ZZTOK_BACKEND_SCALAR 1u
#define ZZTOK_BACKEND_NEON 2u

typedef struct {
    /* Number of pre-token cache entries. 0 disables the cache entirely
     * (no cache allocation). This is the knob behind zztok-no-cache. */
    uint32_t cache_capacity;
    uint32_t backend;
} zztok_worker_options;

/* ABI version this library was built against. */
uint32_t zztok_abi_version(void);

/* --- model ------------------------------------------------------------- */

/* Compile an in-memory tokenizer.json (exact bytes, e.g. the pinned
 * Qwen3.5-4B asset) into an immutable model. Unsupported pipeline
 * configurations yield ZZ_ERR_UNSUPPORTED_MODEL. */
zztok_status zztok_model_from_json(const uint8_t *json, size_t json_len,
                                   zztok_model **out_model);

/* Convenience: read a file and compile it. Same semantics. */
zztok_status zztok_model_from_file(const char *path_utf8,
                                   zztok_model **out_model);

void zztok_model_destroy(zztok_model *model);

size_t zztok_vocab_len(const zztok_model *model);
size_t zztok_added_len(const zztok_model *model);

/* --- worker ------------------------------------------------------------ */

zztok_status zztok_worker_new(const zztok_model *model,
                              zztok_worker_options options,
                              zztok_worker **out_worker);

void zztok_worker_destroy(zztok_worker *worker);

/* Clear cache and scratch state; keep allocations for reuse. */
void zztok_worker_reset(zztok_worker *worker);

/* --- encode ------------------------------------------------------------ */

/* Encode UTF-8 text to token ids. Semantics: add_special_tokens=false
 * (recognizes added tokens present in the text; never auto-inserts).
 *
 * out_ids/out_cap: caller-owned buffer for up to out_cap ids.
 * out_len: set to the number of ids written on success.
 * required_ids: on ZZ_ERR_SPACE_LEFT, set to the total capacity needed. */
zztok_status zztok_encode(zztok_worker *worker, const uint8_t *text,
                          size_t text_len, uint32_t *out_ids, size_t out_cap,
                          size_t *out_len, size_t *required_ids);

/* Encode text already known to be valid UTF-8, for callers such as Rust &str
 * adapters. The caller guarantees validity for the duration of the call;
 * violating that precondition is a contract violation. Pointer, length,
 * output-capacity and status handling are identical to zztok_encode. The input
 * is borrowed only for the call and is never retained. */
zztok_status zztok_encode_valid_utf8(
    zztok_worker *worker, const uint8_t *text, size_t text_len,
    uint32_t *out_ids, size_t out_cap, size_t *out_len, size_t *required_ids);

/* Borrowed text descriptor for batch encoding. Descriptors and their bytes
 * must remain alive and immutable for the duration of the call. */
typedef struct {
    const uint8_t *bytes;
    size_t len;
} zztok_text;

/* Encode a batch in input order. This operation is available for byte-level
 * BPE workers; other model families yield ZZ_ERR_UNSUPPORTED_MODEL. */
zztok_status zztok_encode_batch(
    zztok_worker *worker, const zztok_text *texts, size_t text_count,
    uint32_t *out_ids, size_t out_cap, size_t *out_len, size_t *required_ids);

/* Trusted-UTF-8 batch counterpart. Every descriptor must contain valid UTF-8;
 * all pointer, length, output-capacity and status checks remain in force. */
zztok_status zztok_encode_batch_valid_utf8(
    zztok_worker *worker, const zztok_text *texts, size_t text_count,
    uint32_t *out_ids, size_t out_cap, size_t *out_len, size_t *required_ids);

/* Exact token count for the same semantics, without materializing ids.
 * A distinct API: counts never stand in for materialized ids. */
zztok_status zztok_encode_count(zztok_worker *worker, const uint8_t *text,
                                size_t text_len, size_t *out_count);

/* --- decode ------------------------------------------------------------ */

/* Decode token ids to bytes. Semantics: special tokens are included
 * (reference decode(ids, skip_special_tokens=false)).
 *
 * out_bytes/out_cap, out_len, required_bytes follow the buffer contract. */
zztok_status zztok_decode(zztok_worker *worker, const uint32_t *ids,
                          size_t id_count, uint8_t *out_bytes, size_t out_cap,
                          size_t *out_len, size_t *required_bytes);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ZZTOK_H */