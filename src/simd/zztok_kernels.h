/* Internal native-width ISA-kernel ABI. Not part of zztok's public C API. */
#ifndef ZZTOK_KERNELS_H
#define ZZTOK_KERNELS_H

#include <stdint.h>

#define ZZTOK_KERNEL_ABI_VERSION 2u
#define ZZTOK_KERNEL_BLOCK_LENGTH 16u
#define ZZTOK_KERNEL_CHUNK_CAPACITY 256u
#define ZZTOK_KERNEL_MASK_WORDS 4u

typedef enum {
    ZZTOK_KERNEL_TIER_SCALAR = 1,
    ZZTOK_KERNEL_TIER_NEON = 2,
    ZZTOK_KERNEL_TIER_SVE = 3,
    ZZTOK_KERNEL_TIER_SVE2 = 4,
    ZZTOK_KERNEL_TIER_AVX2 = 5,
    ZZTOK_KERNEL_TIER_AVX512 = 6,
    ZZTOK_KERNEL_TIER_SSE2 = 7
} zztok_kernel_tier;

/* Bit i describes byte i. Four words cover the maximum 2048-bit SVE VL. */
typedef struct {
    uint64_t words[ZZTOK_KERNEL_MASK_WORDS];
} zztok_class_mask;

typedef struct {
    zztok_class_mask ascii;
    zztok_class_mask letter;
    zztok_class_mask mark;
    zztok_class_mask number;
    zztok_class_mask white_space;
    zztok_class_mask cr_lf;
    zztok_class_mask punct_like;
} zztok_chunk_class;

typedef uint32_t (*zztok_kernel_chunk_width_fn)(void);
typedef void (*zztok_classify_chunk_fn)(const uint8_t *block,
                                        zztok_chunk_class *out_classes);

typedef struct {
    uint32_t abi_version;
    uint32_t tier;
    zztok_kernel_chunk_width_fn chunk_width;
    zztok_classify_chunk_fn classify_chunk;
} zztok_kernel_vtable;

uint32_t zztok_kernel_chunk_width_scalar(void);
uint32_t zztok_kernel_chunk_width_neon(void);
uint32_t zztok_kernel_chunk_width_sve(void);
uint32_t zztok_kernel_chunk_width_sve2(void);
uint32_t zztok_kernel_chunk_width_sse2(void);
uint32_t zztok_kernel_chunk_width_avx2(void);
uint32_t zztok_kernel_chunk_width_avx512(void);

void zztok_kernel_classify_scalar(const uint8_t *block,
                                  zztok_chunk_class *out_classes);
void zztok_kernel_classify_neon(const uint8_t *block,
                                zztok_chunk_class *out_classes);
void zztok_kernel_classify_sve(const uint8_t *block,
                               zztok_chunk_class *out_classes);
void zztok_kernel_classify_sve2(const uint8_t *block,
                                zztok_chunk_class *out_classes);
void zztok_kernel_classify_sse2(const uint8_t *block,
                                zztok_chunk_class *out_classes);
void zztok_kernel_classify_avx2(const uint8_t *block,
                                zztok_chunk_class *out_classes);
void zztok_kernel_classify_avx512(const uint8_t *block,
                                  zztok_chunk_class *out_classes);

#endif /* ZZTOK_KERNELS_H */
