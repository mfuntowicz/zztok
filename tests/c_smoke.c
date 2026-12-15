/* Compile against include/zztok.h (the orchestrator may use -Iinclude). */
#include "../include/zztok.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check_status(zztok_status status, int line) {
    if (status != ZZ_OK) {
        fprintf(stderr, "zztok status %d at c_smoke.c:%d\n", (int)status, line);
    }
    assert(status == ZZ_OK);
    return status == ZZ_OK;
}

#define REQUIRE_OK(expression)                  \
    do {                                        \
        status = (expression);                  \
        if (!check_status(status, __LINE__)) {  \
            goto cleanup;                       \
        }                                       \
    } while (0)

int main(void) {
    static const uint8_t text[] = "Hello, world!";
    const size_t text_len = sizeof(text) - 1u;
    uint32_t ids[256];
    uint8_t decoded[4096];
    size_t id_count = 0u;
    size_t required_ids = 0u;
    size_t counted_ids = 0u;
    size_t decoded_len = 0u;
    size_t required_bytes = 0u;
    size_t index;
    int exit_code = EXIT_FAILURE;
    zztok_status status = ZZ_OK;
    zztok_model *model = NULL;
    zztok_worker *worker = NULL;
    zztok_worker_options options;

    options.cache_bytes = 4096u * 64u; /* 4096 entries x 64 B */
    options.backend = ZZTOK_BACKEND_AUTO;

    REQUIRE_OK(zztok_model_from_file(
        "models/qwen35-4b/tokenizer.json", &model));
    REQUIRE_OK(zztok_worker_new(model, options, &worker));
    REQUIRE_OK(zztok_encode(
        worker, text, text_len, ids, 256u,
        &id_count, &required_ids));

    printf("encode status=%d ids=", (int)status);
    for (index = 0u; index < id_count; ++index) {
        printf("%s%u", index == 0u ? "" : " ", (unsigned)ids[index]);
    }
    putchar('\n');

    REQUIRE_OK(zztok_encode_count(worker, text, text_len, &counted_ids));
    assert(counted_ids == id_count);
    if (counted_ids != id_count) {
        fprintf(stderr, "count API disagrees with encode\n");
        goto cleanup;
    }

    REQUIRE_OK(zztok_decode(
        worker, ids, id_count, decoded, sizeof(decoded),
        &decoded_len, &required_bytes));
    printf("decode status=%d bytes=", (int)status);
    if (decoded_len > 0u) {
        fwrite(decoded, 1u, decoded_len, stdout);
    }
    putchar('\n');

    assert(decoded_len == text_len);
    assert(memcmp(decoded, text, text_len) == 0);
    if (decoded_len != text_len || memcmp(decoded, text, text_len) != 0) {
        fprintf(stderr, "decode round-trip mismatch\n");
        goto cleanup;
    }

    exit_code = EXIT_SUCCESS;

cleanup:
    zztok_worker_destroy(worker);
    zztok_model_destroy(model);
    return exit_code;
}
