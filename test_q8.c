// test_q8.c
// Tests the int8 code in three steps, smallest to largest:
//   1. quantize_tensor: quantize then dequantize, check the error is small
//   2. matmul_NEON_q8:  compare against matmul_NEON_f32 on random data
//   3. forward_q8:      compare against forward on the real model
//
// This file includes run.c directly, so it can call every function in it.
// run.c must wrap its main() in  #ifndef TESTING ... #endif
// (llama2.c's run.c already does this).
//
// Usage:  ./test_q8 path/to/model.bin

#define TESTING
#include "run_NEON.c"

// random float between -1 and 1
float random_float(void) {
    float zero_to_one = (float)rand() / (float)RAND_MAX;
    return zero_to_one * 2.0f - 1.0f;
}

// index of the largest value in an array
int argmax_of(float* values, int n) {
    int best_index = 0;
    for (int i = 1; i < n; i++) {
        if (values[i] > values[best_index]) {
            best_index = i;
        }
    }
    return best_index;
}

// ---------------------------------------------------------------------
// TEST 1: quantize, then dequantize, and check every value came back close.
// The error for one value should never be more than half its group's scale,
// because rounding moves a value by at most 0.5 steps.
// ---------------------------------------------------------------------
int test_quantize_roundtrip(void) {
    int n = GS * 8;
    int num_groups = n / GS;

    float* original = malloc(n * sizeof(float));
    QuantizedTensor qx;
    qx.q = malloc(n * sizeof(int8_t));
    qx.s = malloc(num_groups * sizeof(float));

    for (int i = 0; i < n; i++) {
        original[i] = random_float();
    }

    quantize_tensor(&qx, original, n);

    int failures = 0;
    float worst_error = 0.0f;
    for (int i = 0; i < n; i++) {
        int group = i / GS;
        float scale = qx.s[group];
        float restored = (float)qx.q[i] * scale;
        float error = fabsf(restored - original[i]);
        if (error > worst_error) {
            worst_error = error;
        }
        float allowed = scale * 0.5f + 1e-6f;
        if (error > allowed) {
            failures = failures + 1;
        }
    }

    printf("TEST 1 quantize round trip: worst error = %f, failures = %d\n", worst_error, failures);

    free(original);
    free(qx.q);
    free(qx.s);

    if (failures == 0) {
        printf("  PASS\n\n");
        return 1;
    } else {
        printf("  FAIL: some values came back further than half a step away\n\n");
        return 0;
    }
}

// ---------------------------------------------------------------------
// TEST 2: run the float matmul and the int8 matmul on the same random data.
// The results will not match exactly, but the relative error should be small,
// around 1% or less.
// ---------------------------------------------------------------------
int test_matmul(void) {
    int n = GS * 8;     // input size, must be a multiple of GS
    int d = 64;         // output size, any value works
    int w_groups = (d * n) / GS;
    int x_groups = n / GS;

    float* w_float = malloc(d * n * sizeof(float));
    float* x_float = malloc(n * sizeof(float));
    float* out_float = malloc(d * sizeof(float));
    float* out_q8 = malloc(d * sizeof(float));

    for (int i = 0; i < d * n; i++) {
        w_float[i] = random_float();
    }
    for (int i = 0; i < n; i++) {
        x_float[i] = random_float();
    }

    QuantizedTensor wq;
    wq.q = malloc(d * n * sizeof(int8_t));
    wq.s = malloc(w_groups * sizeof(float));
    QuantizedTensor xq;
    xq.q = malloc(n * sizeof(int8_t));
    xq.s = malloc(x_groups * sizeof(float));

    quantize_tensor(&wq, w_float, d * n);
    quantize_tensor(&xq, x_float, n);

    matmul_NEON_f32(out_float, x_float, w_float, n, d);
    matmul_NEON_q8(out_q8, &xq, &wq, n, d);

    float max_diff = 0.0f;
    float max_ref = 0.0f;
    for (int i = 0; i < d; i++) {
        float diff = fabsf(out_float[i] - out_q8[i]);
        if (diff > max_diff) {
            max_diff = diff;
        }
        float ref = fabsf(out_float[i]);
        if (ref > max_ref) {
            max_ref = ref;
        }
    }
    float relative_error = max_diff / max_ref;

    printf("TEST 2 matmul: first 4 outputs\n");
    for (int i = 0; i < 4; i++) {
        printf("  float = %9.4f   int8 = %9.4f\n", out_float[i], out_q8[i]);
    }
    printf("  max difference = %f, relative error = %.2f%%\n", max_diff, relative_error * 100.0f);

    free(w_float);
    free(x_float);
    free(out_float);
    free(out_q8);
    free(wq.q);
    free(wq.s);
    free(xq.q);
    free(xq.s);

    if (relative_error < 0.05f) {
        printf("  PASS\n\n");
        return 1;
    } else {
        printf("  FAIL: int8 result is too far from float. Check the scale indexes and the j / j + k offsets\n\n");
        return 0;
    }
}

// ---------------------------------------------------------------------
// TEST 3: run the real model with forward, then with forward_q8, on the
// same tokens, and compare the logits at every position.
//
// The two passes run one after the other, not interleaved, because both
// write into the same KV cache. Mixing them would make the q8 pass read
// cache entries written by the float pass.
// ---------------------------------------------------------------------
int test_forward(char* checkpoint_path) {
    Transformer transformer;
    build_transformer(&transformer, checkpoint_path);

    int vocab_size = transformer.config.vocab_size;
    int num_steps = 16;

    float* float_logits = malloc(num_steps * vocab_size * sizeof(float));
    int* tokens = malloc(num_steps * sizeof(int));

    // pass 1: float. Start from token 1 (BOS) and pick the top token each step.
    int token = 1;
    for (int pos = 0; pos < num_steps; pos++) {
        tokens[pos] = token;
        float* logits = forward(&transformer, token, pos);
        float* saved = float_logits + pos * vocab_size;
        memcpy(saved, logits, vocab_size * sizeof(float));
        token = argmax_of(logits, vocab_size);
    }

    // pass 2: int8, fed the exact same tokens
    int top_token_matches = 0;
    float worst_relative_error = 0.0f;
    printf("TEST 3 forward vs forward_q8:\n");
    for (int pos = 0; pos < num_steps; pos++) {
        float* q8_logits = forward_q8(&transformer, tokens[pos], pos);
        float* ref_logits = float_logits + pos * vocab_size;

        int float_top = argmax_of(ref_logits, vocab_size);
        int q8_top = argmax_of(q8_logits, vocab_size);
        if (float_top == q8_top) {
            top_token_matches = top_token_matches + 1;
        }

        float max_diff = 0.0f;
        float max_ref = 0.0f;
        for (int i = 0; i < vocab_size; i++) {
            float diff = fabsf(ref_logits[i] - q8_logits[i]);
            if (diff > max_diff) {
                max_diff = diff;
            }
            float ref = fabsf(ref_logits[i]);
            if (ref > max_ref) {
                max_ref = ref;
            }
        }
        float relative_error = max_diff / max_ref;
        if (relative_error > worst_relative_error) {
            worst_relative_error = relative_error;
        }

        printf("  pos %2d: float top = %5d, int8 top = %5d, relative error = %.2f%%\n",
               pos, float_top, q8_top, relative_error * 100.0f);
    }
    printf("  top token matched at %d of %d positions\n", top_token_matches, num_steps);
    printf("  worst relative error = %.2f%%\n", worst_relative_error * 100.0f);

    free(float_logits);
    free(tokens);
    free_transformer(&transformer);

    // a few top-token mismatches are normal when two tokens score almost the same
    int required_matches = (num_steps * 3) / 4;
    if (top_token_matches >= required_matches) {
        printf("  PASS\n\n");
        return 1;
    } else {
        printf("  FAIL: int8 picks a different token too often. Check the quantize_tensor calls in forward_q8\n\n");
        return 0;
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s path/to/model.bin\n", argv[0]);
        return 1;
    }
    srand(42);

    int passed = 0;
    passed = passed + test_quantize_roundtrip();
    passed = passed + test_matmul();
    passed = passed + test_forward(argv[1]);

    printf("%d of 3 tests passed\n", passed);
    if (passed == 3) {
        return 0;
    } else {
        return 1;
    }
}