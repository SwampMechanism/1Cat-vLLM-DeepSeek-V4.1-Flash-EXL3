# Still images with DeepSeek V4.1 Flash EXL3

**Scope.** A is [text build 10](deepseek-v41-1214-sm70.md). B added still images. This branch now supports [rolling prefill around images](#rolling-prefill-around-images) on top of B. All measurements used the [1214 checkpoint](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw), one request at a time.

B changed 22 Rust files relative to A. B's tested source tree was `af98831e8ceac397c76d2407a03bbe8bfd5a9338`; its release CLI SHA-256 was `7f0d16c72f98ee79f81ff616283b6a82cdc65c44185330289408f74f45147835`. The rolling update used CLI `2027306d4af3ab9e2a86cda37b0d9ff756d1dac5deff917a02b9476ac0011d5b`. All used ABI 20313 and the same native library, SHA-256 `9655cff0ea73106bc654bcc667f53234dfa4218da7728318731a2ad21dcb7e97`. These identify the measured artifacts, not expected reproducible build hashes. Run the same binary on both stages: the PP handshake cannot establish binary identity. Block media requests at the gateway before rolling back to A. Removing a marker is not a live configuration change.

<a id="enable-images-on-b-only"></a>

## Enable images on Vision builds

The 8 target `.1cw` files do not contain the vision tower or VL gate biases. Those weights come from the original checkpoint. An image request left A unready; a marker alone cannot fix A.

On B and the rolling update, **before starting either stage**, use [`./prepare.sh --vision`](1214-inputs.md#prepare-once-only-if-needed) with the same input paths as for text. It reuses valid packs. `--vision` belongs to the helper, **not** `onecat serve`. To revert to text only, remove only the `.require-dsv41-vision` marker in the private `model-view/` while stopped. Both processes read their configuration at startup; restart both after changing the marker.

1. Point both stages at the same dedicated `--model` view with matching config, tokenizer, `model.safetensors.index.json` and **all** referenced shards. The measured 45-shard set contained 266 vision tensors (`vision.*`, `aligner.*` and image boundary/newline embeddings) and 40 `layers.*.ffn.gate.bias_vl` vectors of shape `[384]`. Repeating the text pack does not supply these weights.
2. Check `vision_config`: 32 layers, width 1,024, 16 heads, intermediate width 2,816, patch 14, downsample 3, `max_image_tokens` in 4–1,024. `image_token_id` is 129264 at the root or under `text_config`; text `hidden_size` is 5,120 under `text_config` or at the root. The marker belongs in this model view, **not** in the pack or Engram directory. It makes loading mandatory and enables HTTP image admission. Without it B rejects media even if the tower happened to load.
3. Use the [reference profile](1214-inputs.md#reference-launch). B reused the text packs, DSpark5 and native library without repacking. In the startup logs expect 4 PP0 ranks with `native_vision=true` and 4 PP1 ranks with `native_vision=false`; **all 8** must show `vl_bias_layers=20` for this split.
4. A successful plan or `/ready` response alone is not enough. Check a known synthetic PNG via streaming `POST /v1/chat/completions` with `image_url` containing `data:image/png;base64,…`. Check a malformed PNG returns HTTP 400 without consuming tokens or rounds, then confirm a text request succeeds and the engine remains ready. This path supports still images, not video or per-request pixel limit overrides.

Image prefill inserts embeddings before mHC, breaks Engram history at images and uses VL routing. Decode and verify clear the image mask. FP16 ViT matrices stay in host RAM; encoding needs a 90 MiB staging buffer per PP0 rank plus scratch.

## Rolling prefill around images

B disabled PP2 lookahead for the entire request, even if the only image was in a cached prefix. The [scheduler](../crates/onecat-engine/src/scheduler/pp_lookahead.rs) now checks the current step and the actual next chunk after alignment and checkpoint cuts. It drains before any chunk touching an image and can overlap consecutive text chunks again afterwards. Image routing, restore pins, M-RoPE exclusion and the DSpark replay tail are unchanged. Before crossing a periodic save, it checks **raw image-aware Radix matches**: even a page without a restorable window could replace a page in the next stage's in-flight block table.

**Matched check against B.** Two fresh server starts on the same 8× V100, PP2 × TP4, 1,024-token chunks, FP16 KV, prefix cache, graphs and dynamic DSpark5. We sent the same nine synthetic requests in order, with temperature 0, seed 230715, thinking off and a 32-token cap. Each row is **one observation per build**, not a mean. TTFT is in seconds: server from engine submission, client from local HTTP POST to first streamed ID. It includes first-token generation, not just prefill kernels.

| Case | Input | Cached | Rolling tokens after | Server B → after | Client B → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text control | 10,046 | 0 | 9,904 | 4.435 → 4.422 | 4.492 → 4.477 |
| Red image | 12,791 | 0 | 12,384 | 9.258 → 6.025 | 9.297 → 6.064 |
| Blue image, same text | 12,791 | 0 | 12,384 | 8.007 → 5.011 | 8.045 → 5.042 |
| Two digit cards with text between | 20,432 | 0 | 17,232 | 23.827 → 20.036 | 23.917 → 20.120 |
| Exact repeat | 20,432 | 20,304 | 0 | 0.124 → 0.124 | 0.185 → 0.187 |
| Extend the text after both cards | 32,777 | 20,304 | 11,312 | 7.478 → 4.672 | 7.561 → 4.781 |
| Replace the second card | 20,432 | 8,192 | 10,096 | 12.536 → 10.235 | 12.605 → 10.308 |
| Short reversed pair | 1,978 | 0 | 0 | 1.426 → 1.405 | 1.453 → 1.430 |
| Long history, two cards | 156,892 | 0 | 154,192 | **112.524 → 62.052** | **112.919 → 62.465** |

B logged 9,904 rolling tokens for the text control and none for any image request. On the long input the update logged three `PP rolling prefill drained` segments (8,192 + 22,528 + 123,472 tokens). Server TTFT fell **44.9%** on that pair. No decode speedup is implied. The exact repeat only needed the final 128 tokens; it did not enter lookahead.

All nine pairs matched on request and output-ID hashes, stop reason, cached and fresh token counts, and speculative round and proposal counters. Both builds answered the arithmetic, color and ordered digit checks correctly. We checked one chat request and one TTFT sample per measurement using counter deltas. Separately, the update rejected an invalid PNG with HTTP 400 and zero tokens or rounds, then answered a text request. The measured-feature Rust workspace passed 817 tests (3 ignored), formatting, Clippy and source hygiene. The library was unchanged; no new native CTest run or concurrent-load claim.

## Matched text requests

Historical implementation comparison, separate from the [workload benchmarks](1214-results.md): 1 request at a time on 8× V100 32 GiB, PP2 × TP4, FP16 KV, dynamic DSpark5, graphs, prefix cache, prefill chunk 1,024. Tools and thinking on, temperature 1, top-p 1, top-k 64.

Triples are **A / B / B after**. `B_after` reused B after the 9 checks below, before the separate 2-card request. Means cover 6 warmed seeds per length, excluding 1 prime per length and window. Repeat primes were already cached.

| Input | Fresh | Server tok/s | B vs A | Server ms/round | Tokens/round (all) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 332 | 140 | 119.72 / 119.58 / 123.22 | −0.12% | 22.823 / 22.849 / 22.174 | 2.733 |
| 64,000 | 128 | 119.91 / 119.55 / 121.37 | −0.31% | 24.679 / 24.758 / 24.381 | 2.960 |
| 261,056 | 128 | 111.27 / 111.59 / 113.01 | +0.29% | 25.694 / 25.619 / 25.295 | 2.860 |

| Input | Server TTFT (ms) | Client TTFT (ms) | Mean SSE gap p95 (ms) |
| ---: | ---: | ---: | ---: |
| 332 | 133.25 / 133.56 / 133.89 | 136.14 / 136.75 / 136.83 | 23.57 / 23.58 / 22.80 |
| 64,000 | 145.00 / 145.12 / 145.13 | 332.98 / 351.39 / 349.50 | 25.45 / 25.53 / 25.17 |
| 261,056 | 195.28 / 194.17 / 193.26 | 948.36 / 921.97 / 897.87 | 26.68 / 26.55 / 26.21 |

[Per-request data](vision-10.csv): in **each** B window, **18/18** hashes of all 256 output IDs matched A at the same length and seed. Request hashes, cache splits, rounds, draft widths and proposed, accepted and delivered counts also matched. Baseline match fields are blank.

After the first token, server tok/s = 255 / TPOT sum (s); SSE uses the first-to-last ID span. Divide TPOT sum (ms) and 255 by rounds for cost and yield respectively. Rates and gap percentiles are per-response means.

At 64,000, client TTFT (from POST) rose **18.4 ms** on B and 16.5 ms after images versus A. Server TTFT (from submission) rose only 0.12 and 0.13 ms. The cause is unknown. Sequential windows prove neither zero overhead nor a speedup.

## Synthetic media on B

[Media results](vision-media-10.csv): **9/9** checks passed, including colors, digit cards in both orders, a repeat and text after media. An invalid PNG returned HTTP 400 with zero tokens and rounds; the next request succeeded. First **text** took 6.04 and 6.10 s for new 1584 × 1134 cards versus 0.17 s for a repeat with 848 cached tokens.

Separately, 2 new cards yielded the expected digits in order: 1,989 fresh tokens, none cached, 12.09 s to first **ID**, 256-token cap reached (107 rounds, 99.61 server tok/s). Do not compare this rate with text. Blanks mean unreported or inapplicable.

B passed a release build with the measured features, formatting, workspace Clippy (all targets, warnings denied), source hygiene and 2 filtered Rust invocations: 35 passes for `vision` and 3 for `deepseek_vit`. These are filter counts, not a full workspace or CTest rerun. The requests went to a local server; these checks do not measure isolated ViT time, general OCR quality, gateway latency, host restart behavior or concurrent image encoding and text decode.
