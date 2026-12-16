# Engram routing metadata for 1214

[`engram_hash.bin`](engram_hash.bin) is a **data file**, not an executable or a weight shard. It supplies the tokenizer lookup and the bucket geometry required by the [offline adapter](../../crates/onecat-models/examples/engram1214.rs). The large embedding tables are separate [external inputs](../../docs/1214-inputs.md). The adapter checks the exact size and SHA-256 before converting this file to a small Safetensors sidecar.

From the repository root:

```bash
printf '%s  %s\n' 659cc86ca69dca3ddc82bbc2710b138256dcb983f1135eddb76da392a7665431 assets/engram-1214/engram_hash.bin | sha256sum --strict --check
```

## Provenance and format

Derived from DeepSeek's [1214 tokenizer, configuration and Engram reference](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) under the [MIT license](LICENSE). The tokenizer SHA-256 is `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b`, also listed in the [quantized model manifest](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw/blob/2d9428a036f1d31cc5069ed020a86aea66de8f1a/model/MANIFEST.sha256). This file does not contain tokenizer strings, training examples or inference requests.

The 517,988 bytes are little-endian DSEH v1, in this order:

| Field | Storage | Interpretation |
| --- | --- | --- |
| Header | `DSEH` + 8 × i32 | Version 1, vocabulary 129280, two layers, max n-gram 4, eight heads per order, compressed pad ID 2, layers 1 and 14 |
| Token map | 129280 × i32 | Original ID → normalized token class, 99,092 distinct classes |
| Multipliers | 2 × 4 × i64 | One vector of odd multipliers per layer |
| Bucket sizes | 2 × 24 × i64 | Distinct successive primes above 15,999,999, in layer order |
| Row offsets | 2 × 24 × i64 | Exclusive prefix sums reset at each layer; total rows 384,006,168 and 384,016,682 |

For derivation, we decoded single IDs with special tokens retained (`tokenizers` 0.23.3). A replacement character selects the original token spelling. Otherwise we applied NFKC, NFD, accent stripping, lowercasing and ASCII space/tab/CR/LF collapsing, preserving a lone space across trimming. Empty normalized strings fall back to the decoded value. Equal keys get the same ID in first-seen order. With `N = 99092`, the four multipliers per layer are `2u + 1` for signed 64-bit draws from `[0, floor(floor((2^63−1)/N)/2))` using NumPy 2.3.5 `default_rng(10007 × layer)`. No tokenizer processing or random generation is needed at launch.
