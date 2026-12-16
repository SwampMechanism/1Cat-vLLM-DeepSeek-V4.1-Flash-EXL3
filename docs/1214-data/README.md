# Measurement tables

These are counters from the [runs described here](../1214-results.md), not new runs of the checkout. One host, eight V100-SXM2 32 GiB cards, PP2 × TP4, one active request, FP16 KV and dynamic DSpark5, except for the single-GPU operator experiment. The recorded SM/memory clock snapshot was 1,530/877 MHz. We did not establish that the clocks were locked.

| File | Contents |
| --- | --- |
| [builds.csv](builds.csv) | ABI and observed CLI / shared library SHA-256 for the text builds. These are artifact identifiers, not reproducible-build promises. [Vision B](../1214-vision.md) has a different CLI. |
| [harness.csv](harness.csv) | Ten turns in one scripted coding session, build 08. `session_tokens` and `session_ms` are cumulative. Do not sum these columns. |
| [prefill-10.csv](prefill-10.csv) | Two independent fresh inputs. TTFT includes the first output token. |
| [long-10.csv](long-10.csv) | Long-context checks. Only `role=reason` contributes to the three-seed reasoning mean. |
| [sweep.csv](sweep.csv) · [decode.csv](decode.csv) | Four builds × six input lengths × (one prime + six measured seeds). The 36 paired 07d vs 10 rows are a subset, not extra samples. |
| [synthetic-08.csv](synthetic-08.csv) | Copy and marker tasks. The copy average excludes the prime. |
| [exl3-l00.csv](exl3-l00.csv) | Early layer-zero operator on one V100. `holdout,tp4all,6` compares the maxima of per-shard medians, not multi-GPU wall time. |
| [quality.csv](quality.csv) · [ctest-10.txt](ctest-10.txt) | Four targeted cases × three seeds on 09 and 10. The text build 10 CTest list contains test names, not a raw execution log. |
| [Vision text](../vision-10.csv) · [media](../vision-media-10.csv) | Three sequential windows, 18 matched requests each. The nine `checks` rows are distinct from the `separate` request. |

In the sweep, `ttft`, `client_ttft` and `tpot` are seconds; `tpot` is the **sum** of post-first intervals. Divide `decode` by that sum before averaging per length. Use `sse_tps` for the client stream clock. The client Harness uses milliseconds and server counters use microseconds as indicated by their suffixes. Keep different builds and workloads separate.

Request and output fingerprints were compared before export. The public tables retain the match flags, not private prompts, outputs or their hashes. Blank comparison fields identify the reference rows. The short expected/observed strings in the media file are synthetic test labels. These tables let you recompute rates and check reported pairings, not independently regenerate the responses.

## Recompute from the repository root

The commands below use only the saved tables. No model, build, network or GPU is required.

```bash
cd docs/1214-data
export LC_ALL=C
sha256sum --strict --check SHA256SUMS
awk -f summary.awk prefill-10.csv harness.csv long-10.csv synthetic-08.csv sweep.csv ../vision-10.csv
```

For paired round costs and the exact sampling policy see [the tuning notes](../deepseek-v41-1214-sm70.md#late-internal-tuning-matched-decode-sweep). These project-generated result tables are distributed with the [engine](../../LICENSE); the model and tokenizer terms are separate.
