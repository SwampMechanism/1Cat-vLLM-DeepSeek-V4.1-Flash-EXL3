# SPDX-License-Identifier: Apache-2.0
# Recalculate rates from this directory's flat numeric/label tables only.
BEGIN { FS = "," }
function fail(reason) {
    print FILENAME ":" FNR ": " reason > "/dev/stderr"
    failed = 1
    exit 1
}
function col(name) {
    if (!(name in index_of) || $(index_of[name]) == "") fail("missing " name)
    return $(index_of[name])
}
{ sub(/\r$/, "") }
FNR == 1 {
    for (key in index_of) delete index_of[key]
    for (i = 1; i <= NF; i++) index_of[$i] = i
    width = NF
    file = FILENAME
    sub(/^.*\//, "", file)
    next
}
NF != width || /"/ { fail("unexpected CSV format") }
file == "harness.csv" {
    output += col("output_tokens"); ms += col("decode_ms"); elapsed = col("elapsed_s")
    server += col("server_tokens"); us += col("server_decode_us")
    if (output != col("session_tokens") || ms != col("session_ms")) fail("session counter mismatch")
    turns++
}
file == "prefill-10.csv" {
    if (col("cached") != 0) fail("cache hit in fresh input")
    printf "Fresh %d: %.2f server, %.2f client input tok/s\n", col("fresh"), col("fresh") / col("server_ttft_s"), col("fresh") / col("client_ttft_s")
    prompts++
}
file == "long-10.csv" && col("role") == "reason" {
    reasoning += col("decode") / col("tpot"); replies++
}
file == "synthetic-08.csv" && col("suite") == "copy" && col("status") != "prime" {
    copy += col("server_tps"); copies++
}
file == "sweep.csv" && col("prime") == "False" {
    b = col("build"); l = col("inp")
    rate[l,b] += col("decode") / col("tpot"); count[l,b]++
}
file == "vision-10.csv" {
    w = col("window"); l = col("input_tokens")
    vision[l,w] += col("decode_tokens") / col("server_tpot_sum_s"); samples[l,w]++
}
END {
    if (failed) exit 1
    if (prompts != 2 || turns != 10 || replies != 3 || copies != 8) fail("incomplete workload")
    printf "Harness: %d tokens, %.2f client decode, %.2f server decode, %.2f wall tok/s\n", output, 1000*output/ms, 1000000*server/us, output/elapsed
    printf "Long reasoning: %.2f tok/s (%d seeds)\nCopy: %.2f tok/s (%d replies)\n", reasoning/replies, replies, copy/copies, copies
    split("332 64000 97000 130000 193509 261056", lengths, " ")
    split("07d 08 09 10", builds, " "); split("A B B_after", windows, " ")
    for (i = 1; i <= 6; i++) {
        l = lengths[i]; printf "Text   %6d", l
        for (j = 1; j <= 4; j++) {
            b = builds[j]
            if (count[l,b] != 6) fail("missing text samples")
            printf "  %s %.2f", b, rate[l,b]/count[l,b]
        }
        printf "  07d to 10 %+.2f%%\n", 100*(rate[l,"10"]/rate[l,"07d"]-1)
        if (i > 2 && i < 6) continue
        printf "Vision %6d", l
        for (j = 1; j <= 3; j++) {
            w = windows[j]
            if (samples[l,w] != 6) fail("missing vision samples")
            printf "  %s %.2f", w, vision[l,w]/samples[l,w]
        }
        print ""
    }
}
