# SPDX-License-Identifier: Apache-2.0
# Print one synthetic JSON request body without a trailing newline.
# LC_ALL=C awk -v task=agent -v lane=0 -v prime=0 -f concurrency-request.awk
BEGIN {
    if (ARGC!=1 || task !~ /^(agent|reason)$/ || lane !~ /^[0-3]$/ || prime !~ /^[01]$/) exit 1
    agent = (task=="agent")
    seed = (agent ? 230715 : 231125) + lane + 100*prime
    cap = prime ? 16 : (agent ? 512 : 384)
    pad = agent ? 85 : 138  # Calibrated for 4096 input tokens on all four lanes.

    printf "{\"model\":\"deepseek-v4.1-flash\",\"messages\":[{\"role\":\"user\",\"content\":\""
    printf "Data sheet Summit-%d. Synthetic climate observations.\\n",31+lane
    for (i=0; i<int((4096-224)/17); i++)
        printf "Row %05d: site %03d, rain %02d, wind %02d.\\n",i,(37*i+7)%997,(31*i+9)%97,(19*i+8)%89
    printf "End archive. Padding:"
    for (i=0; i<pad; i++) printf " x"
    printf "\\n"
    if (agent) {
        printf "We need a Python importer. Identify one validation risk."
        printf "\"},{\"role\":\"assistant\",\"content\":\"Duplicate row IDs can double-count rainfall."
        printf "\"},{\"role\":\"user\",\"content\":\"Review note: rows may arrive out of order. Identical retries are allowed."
        printf "\"},{\"role\":\"assistant\",\"content\":\"I will distinguish an identical retry from a conflicting duplicate."
        printf "\"},{\"role\":\"user\",\"content\":\"Implement a streaming parser and per-site rainfall summary for this format. "
        printf "Handle malformed rows and conflicts. Include a design rationale, complexity analysis, "
        printf "unit tests, worked examples, and a review checklist. Write the code here; do not run it."
    } else {
        printf "Ignore the archive. Find the number of subsets of {1,...,48} of size 9 whose sum is divisible by 12. "
        printf "Derive a correct algorithm, justify it, and write Python code to cross-check it. "
        printf "Explain the arithmetic and several boundary cases."
    }
    printf "\"}],\"enable_thinking\":true,\"temperature\":1.0,\"top_p\":1.0,\"top_k\":64,"
    printf "\"seed\":%d,\"max_tokens\":%d,",seed,cap
    printf "\"return_token_ids\":true,\"stream\":true,\"stream_options\":{\"include_usage\":true}}"
}
