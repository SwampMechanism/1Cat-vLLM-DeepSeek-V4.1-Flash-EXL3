# SPDX-License-Identifier: Apache-2.0
# Print 1 synthetic request as JSON. No HTTP, file writes or model access.
# LC_ALL=C awk -v id=17 -f request.awk workloads-10b.csv
BEGIN {
    FS = ","
    if (id !~ /^[1-9][0-9]*$/) exit 1
    pad[64000]=214; pad[97000]=217; pad[130000]=220; pad[193509]=217; pad[261056]=206
}
NR == 1 {
    for (i=1; i<=NF; i++) col[$i]=i
    next
}
function row(i) {
    return sprintf("Row %05d: site %03d, rain %02d, wind %02d.\\n",i,(37*i+7)%997,(31*i+9)%97,(19*i+8)%89)
}
function rows(first,count,stamp,repeat,  i) {
    for (i=first; i<first+count; i++) {
        printf "%s",row(repeat ? first : i)
        if (stamp && i==237) printf "Reference stamp for this document: ORANGE-742.\\n"
    }
}
function padding(n) { printf "Padding:"; while (n-->0) printf " x" }
function user() { printf "{\"role\":\"user\",\"content\":\"" }
function ledger(series,count) {
    printf "Data sheet %s. The list below contains synthetic climate observations.\\n",series
    rows(0,count,1,0)
}
$(col["id"]) == id {
    suite=$(col["suite"]); item=$(col["item"]); n=$(col["input_tokens"])+0
    seed=$(col["seed"]); cap=$(col["output_tokens"]); prime=$(col["prime"])+0
    if (suite !~ /^(sweep|copy|long|marker|prefill)$/) exit 1
    printf "{\"model\":\"deepseek-v4.1-flash\",\"temperature\":1.0,\"top_p\":1.0,\"top_k\":64,\"seed\":%d,",seed
    printf "\"enable_thinking\":%s,\"max_tokens\":%d,", (suite=="long" || suite=="sweep") ? "true" : "false",cap
    printf "\"return_token_ids\":true,\"stream\":true,\"stream_options\":{\"include_usage\":true},"
    if (suite=="sweep") {
        printf "\"tool_choice\":\"auto\",\"parallel_tool_calls\":true,\"tools\":[{\"type\":\"function\",\"function\":{"
        printf "\"name\":\"climate_reading\",\"description\":\"Read a synthetic weather sample for one date.\","
        printf "\"parameters\":{\"type\":\"object\",\"properties\":{\"date\":{\"type\":\"string\"}},\"required\":[\"date\"]}}}],"
    }
    printf "\"messages\":["; user()
    if (suite=="sweep") {
        if (n!=332) {
            ledger("Archive-08",int((n-580)/17)); printf "End archive. "; padding(pad[n])
            printf "\\nAcknowledge receipt only.\"},{\"role\":\"assistant\",\"content\":\"Received.\"},"; user()
        }
        printf "Find the number of subsets of {1,...,48} of size 9 whose sum is divisible by 12. Derive a correct algorithm, justify it, and write Python code to cross-check it. Explain the arithmetic and several boundary cases."
    } else if (suite=="long") {
        ledger("Summit-97",int((n-150)/17)); padding(48)
        printf "\\nA data scientist uniformly samples 60 of these rows without replacement. Derive and implement a numerically stable algorithm to calculate the exact distribution of the sample median rainfall. Include the even sample convention, duplicates, time complexity, worked examples and a Python verification script."
    } else if (suite=="prefill") {
        printf "%s | synthetic weather register.\\n",item; rows(0,n==16421 ? 965 : 2829,0,0); printf "Acknowledge with OK."
    } else if (suite=="marker") {
        ledger("Aurora-73",965)
        printf "\\nWhat is the reference stamp? Start your answer with the stamp, then reproduce each of the first 60 rows, one per line, without abbreviations."
    } else {
        printf "Data sheet Borealis-T18. Each row is synthetic.\\n"; rows(0,2821,0,0); padding(64)
        printf "\\nBatch %d.\\n",id-1
        if (!prime) rows(42000,74,0,0)
        padding(prime ? 34 : 74)
        printf "\\nCopy the entire block below verbatim, including repeated lines. No markdown or commentary. Start with Row.\\nBEGIN\\n"
        rows(71000,prime ? 3 : 40,0,item=="B"); printf "END"
    }
    print "\"}]}"; found=1; exit
}
END { if (!found) { print "Select an id from workloads-10b.csv with -v id=N" > "/dev/stderr"; exit 1 } }
