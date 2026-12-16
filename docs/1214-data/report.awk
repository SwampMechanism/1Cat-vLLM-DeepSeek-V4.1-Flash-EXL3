# SPDX-License-Identifier: Apache-2.0
# LC_ALL=C awk -f report.awk workloads-10b.csv harness-10b.csv
# Request rates and the single continuous Harness session have different denominators.
BEGIN {
    FS=","; split("332 64000 97000 130000 193509 261056",len," ")
    split("230719 230715 230716 230717 230718 230720 230721",seed," ")
}
function fail(msg) {
    print FILENAME ":" FNR ": " msg > "/dev/stderr"; failed=1; exit 1
}
function get(key) {
    if (!(key in idx) || $(idx[key])=="") fail("missing " key)
    return $(idx[key])
}
function num(key, x) {
    x=get(key); if (x !~ /^[0-9]+([.][0-9]+)?$/) fail("not numeric: " key)
    return x+0
}
function show(group,want, n) {
    n=count[group]; if (n!=want) fail("wrong sample count: " group)
    printf "%-14s %2d  %8.2f  %8.2f  %8.3f  %8.3f",group,n,srv[group]/n,cli[group]/n,tt[group]/n,ct[group]/n
    if (proposals[group]) printf "  %6.2f%%  %5.3f  %6.2f  %.2f..%.2f",100*hits[group]/proposals[group],yield_sum[group]/n,cost[group]/n,lo[group],hi[group]
    print ""
}
{ sub(/\r$/,"") }
FNR==1 {
    for (key in idx) delete idx[key]
    for (i=1;i<=NF;i++) idx[$i]=i
    width=NF; harness=($1=="turn")
    if (!harness && $1!="id") fail("unexpected input file")
    next
}
{
    if (width!=NF || /"/) fail("expected flat CSV")
    input=num("input_tokens"); out=num("output_tokens"); q=out-1
    rounds=num("rounds"); p=num("proposed"); a=num("accepted")
    if (input!=num("cached")+num("fresh") || q<0 || a>p || num("delivered")>a ||
        rounds!=num("k5")+num("k6") || p!=4*num("k5")+5*num("k6")) fail("token/round accounting")
}
harness {
    turns++; tokens+=out; ms+=num("decode_ms"); us+=num("server_decode_us"); post+=q
    if (turns!=num("turn") || tokens!=num("session_tokens") || ms!=num("session_ms") ||
        num("server_tokens")!=q || num("elapsed_s")<=elapsed || !q || !rounds) fail("session counters")
    elapsed=num("elapsed_s"); capped+=(get("end")=="max-tokens")
    if (input>largest) largest=input
    if (!num("server_decode_us")) fail("missing server decode time")
    ha+=a; hp+=p
    next
}
{
    requests++; suite=get("suite"); prime=num("prime"); group=suite
    first=num("server_ttft_s"); arrival=num("client_ttft_s")
    span=num("server_decode_s"); stream=num("client_decode_s")
    if (requests!=num("id") || prime>1 || first<=0 || arrival<=0 || q!=num("decode") ||
        rounds+a-q!=num("trim") || rounds+num("delivered")!=q+(num("trim")>0)) fail("request counters")
    # ID 10 checks retrieval, not sustained copy throughput. Retain and validate its counters.
    if (suite=="marker") {
        if (requests!=10 || prime || input!=16464 || num("cached") || out!=640 ||
            !rounds || !span || !stream) fail("invalid marker check")
        markers++; next
    }
    if (suite=="sweep" || suite=="prefill") group=suite " " input
    if (suite=="sweep" && num("seed")!=seed[++position[group]]) fail("sweep seed order")
    if (prime) {
        if (count[group] || ++primes[group]!=1) fail("misplaced prime")
        warmups++; next
    }
    if (suite=="prefill") {
        if (num("cached") || q || rounds || span || stream) fail("not fresh input")
        rate=input/first; client=input/arrival
    } else {
        if (!q || !rounds || !span || !stream || !primes[group]) fail("invalid decode")
        rate=q/span; client=q/stream; proposals[group]+=p; hits[group]+=a
        yield_sum[group]+=q/rounds; cost[group]+=1000*span/rounds
        if (!count[group] || rate<lo[group]) lo[group]=rate
        if (!count[group] || rate>hi[group]) hi[group]=rate
    }
    count[group]++; tt[group]+=first; ct[group]+=arrival; srv[group]+=rate; cli[group]+=client
}
END {
    if (failed) exit 1
    if (requests!=62 || warmups!=8 || markers!=1 || turns!=10) fail("expected 62 requests including 8 primes and 1 marker check, plus 10 Harness turns")
    print "Workload        n    server    client    TTFT s    client   accept    t/rd   ms/rd  server range"
    show("prefill 16421",3); show("prefill 48109",3)
    for (i=1;i<=6;i++) show("sweep " len[i],6)
    show("long",3); show("copy",8)
    printf "Harness (no tools): %d tokens, %d capped, %d max input, %.2f%% accepted\n",tokens,capped,largest,100*ha/hp
    printf "Session: %.2f server, %.2f client, %.2f wall tok/s (%.3f s)\n",1e6*post/us,1e3*tokens/ms,tokens/elapsed,elapsed
}
