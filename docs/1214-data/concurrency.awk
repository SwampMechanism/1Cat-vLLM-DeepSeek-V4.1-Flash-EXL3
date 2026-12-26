# SPDX-License-Identifier: Apache-2.0
# LC_ALL=C awk -f concurrency.awk concurrency.csv
# Each input row is one physical wave. Never pool clocks from different waves.
BEGIN {
    FS=","; nr=split("stable18a t19a3 t19a3-repeat t20a1-lab t20a1",run," ")
    split("0 1 2 3 0 1 2 3 01 012 0123 3210 210 10 32 231 01 10 012 210 0123 3210",order," ")
    split("8 6 6 4",timed," "); split("0 20 30 32",compared," ")
}
function fail(msg) {
    print FILENAME ":" FNR ": " msg > "/dev/stderr"; failed=1; exit 1
}
# At most eight observations per median. Use portable awk, not asort().
function add(k,v, i) {
    i=++count[k]
    while (i>1 && sorted[k,i-1]>v) { sorted[k,i]=sorted[k,i-1]; i-- }
    sorted[k,i]=v
}
function med(k, n) {
    n=count[k]; if (!n) fail("missing sample")
    return (sorted[k,int((n+1)/2)]+sorted[k,int((n+2)/2)])/2
}
{ sub(/\r$/,"") }
NR==1 {
    if ($0!="run,task,wave,phase,clients,lanes,output_each,cached_each,shared_tokens,min_shared_tokens,shared_s,span_s,wall_s,ttft_ms,k5_rows,k6_rows,accepted,trim,solo_equal,reference_equal") fail("unexpected schema")
    next
}
{
    r=int((NR-2)/44)+1; w=(NR-2)%22; task=(int((NR-2)/22)%2 ? "reason" : "agent")
    phase=(w<4 ? "prime" : w<8 ? "warm" : w<16 ? "sync" : "offset")
    if (NF!=20 || r>nr || $1!=run[r] || $2!=task || $3!=w || $4!=phase || $6!="L" order[w+1]) fail("unexpected wave")
    for (i=3;i<=20;i++) {
        if (i==4 || i==6 || (i==19 && $5==1)) continue
        if (i>=11 && i<=14) { if ($i !~ /^[0-9]+[.][0-9]+$/) fail("invalid time") }
        else if ($i !~ /^[0-9]+$/) fail("invalid count")
    }
    c=$5; cap=(phase=="prime" ? 16 : task=="agent" ? 512 : 384)
    if (c!=length($6)-1 || $7!=cap || $8>4096 || (phase!="prime" && $8!=3968)) fail("shape or cache")
    if ($9>c*cap || $10<1 || $10*c>$9 || $11<=0 || $11>$12 || $12>$13 || $14<=0) fail("shared window")
    if ($15+$16==0 || $17>4*$15+5*$16 || $15+$16+$17-$18!=c*(cap-1)) fail("DSpark accounting")
    if ((c==1 && $19!="") || $19>c || $20>c) fail("parity count")
    # Only the two paired runs claim the initial t19a3 priming, outputs and work.
    sig=$8 ":" $15 ":" $16 ":" $17 ":" $18
    if ($1=="t19a3") reference[task,w]=sig
    if ($1~/^t20a1/ && ($20!=c || sig!=reference[task,w])) fail("unmatched paired run")
    if (phase=="prime") next
    if (phase=="warm") {
        for (i=15;i<=18;i++) solo[r,task,substr($6,2),i]=$i
    } else {
        if ($1!="stable18a") for (i=15;i<=18;i++) {
            expected=0
            for (j=2;j<=c+1;j++) expected+=solo[r,task,substr($6,j,1),i]
            if ($i!=expected) fail("work differs from sum of singles")
        }
        checked[r,c]+=c; exact[r,c]+=$19; ref[r]+=$20; ids[r]+=c*cap
    }
    if (phase=="offset") next
    g=r ":" c
    add(g,$9/$11); add(g "wall",c*cap/$13); add(g "min",$10/$11)
    add(g "first",$14+0); add(g "coverage",100*$11/$12); add(g task,$9/$11)
}
END {
    if (failed) exit 1
    if (NR!=1+44*nr) fail("incomplete matrix")
    print "Run            C  n   shared     each  slowest     wall  TTFT-ms   cover   vs-solo"
    for (r=1;r<=nr;r++) {
        for (c=1;c<=4;c++) {
            g=r ":" c
            if (count[g]!=timed[c] || checked[r,c]+0!=compared[c]) fail("missing samples")
            parity=(c==1 ? "-" : (exact[r,c]+0) "/" checked[r,c])
            printf "%-14s %d %2d %8.2f %8.2f %8.2f %8.2f %8.2f %6.1f%% %9s\n",run[r],c,count[g],med(g),med(g)/c,med(g "min"),med(g "wall"),med(g "first"),med(g "coverage"),parity
        }
        printf "  C4 shared: agent %.2f, reason %.2f; C2-C4 vs first t19a3: %d/82 (%d IDs checked)\n",med(g "agent"),med(g "reason"),ref[r],ids[r]
    }
    printf "t19a3 -> t20a1, C4: shared %+.2f%%, wall %+.2f%%\n",100*(med("5:4")/med("2:4")-1),100*(med("5:4wall")/med("2:4wall")-1)
}
