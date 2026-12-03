# Night of 2026-12-02: Quarry + openLLinuxM

Branch `night` (worktree ~/moe-engine-dev), 60+ commits on top of 99ca769 (the `lfm2moe` checkout the
service runs). Nothing deployed; quarry.service was never stopped.

## Measured (side instance, 3GB cap, small cache, so speed numbers are relative only)
- Draft acceptance 64% -> 90% (draft layer now sees KV for every position, not only its own drafts).
  Spec steps 67 vs 31 on the same reply; expert prediction 72% -> 77%; SSD read 78GB -> 67GB.
- Greedy output is now bit-identical: spec vs no-spec, draft fill on vs off, and run to run
  (prompt expert sums in double, decode sums in fixed routing order). tests/test_q35_spec.c checks it.
- Not measured: real tok/s with the 5.8GB cache. Needs the service stopped (see below).

## Later in the night
- Q4_KR for the Qwen/Mellum path: down experts (repacked as they load) and dense Q4_K in RAM
  (attn qkv/output, shared down: ~345MB/token). Kernel: 1.11x single, 1.21x for the 2-token verify.
  The repack itself was scalar (0.85 ms per expert, run on every SSD read); now vectorized, 0.057 ms,
  same bytes. That scalar cost is probably why Laguna measured KR experts slower.
- Prompt matmul for Q4_KR up to 48 tokens per expert uses the exact integer kernel (decode's numbers):
  real weights rel. error 1.98e-2 vs 2.15e-2, faster at small token counts.
- test_q35_spec still IDENTICAL. Greedy text vs QUARRY_NO_KR=1: same up to a near-tie.
- Cache policy study (QUARRY_ROUTE_TRACE + research/cache_sim35.py): LRU 86.2% hits at the 5.8GB size,
  ARC 86.1%, LFU 74.9%, oracle 93.8%. LRU stays.
- Server: CORS check also covers cancel/job answered mid-generation. Launcher port-change fix.
- Two-layers-ahead prefetch, opt-in (QUARRY_PF_AHEAD2=4): layer l predicts layer l+2's experts 59% right
  (l+1: 69%, no speculation). More lead time for SSD reads, more wasted reads: the A/B decides.
- Other archs (full read of lfm2/laguna/model/inkling): qwen3moe decode sums now in routing order
  (was SSD arrival order), shape checks instead of stack overflows, Inkling table sizing, Laguna KR
  experts on by default (the old slowdown came from the scalar repack), model.c answers the server
  during long prompts. Not done (no model here to test): Inkling batched prefill, LFM/Laguna
  prefill streaming like Qwen's, shared moe_common.c for ~450 duplicated lines.
- Compute profile per token (side run): delta-net projections ~31 ms, output head ~16 ms, attention
  ~10 ms, routed experts' math ~25 ms; all near memory bandwidth. The SSD is still the limit.

## Early morning (05:00-05:40)
- Full read of qwen35.c found a real spec/plain mismatch: past ~1024 context rows the 2-token verify's
  attention chunked differently from plain decoding (test at position 1101: old 2/2 tokens differ, now
  IDENTICAL; test_q35_spec covers it). Also: snapshots now keep the last hidden state (draft acceptance
  after a cache restore; old disk-cache files are re-read once), pf_moe uninitialized handle, moe2
  shared-expert guard, spec off for > 8 experts/token.
- Output head reads its 64 candidate rows in parallel; prompt attention stops re-allocating tens of MB
  per layer; residual adds parallel. Output identical to before.
- LFM2 prompts: cached experts used in place, misses streamed (SSD 20.6GB -> 5.3GB for a 1275-token
  prompt; 32.7s -> 27.5s with the kernel change below). Same generated text.
- kq_matmul unpacks each row pair once for all tokens: Q4_KR 1.1-1.3x, Q6_K 1.1-1.3x, bit-identical.

## Morning (05:40-06:30): rest of the full read
- Read the rest line by line (experts.c, quants.c, main.c, launch.c; two review agents, then fixes).
- Kernels: Q6_K prompt tile uses integer group scales: 1.1-1.2x, slightly more exact (LFM2.5 text
  changes at a near-tie). No overflow/lane bugs found in the other kernels.
- Expert cache: an expert could be handed out unpinned when no slot was free (could be overwritten
  while in use); a failed AIO drain could let a read land in a reused buffer; stale packed file check.
- Server:
  - Text like "<|im_start|>" inside a tool result (an agent reading main.c) became real turn markers.
    Now stays text in user/tool messages (tested: write_file call with that literal comes back intact).
  - The prefix cache deleted the system-prompt save after the first turn (every new chat re-read the
    tool list). Kept now.
  - A sleeping phone could hang a running reply (no send timeout on mid-generation requests).
  - Chat page Stop cancelled other clients' requests; terminal Esc cancelled everything.
  - JSON: over-read on truncated escapes, broken surrogates; tool args emitted raw only if valid JSON.
  - 400 for empty/oversized message lists, 411 for chunked bodies, no reply to a cut body,
    temperature null = default, tool_choice "none", finish_reason "length" when the context cut it,
    unique ids, "created" field, Laguna half-written calls not run.
- Chat page: markdown tables, rules, strikethrough; no bold/italic inside code spans.
- KV: Qwen's KV file reserves its disk blocks (the disk is 98% full: a sparse file could SIGBUS);
  LFM2/Laguna KV no longer committed up front.
- Launcher without systemd: all quarry.env settings passed; restart waits for the old process.
- Tested PF_INFLIGHT 1/3/4 and 3 io threads on a side instance: default (2) is best or equal.
- GGUF reader hardened (fuzzed 32 corrupt headers: no crash). GPU tier checks its setup (compile-only).
- Chat page: focus ring on the switch, closed panels out of Tab order, touch delete button,
  reduced motion, faint text contrast. Makefile keeps -march/-fopenmp with an env CFLAGS.
  Installer: one install/update at a time.
- Output head study (300 real hidden states): the 4-bit pass never misses a top-20 token; a 2-bit pass
  would miss 0.2-12% of top-20 entries and is only ~10% faster (the pass is compute-bound, ~14 ms).
  Not changed.

## Tried and rejected
- Q3_K "KR" repack (one scale vector per block): bit-exact enough, but 0.97x-1.04x speed. Not worth a
  format change. Prototype: scratchpad only.
- Short prompts token by token (QUARRY_PF_MIN_TOKENS=24, commit f19c74d): with a 0.8GB cache it was
  slower (7.5s vs 5.6s for a ~20-token prompt). The reason for it (singles hit the big cache) only holds
  with the real cache, so the A/B decides; set QUARRY_PF_MIN_TOKENS=0 to turn it off.

## Fixed (main ones)
- Security: any website could prompt the local server and read the last chat reply (CORS `*`), also
  through the requests answered mid-generation. Now browsers only from localhost or the page's own host;
  QUARRY_CORS=* restores the old way. Non-browser clients unaffected.
- Tool calls: `</parameter>` inside a value, calls cut by the length limit, text lost when no call parsed.
- Several leading system messages were dropped after the first.
- Expert cache: failed request() and partial io_submit could hang; GGUF reader bounds checks.
- Image prompts could reuse snapshots of other tokens.
- top_k / min_p sampling; max_tokens null; socket timeouts; prompt cache saved after the reply is sent.
- Launcher: 15-minute spinner on a dead server; port change skipped the restart; `quarry rm` prefix match.
- Chat page: real error messages, keyboard use, labels, phone keyboard height, fewer redraws.
- Installer: build log on failure.
- openLLinuxM (committed + installed): compaction keeps the prefix cache, cancelled tool calls get a
  result, read_file windows, forgiving edit_file, approval for writes outside the project, log rotation.

## Morning steps
1. When nothing is using Quarry: `~/moe-engine-dev/research/ab_bench.sh /home/tom/moe-engine/quarry/build/quarry ~/moe-engine-dev/quarry/build/quarry`
   (stops the service, runs old, new, new without KR, new with QUARRY_PF_AHEAD2=4; ~15 min; restarts it).
   Note: LFM2.5 and Qwen greedy text can differ from the old build at near-ties (more exact kernels).
   If ahead2 wins, add QUARRY_PF_AHEAD2=4 to ~/.config/quarry/quarry.env.
2. If NEW is not slower: `cd ~/moe-engine && git merge night && cd quarry && make -j2`, then restart the service.

## Next candidates (not done)
- Output head (~15-19ms/token of Q6_K reads), fewer OMP regions per layer, exact kq_matmul in qwen35
  prefill, QUARRY_PF_INFLIGHT=1: all need the real-cache benchmark to judge.
