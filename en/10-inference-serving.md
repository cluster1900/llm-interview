# Inference Optimization and Serving

[← Back to contents](../README.md)

## SERVE-001. Two 7B replicas are packed onto one H100 with MPS, and each batch=4 decode is more than twice as slow as when the card is exclusive. How do you use L2 hit rate, HBM row-buffer conflicts, and context switches to prove cache thrashing rather than insufficient compute, and should you bind SM quotas, stagger launches, or split onto two cards?

**Answer:** First rule out “two workloads filled the Tensor Cores”: if SM throughput is only half of exclusive, yet the two weight working sets dwarf on-chip cache, this is thrashing. Compare against an exclusive baseline: L2 hit rate roughly halves, HBM row-open / conflict counts double, and MPS client context switches line up with decode steps. All three moving together closes the case. If binding SM quota or staggering step phase can recover L2, start with soft isolation; if two 7B weight streams are doomed to collide every step and hit rate never comes back, split to two cards.

**Deep dive:** MPS lets two CUDA contexts share one card’s SMs and memory hierarchy. A 7B-class decode step all but sweeps that replica’s weights: one FP16 copy is about 14 GB, while public H100 specs put L2 at about 50 MB — enough for the current layer’s tiles, not the whole net. When two disjoint weight address streams interleave, the tile A just installed in L2 is evicted by B’s next layer, and A’s next read of the same layer falls back to HBM. Evidence: (1) L2 hit rate drops from exclusive “per-layer locality” to near one-miss-per-access; (2) HBM row buffers: two sequential streams on different rows / banks raise row-open and precharge counts, so useful bandwidth per replica stays below a linear “twice exclusive traffic” expectation — the bandwidth counter can look busy while bytes/s each replica actually uses do not; (3) context switches: if both clients launch decode on the same cadence, MPS flips at kernel boundaries and instruction cache / TLB jitter with them, producing step-interval spikes that track switch counts. The counter-proof for “not enough compute” is: pause one replica and the other returns to near-exclusive step time without SM occupancy suddenly saturating. Bind SM quota (for example 40–50% each) so they stop fighting the same cache at the same instant — useful when load is asymmetric. Stagger scheduling so decode steps are not aligned — useful when neither QPS is high. If both weights must be swept every step and L2 stays near-random after quotas, soft isolation only turns jitter into a stable “each is twice as slow”; then split cards so each stream recovers single-stream locality instead of stuffing a ~28 GB working set into 50 MB of L2. Boundary: two processes that replicate the same weights still contend for L2. A single process with two logical services on one read-only weight mapping thrashes less; this question is two independent replicas — do not conflate the two.

**Follow-ups:** L2 hit rate dropped but useful HBM bandwidth did not drop in proportion — which miss class is still missing (TLB, I-cache, barriers); after a half-step stagger, row conflicts fall but tail latency rises — what does that mean; MIG into two instances versus MPS quotas — how do they differ on L2 partitioning and fault isolation.

**Extended questions:**
- How do “pause one replica → the other snaps back” and “sum of the two step times versus exclusive step time” separate cache thrashing from launch overhead?
- If the two layer loops are deliberately 180° out of phase, how much L2 hit rate can you recover, estimated from a current-layer working set of a few MB?
- Daytime needs one 7B and night spins a second for eval — how does the MPS sharing policy differ from keeping both replicas resident all day?

**Reasoning:** The goal is to explain why two batch=4 decodes are more than twice as slow as exclusive. The constraint is that one card’s L2 is far smaller than two 7B weight streams, and decode walks a new layer every step. L2 / row-buffer / switch counters against an exclusive baseline prove thrashing; whether quota or phase shift can restore hits decides soft isolation versus two cards.

## SERVE-002. If you move 70B pretraining from a GPU cluster onto a TPU Pod, which layers feed the systolic array, and which code shapes fail at compile time?

**Answer:** Dense, statically shaped GEMMs — QKV projections, MLPs, output linears — feed the systolic array at high efficiency. Dynamic control flow, per-step ragged lengths, and kernels tied to GPU shared-memory tiling fail in the XLA compile, or get demoted onto the vector unit and crawl. The migration only pays if you close the graph to fixed shapes and express parallelism with collectives, instead of replaying the GPU habit of launching a new kernel string every step.

**Deep dive:** A TPU's heart is the systolic array inside the matrix unit: weights are preloaded onto a grid of MAC cells, activations wave across rows and columns, and partial sums hand off to neighbors so each MMA does not write back to HBM. That matches training steps whose `[M,K]×[K,N]` tiles are large enough; 70B dense linears can approach array peak. Softmax, RMSNorm, and nonlinearities sit on the side vector / scalar units — second-class, and large or irregular work stalls the array. The software path is framework graph → XLA → a static executable. If sequence length, batch, or expert routing changes every step, you pad into already-compiled buckets or you recompile; cold compiles can take minutes. Host–device sync, step-by-step Python debugging, and hand-tiled GPU kernels have no counterpart. Many chips join a Pod over a fast interconnect; data and model parallel must bind AllReduce / AllGather to that topology at compile time. Versus a GPU: the TPU is “the compiler is the scheduler”; the GPU is “launch another bundle of kernels at runtime.” Batch-1 decode GEMV is equally unfriendly to the array, so a common split is pretrain on TPU and decode online back on GPU.

**Follow-ups:** Why ragged batches have to be bucketed by length; which dimension you shard when the array meets sparse expert routing; what overflow problem BF16 mainly fixes relative to FP16 on TPU.

**Extended questions:**
- If 30% of steps are decode-style generation eval, what drags the TPU training loop?
- What does a host-side shape check on every step do to the device pipeline?
- For the same AllReduce, where does a Pod link bottleneck versus a multi-node GPU network?

**Reasoning:** Filter ops by “can this become a static, dense, large-tile array compute?” Forward/backward that can, benefit; anything that needs dynamic shapes or custom kernels must be rewritten into a compilable fixed graph or the move costs more than the FLOP you gain.

## SERVE-003. A ticket only says "the model is slow"; the request is 6,000 input tokens and 40 output tokens. Do you profile prefill or decode first, and which user-visible metric does each phase own?

**Answer:** Profile prefill first. With 6,000 in and 40 out, almost all GEMM work is the one-shot pass that consumes the prompt, writes input KV, and emits the first token; decode is only about 40 steps. Prefill (plus queueing and tokenization) owns TTFT — how long until the first character. Decode owns TPOT / inter-token latency and time-to-finish — whether the rest of the reply stutters. Until “slow” is split this way, swapping engines or adding GPUs is guessing.

**Deep dive:** Prefill takes shape `[B, S, D]` with S≈6000; attention scores grow roughly with S² and the FFN with S·D²; one forward covers the whole prompt and usually produces the first output token. Each decode step has q_len=1, reads cached K/V of length S+t plus all weights, and appends one token. Wall-clock figures are illustrative: if prefill is thousands to tens of thousands of tokens/s and single-request decode is tens to hundreds of tokens/s, a 6,000-token prefill often already dominates 40 decode steps. Long-in / short-out (RAG, classify, extract) is prefill-heavy; short-in / long-out (code, long prose) is decode-heavy. Optimizations split the same way: prefill cares about chunking, prefix cache, and compute utilization; decode cares about continuous batching, KV quantization, and speculative decoding. An end-to-end average hides “2s to first byte, then smooth” and the opposite.

**Follow-ups:** For the same 6000/40, how does a 20k prompt inserted into the continuous batch drag your 40 decode steps; how much of TTFT is queueing rather than prefill compute; which slice of wall time speculative decoding actually changes.

**Extended questions:**
- How does the profiling order flip for 200 in and 2,000 out?
- On a streaming API, when the user says “slow,” do you look at time-to-first-token or time-to-token-100?
- How do you cut one request’s wall time into queueing, tokenize, prefill, and step-by-step decode on a trace?

**Reasoning:** Use the input/output length ratio to locate the work, then map the complaint onto TTFT or TPOT. Verify with a split trace, not total latency alone.

## SERVE-004. After the continuous-batch cap rises to 64, live traffic mixes greedy JSON constraints, temperature-0.9 chat, and translation with logit bias, and only about a dozen sequences actually fuse into the same GEMM each step. How do you split kernel groups by sampling / constraint compatibility, and decide whether to run several pipelines, unify sampling plus post-process, or admit that “64” is a memory cap rather than a compute cap?

**Answer:** 64 is a KV / page-slot cap, not a promise of one fat matrix every step. Greedy plus a vocab mask, high-temperature multinomial, and biased translation have different control flow and extra tensors feeding the sample kernel. If the scheduler insists on compatibility, the sequences that can share one GEMM+sample are often a subset. Draw the compatibility matrix: presence of a mask, whether temperature is 0, whether a nonzero logit bias exists, whether the FSM must return to the host. One kernel group per cell that can share those. Then choose: split groups into pipelines (smaller GEMMs, simple isolation); unify `logits + bias`, apply mask, sample at T as one kernel so differences become data not branches; or accept that the useful compute batch is about a dozen and 64 only packs HBM — do not expect tokens/s to scale with slot count.

**Deep dive:** The forward GEMM mostly does not care how you sample later — same model, same dtype, lengths in the same bucket, and 64 sequences can theoretically form one fat matrix. The split is after GEMM: the constrained group must apply a stepwise mask before sampling, sometimes pulling logits to the host; chat scales by temperature and draws multinomial (maybe top-p); translation adds a vocab-sized bias before softmax. If the implementation is “one sample path, one graph / one host loop,” the scheduler pulls only the compatible dozen in a step and leaves the rest for the next iteration: the dashboard shows in-flight=64 and effective GEMM batch≈12. Group by extra tensors and control flow, not by product name: temperature-0 chat with no bias can join greedy JSON if JSON’s mask is all-ones on chat; biased translation can join a unified kernel if bias is a dense vector add on logits. Unify then post-process: the device always runs `logits ← logits + bias; logits ← logits + mask_penalty; sample(T)`, and post-process only does checks that do not change the next token (for example a JSON bracket audit). Real constraints cannot be post-process only — an illegal token would already be in KV. So a unified kernel fits only differences you can tensorize (mask / bias / T). The group whose FSM must return to the host should be its own pipeline so 64 sequences do not eat a D2H every step. Multiple pipelines make each GEMM thinner and occupancy drop, but stepwise taxes stop cross-contaminating. Admitting 64 is a memory cap: watch “sequences that actually joined this step’s GEMM” versus “occupied slots.” If that gap is stable, reduce incompatible paths (tensorize masks that do not need the host) instead of raising max_num_seqs again. Boundary: this is not “static wait-for-N versus iteration enqueue” — that is the admission model. Even with iteration-level batching, incompatible sampling still shatters a step.

**Follow-ups:** In the matrix, can “T=0.9 with an empty mask” share a sample kernel with “T=0.9 with a sparse JSON mask,” and how do you measure warp divergence; may three pipelines still share one chunked prefill; effective GEMM batch sits at 12 — what do you ask before adding a fourth logit processor.

**Extended questions:**
- Build a compatibility table (greedy, T=0.9, logit bias, host FSM) and mark which cells tensorize together and which must be separate pipelines.
- After max_num_seqs=64, KV occupancy grows linearly but GEMM shape does not — which two missing fields make you misread that as “plenty of compute”?
- If the unified kernel also multiplies an all-ones mask as a dense `[B, vocab]`, at vocab 128k can that extra bandwidth turn sampling from “negligible” into a new per-step tax?

**Reasoning:** The goal is to explain “64 slots but only about a dozen sequences in the same GEMM.” The constraint is that sampling and constraint extra tensors and control flow do not match. Split kernel groups by compatibility, then compare separate pipelines, a tensorized unified kernel, and accepting compute batch < memory batch, using effective GEMM width — not the slot cap — as the decision variable.

## SERVE-005. A support bot needs 200 tokens/s on a single stream with jitter under 5%. Do you bet on an SRAM LPU or an HBM GPU, and which roof blocks the other?

**Answer:** For single-stream tokens/s plus hard real-time jitter, bet on an SRAM-style LPU: weights live on-chip, decode no longer pays an HBM trip every step, and the compiler statically places instructions and chip-to-chip moves, so latency is predictable. An HBM GPU at batch 1 is capped by a few TB/s of off-chip bandwidth; a 70B-class weight file is tens of GB per step, so even the math struggles to hold 200 tokens/s, and queues plus cache misses add jitter. If the goal flips to high-concurrency aggregate throughput rather than a single-stream ceiling, GPU batching is the better buy.

**Deep dive:** Decode's roof is “weight bytes you must touch per token ÷ available bandwidth.” On HBM, take 70B × 1 byte (FP8) ≈ 70 GB over ~3 TB/s: the ceiling is a few tens of tokens/s, and kernel efficiency plus KV reads push a single stream well short of 200. An LPU parks weights in on-chip SRAM, whose bandwidth is typically an order of magnitude above HBM and whose latency is much lower, so intensity is no longer stuck on the off-chip wall. The cost is capacity: a single chip's SRAM is usually tens to a few hundred MB, so 70B fans out across many chips that also move activations on a compile-time beat; chip count scales roughly with “weight bytes / useful SRAM per chip.” Deterministic issue has no dynamic cache misses and no runtime preemption, so jitter can sit at a few percent; it also means you cannot freely change batch at run time, flexible queue jump-ins are hard, and training's backward pass plus optimizer state do not match this serve-only design. For high-concurrency offline summarization, a GPU reads weights once for tens of streams and often wins on tokens/s per unit of silicon. Pick from the SLA: hard real-time single stream → LPU; elastic throughput → GPU.

**Follow-ups:** How many chips a 70B needs from SRAM capacity, and what that does to failure rate; how a static schedule avoids idling on variable-length outputs; whether speculative decoding is still worth doing on an LPU.

**Extended questions:**
- If the same hardware must train and serve, why does an LPU almost never make the shortlist?
- If you quantize a GPU model to INT4 and raise batch to 32, what happens to single-stream latency versus cluster throughput?
- After the compile-time communication topology is frozen, how painful is a hot update of a low-rank adapter?

**Reasoning:** Back out the bytes-per-token budget that 200 tokens/s allows; HBM cannot fund it and on-chip SRAM can. Then price multi-chip partitioning and static scheduling against jitter, flexibility, and training, which puts interactive hard-real-time on the LPU and throughput jobs on the GPU.

## SERVE-006. You must colocate high-QPS 13B support chat and occasional 70B deep answers. How do you mix A100 80GB, H100, and L40S instead of buying a single SKU?

**Answer:** High-QPS 13B wants card count, memory bandwidth, and tokens/s per dollar, so a 48 GB-class inference card such as an L40S is usually the better fit. Occasional 70B wants per-node memory and intra-node interconnect, so A100 80GB or H100 can hold the weights at a small tensor-parallel degree and keep step latency down. A mix is cheaper than an all-flagship fleet, provided routing splits the two flows so 70B KV cannot evict the 13B concurrency pool.

**Deep dive:** Size “does it fit” before “how fast.” 13B BF16 weights are about 26 GB; one ~48 GB inference card still has room for tens of 4K sessions. Those cards earn their keep on purchase cost and serve density, not training peak FLOP. 70B BF16 weights are about 140 GB, so one 80 GB card is not enough and you need at least TP=2. A100 80GB and H100 both expose 80 GB of HBM, but using published figures as an illustration, H100 SXM HBM3 is about 3.35 TB/s versus about 2.0 TB/s of A100 SXM HBM2e, which shows up on batch-1 decode and even more on long prefill Tensor Core work. If 70B runs FP8, weights drop to about 70 GB and H100 FP8 MMA can fill prefill; A100 usually stays on an INT8/FP16 path. Interconnect is a hard filter: TP=2/4 for 70B wants in-node high-speed links. On PCIe-only cards the per-step AllReduce can erase the compute you just saved. Confirm the target precision and parallel degree actually exist in the driver and compiler. Score SKUs on tokens/s per dollar plus KV bytes per in-flight session, not peak TFLOP alone.

**Follow-ups:** If you only have an H100 quota, how do you stop the large model from starving the small one; can 70B INT4 even run on one L40S, and what quality gate do you set; how do multi-node tensor parallel and single-node multi-GPU differ as failure domains.

**Extended questions:**
- If inference must stay on-prem, which extra interconnect and isolation constraints enter the SKU choice?
- Both cards have 80 GB — why does training care more about BF16/FP8 compute and fast links, while serving looks at bandwidth and total memory first?
- What tail-latency risk do you take if seasonal 13B load is soaked up with preemptible cheaper cards?

**Reasoning:** Split the workload into “small model, high QPS” and “large model, low QPS,” pick cards from the capacity formula and the bandwidth roof, drop any SKU whose links cannot carry TP, and keep the two pools from stealing each other's HBM via routing.

## SERVE-007. Your hand-written RMSNorm CUDA kernel is 3× slower than the library. In what order do you inspect occupancy, coalescing, and warp divergence?

**Answer:** Treat RMSNorm as a bandwidth wall: it reduces a hidden vector and rescales it, so intensity is low and a 3× gap usually means you are not filling HBM or you added extra round-trips. Inspect in order: whether the warp issues vectorized, coalesced loads on contiguous addresses; whether the reduction finishes in registers / shared memory; whether occupancy is too low to hide memory latency; and whether per-token branches diverge the warp. Library kernels typically bind those details to 16-byte loads.

**Deep dive:** After `<<<grid, block>>>` on the host, each thread claims work with `blockIdx/threadIdx`. For `[B, T, H]`, a sane map is one warp or one block per length-H vector: vectorized loads to accumulate squares, a tree reduction via warp shuffle or shared memory to get σ, then a second pass writing `x * rsqrt(σ²+ε)`. Typical slow paths: (1) strided row access that will not coalesce, so effective bandwidth is a fraction of peak; (2) every thread scanning the whole vector with no `__shfl_down_sync`, exploding instruction count; (3) a tiny block or too many registers per thread, so too few active warps and HBM latency shows (occupancy e.g. under 20%); (4) lots of `if (tid < len)` on padding, so some lanes work and some wait inside one warp; (5) splitting Norm, residual add, and SiLU into three kernels and paying three HBM trips instead of two. When T is small, launch overhead itself is visible. Read DRAM throughput, scoreboard stalls, and achieved occupancy — not just “the launch succeeded.”

**Follow-ups:** Why intra-warp branches hurt throughput more than inter-warp ones; which HBM trip shared-memory tiling removes in a GEMM; when you should let a compiler emit the kernel instead of keeping a hand-written one.

**Extended questions:**
- An elementwise SiLU kernel is almost always bandwidth-bound; does adding Tensor Cores inside it help?
- If you fuse RMSNorm with the residual add, how do four memory passes become two?
- Under dynamic sequence lengths, how do you avoid padding-induced warp divergence without giving up coalescing?

**Reasoning:** RMSNorm's bytes-to-FLOP ratio says it should fill bandwidth; walk the chain “coalesced addresses → on-chip reduction → enough warps to hide latency → lockstep branches → no extra kernel trips” until the 3× shows up.

## SERVE-008. One 80 GB GPU must serve 70B support chat at 16 concurrent 4K-context sessions. How do you prove OOM or not with the weight / KV / activation ledger?

**Answer:** Split memory into weights, KV cache, activations, and runtime slack — skip any line and you cannot sign off. BF16 weights are about 140 GB, already over 80 GB, so the answer is no. Only after weights drop to about 8-bit (~70 GB) or 4-bit (~35–40 GB) do you even ask whether KV still fits. Sixteen 4K sessions on a typical 70B GQA layout cost about 20 GB of KV: INT4 weights fit on one card, FP8 weights are tight, BF16 needs more than one GPU.

**Deep dive:** Weights ≈ parameter count × bytes/parameter. 70B×2 B ≈ 140 GB; ×1 B ≈ 70 GB; ×0.5 B ≈ 35 GB, plus scales and the embedding table, so budget INT4 at 35–40 GB. KV per token ≈ 2 × layers × KV heads × head dim × bytes. A common 70B GQA layout (for example 80 layers, 8 KV heads, head dim 128, FP16) is 2×80×8×128×2 ≈ 320 KiB/token ≈ 0.31 MB/token. 16 × 4096 × 0.31 MB ≈ 20 GB. Full 64-head attention is about 8× that, ~160 GB for the same concurrency — impossible on one card. Serve-time activations usually keep the current layer only; decode looks like `[16, 1, 8192]` (hundreds of KB), and a full 4K prefill is about 1 GB per layer, still far below training's full-graph activations. Reserve 5–10 GB for context, allocator fragmentation, and scratch. Close the books: INT4 40 + KV 20 + slack 10 ≈ 70 GB, so an 80 GB card runs, with a separate quality gate; FP8 70 + KV 20 already overflows unless KV also drops to FP8 (~10 GB) and max length is capped; BF16 needs tensor parallel ≥ 2. Plan against “target concurrency × max context.” Averages estimate cost; peaks decide OOM.

**Follow-ups:** Which line blows first when context goes from 4K to 32K; at TP=2, is KV sharded too and along which axis; can activations briefly exceed decode during a large-chunk prefill.

**Extended questions:**
- Two of the 16 sessions suddenly fill a 128K window — can paged allocation save this card?
- 8-bit KV versus 4-bit weights: which quality failures does each one cause?
- Why can the same 70B fail to train at batch=1 on 80 GB, while serving is “only” short on KV?

**Reasoning:** First ask whether weights already exceed 80 GB at the chosen precision; then multiply the GQA per-token KV formula by concurrency and length; add activation and fragmentation slack. All three lines in budget means one card is viable; otherwise name the precision to drop or the parallel degree to add.

## SERVE-009. A GPU is advertised at about 300 TFLOPS and 1 TB/s HBM (illustrative). For decode of a 13B bf16 model at batch=1, are you still bandwidth-bound? Show the arithmetic-intensity account.

**Answer:** Still bandwidth-bound. Each decode step is a matrix–vector multiply of the weights with one token’s activations: you nearly scan the whole weight tensor while FLOPs barely grow with sequence length (KV reads are extra). Arithmetic intensity ≈ useful FLOPs / bytes read from HBM. bf16 is 2 bytes per parameter and about 2 multiply-adds per parameter per token, so intensity is about 1 FLOP/byte — far below this card’s ridge point 300e12 / 1e12 ≈ 300 FLOP/byte. The roofline therefore sits on the bandwidth side: the speed cap is roughly weight bytes / bandwidth, not peak TFLOPS.

**Deep dive:** 13B bf16 weights are about 26 GB. Ideally one decode step streams the weights once, so a cap is about 26e9 / 1e12 ≈ 26 ms/token, ~40 token/s, before KV, fragmentation, and kernel launch. Saturating 300 TFLOPS on ~2×13e9 ≈ 2.6e10 FLOPs would take ~0.09 ms — two orders of magnitude less — so compute waits on HBM. Prefill is different: weights are read once and GEMMed with S tokens, so intensity scales about with S; at a few hundred to a thousand tokens you often cross 300 FLOP/byte and become compute-bound. Decode at batch=B shares one weight read across B requests and multiplies intensity by about B; B must reach the hundreds to near this card’s ridge, and interactive latency usually breaks first. Quantization cuts bytes per parameter from 2 to 1 or 0.5 and speeds decode at the same bandwidth; once prefill is already compute-bound, the speedup is less linear. Long context adds a KV read each step: layers × H_kv × Dh × current length × 2 (K and V) × width; at tens of thousands of tokens KV traffic can match the weights, and the bottleneck shifts from reading weights to reading KV — the reason for GQA and KV quantization.

**Follow-ups:** How large must batch be before decode on this card flips from bandwidth-bound to compute-bound; how does the roofline move after 4-bit weights; at 32k context do you still estimate TPOT from weight bandwidth.

**Extended questions:**
- On the same card, does prefill at S=4096, batch=1 cross 300 FLOP/byte?
- Why does adding GPUs that add FLOPs but not bandwidth barely help batch=1 decode?
- When speculative decoding verifies several tokens at once, which intensity term did you raise?

**Reasoning:** Compute the hardware ridge (FLOP/byte), then decode intensity (~2 FLOPs per parameter-byte). Far below the ridge means bandwidth-bound; cross-check with weight bytes / bandwidth as a token/s cap.

## SERVE-010. Why is the roof that binds prefill so often not the same one that binds decode?
**Answer:** Prefill processes input tokens together and is often more compute-bound; decode generates a few tokens per step and is often limited by weight and KV read bandwidth. Long context, large batches, or different hardware can change the bottleneck.
**Deep dive:** Profile the stages separately; do not treat "prefill is always compute-bound" as a law.
**Follow-ups:** Why can a larger batch improve throughput but hurt latency? Higher parallelism can amortize some overhead, but it increases per-step work, resource contention, or queueing time.
**Extended questions:**
- How do you use compute utilization, memory bandwidth, and kernel time to identify the actual prefill and decode bottlenecks?
- Why do long-context decode and short-context decode have different memory-access costs?
**Reasoning:** Adjust scheduling from utilization and latency breakdowns, rather than applying the same optimization to every stage.

## SERVE-011. If a serving benchmark only publishes tokens/s, what user-visible failure does omitting goodput hide?
**Answer:** Goodput counts only useful work that meets the agreed quality and latency SLOs; a large number of queued or timed-out requests can make aggregate throughput look good while failing user experience.
**Deep dive:** Make clear whether the unit of measure is the request or the token, and report load, failure rate, and TTFT and ITL quantiles.
**Follow-ups:** What queuing problems does closed-loop sending hide? The client waits for a response before sending a new request, so arrival rate falls when the system slows, which can understate the queuing that independent real traffic would cause.
**Extended questions:**
- If two configurations have the same tokens/s but different timeout rates, how do you define and compare request-level goodput?
- Why is reporting SLOs stratified by input length and output length more interpretable than a single overall quantile?
**Reasoning:** Increase load according to a realistic arrival process, and find the capacity that meets the SLO rather than a single peak throughput.

## SERVE-012. One 80GB GPU runs a 13B base and must host 48 tenant LoRAs (ranks 8–64) at about 80 in-flight. Adapters cannot all stay resident. What do paging, rank-grouped batching, and merging into the base each fix, and when does any of them blow TTFT?

**Answer:** Keep one copy of the base; page each tenant’s low-rank delta into a small HBM cache and leave cold adapters on host or local disk. Paging removes “all 48 resident.” Grouping isomorphic requests by rank or attach set removes tiny-kernel fragmentation. Merging into the base is only for a **hot tenant that owns the card**—you can materialize one W′ at a time, not 48. TTFT usually breaks when tenants are uniform, the head is not pinned, and almost every request waits on an adapter H2D before prefill.

**Deep dive:** A 13B bf16 base is about 26GB; KV and runtime take tens of GB more, so the resident budget for adapters is often only a few GB. Illustrative (measure your attach set; not a card spec): q/v-only, hidden width ~5k, ~40 layers, rank 8 is often around a dozen MB; rank 64 on q/k/v/o plus gated FFN can be hundreds of MB, and 48 fully resident copies then fight KV. Page with LRU or QPS-weighted pins: keep the head-N tenants in HBM, H2D on miss. The missing adapter must be in place **before prefill**, or TTFT pays a host-to-device copy (illustrative: tens of MB is milliseconds to low tens of ms, worse once queued). In a continuous batch the LoRA path is a second `(xA)B` after the base GEMM. Mixed ranks in one step need padding to that step’s max r, or rank buckets each running a smaller kernel—too many buckets thin the effective batch, occupancy drops, TPOT rises. Merge `W′=W+(α/r)BA` and decode is one dense GEMM: fastest on a single-tenant replica. On a shared card, 48 merged W′ copies OOM immediately, and rewriting 26GB on every tenant switch is worse than paging. Do not conflate this with training-time weighted merges of several LoRAs: that emits one new checkpoint; this serves many live, non-interfering deltas. Boundary: adapters whose base checksum or insert set disagrees must not share a process; mixed ranks can zero-pad into one kernel if you account for the wasted columns.

**Follow-ups:** If tenant QPS is almost uniform, does pinning the head 8 still help, or do you sticky-session replicas versus living with misses; 12 ranks inside one 80-way step—bucket by rank or pad everyone to 64; a tenant hot-swaps a 200MB adapter, do in-flight decodes keep the old delta.

**Extended questions:**
- Write the HBM formula “base + pinned N + KV” and mark which term blows first as N goes 8 → 48.
- Why is “merge 48 W′ copies at start” a different failure domain from “one base plus paged deltas”?
- Adapter cache hit rate is 99% but TTFT is still bad—which other miss (compiled graph, rank buckets, KV) do you profile?

**Reasoning:** The goal is 48 tenants on one GPU at ~80 in-flight without losing TTFT. The constraint is a single base, adapter bytes that grow with rank and attach points, and no 26GB clone per tenant. Page residency, batch by rank, merge only on a dedicated hot replica. Accept on adapter H2D counts, per-tenant TTFT quantiles, and zero loads of the wrong delta—not on whole-GPU used bytes.

## SERVE-013. A 70B decodes with 2-way tensor parallel; the single-card HBM roof is about 50 token/s but you measure only about 28. How do you fold per-layer all-reduce bytes and effective NVLink bandwidth into a third roof, and decide whether to reduce TP degree, overlap communication, or admit the batch has already hit the communication wall?

**Answer:** The single-card HBM roof only prices “read this card’s weights each step.” After TP=2, every layer also all-reduces the attention and MLP outputs — that is the third roof. Take layers × collectives per layer × payload (batch × hidden × element bytes × 2(TP−1)/TP), divide by measured effective NVLink bandwidth, and take the tighter of that and “collective count × tail latency.” If 28 sits on that communication cap, stop growing batch. If the comm roof is still well above 50 and you only see 28, overlap or kill extra synchronizes first. If the model fits on fewer cards, drop TP so stepwise collectives leave the critical path.

**Deep dive:** Using a typical 70B (for example 80 layers, hidden 8192, BF16): TP=2 usually does two all-reduces per layer (after the attention projection and after the MLP). The ring factor is `2(TP−1)/TP = 1`, so communication bytes per step per sequence ≈ 80×2×8192×2 B ≈ 2.6 MB, times batch B. Peak intra-node interconnect on an H100 is hundreds of GB/s in public specs, so 2.6 MB looks far above a 50 token/s bandwidth cap — but decode payloads are tiny and you actually hit the latency roof. If one collective’s tail latency is about 20–50 µs (illustrative; profile your own topology), 160 of them are about 3–8 ms. Add unhidden launches and waits, and a step that was ~20 ms on the HBM roof (50 token/s) stretches to 30–40 ms, about 25–33 token/s, the same order as 28. Write the third roof as `min(B / (N_AR × t_AR), BW_eff / (N_AR × hidden × bytes × 2(TP−1)/TP))`. Decide: (1) comm roof ≈ 28, and raising B grows step time almost with B while per-request TPOT worsens — you are on the communication wall; more batch only fattens NVLink and does not lift a single stream; (2) comm roof still ≥50 but you measure 28 — look for a per-layer `synchronize`, all-reduces that never overlap the next independent GEMM, or a slow path across PCIe; (3) reduce TP: if quantization lets the model fit on one card, TP=1 deletes stepwise AR and the single stream should return near the HBM roof; going from TP=2 to 4 pushes `2(TP−1)/TP` toward 2 without fewer collectives, and decode is often slower. Overlap is limited in decode — the next layer usually needs this layer’s residual — so you can only hide “this AR with the next layer’s prefetch / RMSNorm,” not all 160 collectives. Boundary: a large prefill GEMM hides AR easily; a healthy TP=2 prefill trace does not excuse decode.

**Follow-ups:** After batch goes from 1 to 16 the comm roof flips from latency-bound to bandwidth-bound — how does aggregate token/s bend; KV offload shares the same NVLink — how do you remeasure effective bandwidth; after TP=1 the KV no longer fits — do you keep TP=2 and overlap, or cut KV precision to buy a TP reduction.

**Extended questions:**
- Write the third-roof formula from `n_layers, n_ar, hidden, dtype, TP, t_AR, BW_eff`, and mark which segment B=1 versus B=32 sit on.
- Why is a decode all-reduce hard to fully overlap with the next layer’s main GEMM, while prefill often can?
- Compare measured 28 at TP=2 with single-stream speed of two data-parallel cards each holding a full 70B — which collective is the extra communication term?

**Reasoning:** The goal is to explain 28, which is below the single-card HBM roof. The constraint is that TP binds a collective to every layer. Fold AR bytes and effective interconnect bandwidth into a third roof, and use where 28 and 50 sit relative to it to choose reduce-TP, overlap, or stop growing batch.

## SERVE-014. A chat service waits to fill a static batch of 8 before decoding together. GPU utilization looks fine, but completed requests per minute are far below the load test. How do you tell that the longest completion is stalling the whole batch, and where does throughput come from once you admit and retire sequences every iteration?

**Answer:** Static batching pins the whole batch to the longest sequence: short replies have already finished, yet their slots and steps cannot be given to newcomers in the queue. High utilization only means the decode kernel is still running, not that every step produces useful tokens. With iteration-level scheduling, a finished sequence frees its KV immediately and the next request can enter; average live batch size rises. Throughput comes from fewer idle steps, not from making a single step cheaper.

**Deep dive:** The data path is: arrivals → wait until B requests collect → batched prefill → synchronous decode until everyone finishes. If eight outputs have lengths 20, 30, 40, 50, 80, 120, 200, 400, the batch runs 400 steps; after step 20 some sequences are idle. Idle sequence-steps ≈ Σ(L_max − L_i), here about 7×320 = 2240 versus 8×400 = 3200 total steps, on the order of 70% waste (an illustrative mix, not a measured workload). Iteration-level scheduling inspects the queue and KV budget each step, runs one token for as many live sequences as fit, and recycles blocks on EOS or length cap. A new request's prefill can be inserted between decode steps, but a long prefill raises in-flight inter-token latency, so each step needs a prefill token budget and chunking when necessary. Heterogeneous lengths also need padding-free attention kernels; otherwise "continuous batching" only moves waste from wall time into padding. Offline jobs with similar lengths and synchronized arrivals gain little over static batches. Online chat with high length variance is where idle steps dominate. Judge success by useful generated tokens/s, time-averaged live sequences, padding fraction, and p95 interval — not SM utilization alone.

**Follow-ups:** How do you quantify waste as "live sequences per step / configured max batch"; how do you insert a long prefill without stalling users already streaming; when KV is full, do you preempt a long request, swap to CPU, or refuse new work.

**Extended questions:**
- Draw the timelines of three requests whose lengths differ by an order of magnitude under static batching versus iteration-level scheduling.
- Why can SM utilization be high while throughput is poor, and how do you compute the useful-token fraction?
- After continuous batching is on, TTFT gets worse; how do you split queue wait, inserted prefill, and a fatter decode batch?

**Reasoning:** The goal is more completed requests per unit time. The constraint is step-wise decode with highly skewed output lengths. Explain the "busy but slow" look with idle steps against L_max, show that iteration admission refills empty slots, and verify with live batch and interval latency instead of a larger static B.

## SERVE-015. After you raised the per-step prefill token budget so a 20k RAG prompt finishes in one shot, short-chat p99 inter-token latency spiked. What happened, and how do you walk the chunk size back?

**Answer:** In continuous batching, a single 20k prefill can occupy the GPU for hundreds of milliseconds to seconds; short chats that are mid-decode stall, inter-token latency spikes, and p99 is dragged by those elephant prefills. Chunked prefill splits the long prompt into fixed token chunks, runs only one chunk per scheduling step, and packs those chunks with other requests’ decode steps so short requests keep moving. Chunks that are too large restore the interference; chunks that are too small inflate the long prompt’s own TTFT and scheduling overhead.

**Deep dive:** The scheduler has a finite token budget per step. At budget=20000 one RAG request owns the step and a decode request’s inter-token latency equals that prefill’s wall time. At budget=512 the 20k prompt splits into about 40 steps, each of which can still admit several decode tokens. Mixing also helps the roofline: a prefill chunk is a high-intensity GEMM and decode is bandwidth-bound, so together they fill the GPU better. The cost is TTFT ≈ steps × step interval for the long prompt. Illustrative defaults: interactive clusters often use 256–1024 tokens/chunk; RAG-heavy fleets that can tolerate first-byte delay can go larger. Monitor p99 ITL and TTFT on short-decode versus long-prefill slices, not a blended average. Chunking is fine-grained mixing on one GPU; PD disaggregation is physical isolation. Prefer chunking at modest scale.

**Follow-ups:** If you move chunk size from 512 to 4096, which way do you expect TTFT and ITL p99 to move; how do you prove the spike is elephant prefill rather than KV swap; compared with preempting prefill to insert decode, where is chunking cheaper to implement.

**Extended questions:**
- Traffic is 10% 20k RAG and 90% 200-token chat: how do you pick chunk size with an online experiment?
- KV for one request is written incrementally across chunks; on cancel, how do you guarantee already-written blocks are released?
- Why do “raise tokens/s” and “lower short-request p99 ITL” fight each other here?

**Reasoning:** The failure mode is a long prefill monopolizing a step and lifting decode tail latency. Interleave the two kinds of work with a step budget, then back off chunk size on sliced p99. Accept when short-request ITL p99 falls and long-request TTFT still meets SLO.

## SERVE-016. If you break a long prompt's prefill into schedulable chunks, what happens to TTFT versus ITL?
**Answer:** Splitting a long input's prefill into schedulable chunks can reduce how much it blocks requests that are already decoding; chunks that are too small may add scheduling overhead or lengthen that request's time to first token.
**Deep dive:** Test chunk size and token budget under the input-length and concurrency distributions; do not blindly copy defaults.
**Follow-ups:** How do you set fairness thresholds when short and long requests are mixed? Constrain first-token latency, streaming interval, and maximum wait separately per length group, instead of optimizing only the overall average.
**Extended questions:**
- After shrinking prefill chunks, ITL improves but TTFT worsens. How do you decide whether to accept that against the business SLO?
- How do you compare different token-budget configurations with a fixed arrival rate and the same length distribution?
**Reasoning:** Judge the gain jointly from overall throughput and from first-token and streaming-interval quantiles.

## SERVE-017. After JSON constrained decoding is turned on, p99 climbs from 800 ms to 3 s at the same QPS while GPU curves barely move. How do you use per-step vocabulary-mask host time, whether the logit processor runs on GPU, and illegal-token resample counts to locate the constrained-decoding tax, and decide between moving the FSM into the kernel versus generate-then-validate?

**Answer:** GPU utilization, HBM bandwidth, and SM occupancy barely change, so the extra two seconds are probably not inside the matmuls; they sit on the constraint path around each decode step. Split a step into GEMM → fetch logits → vocabulary mask → sample / reject-and-resample, and measure host mask wall time, device–host trips for logits or masks, and illegal-token resamples per step. Whichever term times output length accounts for 800 ms → 3 s is the tax. If the host scans a 100k-class vocabulary every step or keeps bouncing tensors over PCIe, fold the FSM into the device and fuse it with sampling. If the model already emits valid JSON at low temperature and the reject rate is near zero, generate freely and validate afterwards, retrying only on failure.

**Deep dive:** Constrained decoding runs the current prefix through a grammar automaton (JSON bracket stack, string escapes, schema field state), builds the legal token set, writes −∞ over illegal logits, then softmax / argmax. Vocabularies are commonly 32k–128k: materializing a dense mask on the host means at least one full vocab pass per step, multiplied by live sequences in the continuous batch, which easily reaches milliseconds. A CPU-side logit processor is more expensive still: `[batch, vocab]` logits come back to the host (for example vocab=128k, FP32, batch=16 is about 8 MB). After the PCIe round trip and control-plane sync, a step can grow by several to more than ten milliseconds. Eighty output tokens at +25 ms/step is already about 2 s, which matches “p99 800 ms → 3 s, GPU curves flat.” The third counter is illegal-token resampling: some implementations sample the unconstrained distribution, reject illegals, remask, and draw again. In a narrow state (only `"`, `}`, or a comma left) that loop can spin a dozen times without launching a new GEMM, so the GPU stays idle. An in-kernel FSM keeps transitions and bitmasks on device and fuses them with the sample kernel; the host uploads the automaton once at request start. That path fits stable schemas that must be legal at every token (tool arguments). Generate-then-validate pays zero per-step tax and owes a full regenerate on failure, so it only wins when historical validity is already very high (for example temperature-0 short objects, validity >99%). Boundary: when the schema gains required fields, the in-kernel automaton and the validator must ship on the same version. Do not treat “the prompt asked for JSON” as a substitute for profiling the mask.

**Follow-ups:** If the host mask is only 200 µs and p99 is still 2 s high, do you profile D2H sync or a lock inside the sampling loop next; resample count p99 is 20 while p50 is 0 — which JSON states grow that tail; when a request is free text and then enters a schema, at which step does the tax appear.

**Extended questions:**
- At vocab 128k, how do a dense bitmask and a sparse allow-list of legal ids differ in time complexity on host versus in-kernel?
- If the constraint path `cudaStreamSynchronize`s every step, why does GPU utilization approach 0 while the GEMM itself is not slow on a kernel timeline?
- For a long order object that is valid 97% of the time, how do you compare expected retry latency of generate-then-validate with in-kernel per-step masks before choosing a path?

**Reasoning:** The goal is to explain “latency exploded while the GPU did not get busier.” The constraint is that stepwise decode now has a serial legality stage outside GEMM. Host mask time, processor placement, and resample counts locate the tax on the control plane or in the sample loop; then “must be legal every step” versus “almost always legal already” chooses in-kernel FSM versus generate-then-validate.

## SERVE-018. Mid-decode you must squeeze 16 in-flight KV caches from FP16 to FP8 to reclaim concurrency, and streaming cannot stop. How do you choose the quant boundary (rewrite the whole sequence versus compress only the completed prefix), keep a scale discontinuity from drifting later tokens, and how is this different from the offline “quantize versus drop tokens” three-way choice?

**Answer:** Those 16 streams are already attending over the current KV, and streaming cannot pause, so this is not capacity planning’s “quantize / drop history / offload” triad — it is a live migration while new tokens are still appended. Prefer freezing scales on already-written blocks and compressing only closed prefix pages, leaving the tail page that is still being written in FP16. Rewrite the whole sequence only with a double buffer and flip the read pointer in a step gap. Scales must be pinned per block or per token; never re-encode old K/V under a new global scale, or later softmax reorders historical attention and the user sees “the second half changed voice,” not an OOM recovery.

**Deep dive:** Each sequence has a completed prefix (prompt + accepted output) and a tail block still being appended. A full rewrite allocates an FP8 buffer of the same token count, reads FP16 per block → estimates scale → writes, then atomically switches the block-table pointer at a decode-step boundary and frees the old pages. Sixteen sequences, for example 4k each, at roughly 0.1–0.3 MB of KV per token (varies with layers and KV heads) means several to more than ten GB of device copies. Slice that into “migrate N blocks per step” or a single step’s TPOT spikes into a user-visible hole. Compressing only the completed prefix is cheaper: the tail stays FP16, so the attention kernel must mix two element widths in one softmax, or briefly cast the tail up to the prefix compute type. The classic scale-discontinuity failure is recomputing a per-tensor scale from a new whole-sequence max and rescaling old vectors, which shifts every later dot product. Keep each old block’s write-time scale in the block header; new FP8 tokens carry their own scale; dequantize into a common FP16/FP32 accumulator. Difference from the offline triad: offline you may drop the oldest tokens or offload a whole sequence to CPU before the next request, because nobody is reading that stream. Mid-flight, dropping tokens rewrites context that already left the socket, and offloading the tail makes the next attention wait on PCIe — both are a visible stall or a semantic jump. The only allowed “drop” is refusing a 17th request; these 16 streams may change element width, not visible history. Boundary: some layers are sensitive to 8-bit KV (long-range references); you may compress middle layers and leave the first/last in FP16 — a layer boundary, not a time boundary. During the switch, a sequence’s block table must never be half old pointers and half new.

**Follow-ups:** When only the prefix is compressed and the tail stays FP16, does attention mixed-read or cast first, and which one gives back the concurrency you just reclaimed; a new token arrives halfway through a double-buffer rewrite — in what order do you commit the block table so you never read half-old/half-new; two of the 16 streams are already 32k — will a full rewrite spike their TPOT alone, and should whale requests be excluded from this migration.

**Extended questions:**
- After a rewrite, how do per-block versus per-token frozen scales differ in the error shape of the first new token’s attention distribution?
- Why is “delete the earliest 1k tokens, then quantize” forbidden on a live stream even though it frees more pages?
- During migration, is the newly arrived 17th sequence queued, cold-started in FP8, or first placed on remaining FP16 short pages?

**Reasoning:** The goal is to halve per-token KV bytes on 16 live streams without stopping the tokens. The constraint is that already-emitted prefixes cannot change meaning and the tail is still read on the next step. Choose the boundary as closed prefix versus in-write tail, freeze scales at block granularity, and treat this as a different problem from the pre-serving quantize / evict / offload choice.

## SERVE-019. You have 32 GPUs; 80% of traffic is 200/200 chat and 20% is 16k RAG. Should you split prefill and decode into two pools, and can shipping KV across machines eat the gain?

**Answer:** Price interference against the copy before you split. A 20% share of 16k prefills is already enough to periodically stall decode in a mixed pool and jitter the chat TPOT SLO; separate pools let decode GPUs stay on the bandwidth-bound path and prefill GPUs stay on GEMM. But the 16k KV must move from the prefill pool to the decode pool, with size about layers × KV heads × head dim × length × 2 (K/V) × width; on a network of only tens of GB/s the copy alone can be tens to hundreds of milliseconds and can erase the TTFT win. At small scale on commodity Ethernet, prefer chunked prefill; split only when the fabric is NVLink- or RDMA-class and both SLOs are tight.

**Deep dive:** Illustrative sizes: a 70B-class GQA model at 8k–16k context often carries several GB of KV per request (exact value moves with layers, heads, and quantization). Intra-node NVLink at hundreds of GB/s copies 2 GB in ~10 ms; 25–100 GbE across machines can take 200 ms–1 s, worse than same-GPU chunking. Size the pools from the shape of load: 200/200 chat is decode-heavy, 16k RAG with short outputs is prefill-heavy — so the decode pool should be larger on 32 GPUs, and the prefill pool is “16k × RAG QPS / per-GPU prefill throughput” plus burst headroom. You now own pin-the-request scheduling, transfer failure, and KV recompute or reroute when a decode node dies. Split metrics into prefill queue, transfer wait, and decode ITL; if transfer wait is in the same band as TTFT, collapse back to mixed or quantize before shipping. Under light load both pools can idle and utilization gets worse.

**Follow-ups:** If you quantize KV to 8-bit before transfer, how do quality and latency each move; which three live metrics do you use to tune the prefill:decode GPU ratio; when the decode pool is full and the prefill pool is idle, do you let a prefill GPU change role.

**Extended questions:**
- If a 16k prompt has about a 50% prefix-cache hit, how does transfer volume drop, and is the split still worth it?
- Drill: the prefill node dies halfway through the KV copy — how do in-flight requests recover?
- How does the decision threshold differ for intra-node NVLink PD versus cross-machine PD?

**Reasoning:** The goal is stable TPOT without giving away too much TTFT. Elephant-prefill interference motivates a split; KV bytes / fabric bandwidth decide whether the move is affordable. If not, mix with chunking; if yes, size pools from the input/output length mix.

## SERVE-020. Under what traffic or network conditions does isolating prefill from decode lose to keeping both on one pool?
**Answer:** Disaggregation adds KV transfer, scheduling, and network overhead; with short inputs, low concurrency, or a slow interconnect, those costs can exceed the isolation benefit. Disaggregation is not a default throughput multiplier.
**Deep dive:** Measure KV transfer volume, network congestion, and load imbalance between the two pools.
**Follow-ups:** When should you scale the prefill pool rather than the decode pool? Prefer scaling that pool only when the queueing and first-token bottleneck is mainly in prefill, and KV transfer and decode still have spare capacity.
**Extended questions:**
- How do you estimate the KV transfer volume of one disaggregated request and compare it with actual network bandwidth and tail latency?
- When one pool fails or is overloaded, how do you keep the other pool from continuing to accept work it cannot finish?
**Reasoning:** First confirm that the stages interfering with each other is the main bottleneck, then assess whether disaggregation covers the added cost.

## SERVE-021. Ten thousand overnight summaries must finish by 06:00, and the daytime chat SLO cannot yield. How do you use the deferrable window and historical tokens/s to back out the latest start time and reserved GPU-hours, instead of writing another chat-first / batch-degraded queue policy?

**Answer:** Treat overnight summaries as deferrable work with a hard deadline: they may consume the window where chat arrival sits below the daytime baseline, but they may not borrow slots locked for the chat SLO. Divide the ten thousand jobs’ estimated total tokens by recent weeks’ effective tokens/s in that same window (summary pool only, chat residue already subtracted), apply a safety factor, and that wall-clock from 06:00 backward is the latest start. Reserved GPU-hours = that wall-clock × dedicated cards. This is a capacity and alarm-clock problem, not a new priority queue.

**Deep dive:** Size the work: input+output tokens per summary from historical percentiles (not the mean — p90 tracks deadline risk), times ten thousand gives total tokens `W`. Size the supply: dedicated summary replicas’ historical effective tokens/s `µ` inside the deferrable window, defined as hours when chat QPS is below daytime p50 (often some slice of 23:00–06:00 — use your own curve). Wall-clock needed is `T = (W / µ) × s` with `s` in a 1.2–1.4 band for length skew, retries, and one short outage. Latest start `t_start = 06:00 − T`. If `t_start` lands in the daytime chat peak, you do not have enough reserved cards: add summary cards or pull some jobs into an earlier trough, rather than steal chat slots. GPU-hours = dedicated cards × T, accounted separately from the chat pool. Those cards may idle until the start alarm; by day they must not look like spare chat capacity to the autoscaler. Accept on three things: slack of actual finish versus 06:00 across nights, whether summary-pool tokens/s still sit near the planned `µ`, and whether daytime chat p95 TTFT is unchanged on nights you started early versus late. Boundary: if `µ` halves one night, recompute “remaining tokens / current µ, still before 06:00?” — if not, cut job count or drop to a smaller model, do not silently retask chat replicas. Do not restate “chat has higher priority so summaries queue” here; that scheduling rule is a different question. This one only answers when work must already have started and how many card-hours to lock.

**Follow-ups:** Should historical `µ` be the median night or the worst weekday night, and which way does that bias latest start; 10% of the ten thousand are 16k-input — which percentile goes into `W`; after start, a chat spike closes the deferrable window early — which term in the formula do you change first.

**Extended questions:**
- Write `t_start` and GPU-hours from `W, µ, s, deadline`, and why `µ` must not be daytime mixed-pool cluster tokens/s.
- If the deferrable window changes from a fixed 23:00–06:00 to “open only while chat QPS is under a threshold,” how does latest start become a curve-following alarm instead of a static clock?
- Unused reserved GPU-hours at night — can the next day borrow them for chat, and what return constraint keeps the following 06:00 safe?

**Reasoning:** The goal is ten thousand jobs in by 06:00 with the daytime SLO untouched. The constraint is that summaries may only eat isolated capacity inside the deferrable window. Historical tokens/s back out wall-clock and card-hours and thus latest start; if the window does not fit, add dedicated capacity rather than rewrite chat-versus-batch queue priority.

## SERVE-022. Speculative decoding has already pushed unverified draft tokens to the browser, so one rejection has to “rewind” two characters. How do you change the send boundary (emit only the accepted prefix, or buffer then flush) and estimate what buffering does to perceived TPOT, instead of tuning draft length or turning speculation off?

**Answer:** The rewind is a send-boundary bug: the stream treated a draft guess as text already promised to the user. Move the socket boundary to after the target model accepts — either flush only the accepted prefix, or buffer a verification window at the gateway and emit the window once it commits. Perceived TPOT becomes “verification period / tokens accepted in that window”; the average is still the speculative effective interval, and the cost is stop–go jitter inside the window, not a 2× slower average. Do not hide a rewind by shortening the draft or disabling speculation; that retunes proposer economics, not the delivery contract.

**Deep dive:** The loop is: the draft writes γ tokens → the target accepts the longest prefix k̄ in one forward (including the bonus) → draft after the reject point is discarded. If HTTP/WebSocket already sent `data:` during the draft phase, the reject lands on the second character the user saw, and the client must delete or redraw. Chinese makes it worse: one character can span two tokens, so “rewind two characters” may be one character plus half of the next. Two send boundaries: (1) the engine only dequeues the `accepted` ring; drafts stay internal and unverified bytes never hit the socket; (2) the engine still emits draft events, the gateway splits `speculative` / `committed`, and the browser renders only committed (speculative may warm layout but must not become copyable text). Estimate the buffer cost: let the target-step wall time be T_v (for example about 30–50 ms) and accepted tokens in the window be k̄ (for example 2–4). Wrong streaming shows a fake pace near T_v/γ, then a stall and a rewind on reject. After whole-window commit, the user gets k̄ characters every T_v: perceived interval p50 ≈ T_v, perceived TPOT ≈ T_v/k̄. Versus true step-by-step decode at interval T_v the average is better, but a T_v silence appears — that is jitter, not throughput regression. If the product needs “a character moves about every 40 ms,” note that every position in a window gets its accept/reject result from the same single target forward, so there is no shortcut of "send position 1 as soon as it is verified." What works is pacing at the gateway: release the window's k̄ accepted characters evenly at about T_v/k̄ intervals, trading roughly one verification period of fixed delay for a smooth per-character cadence, with the rewind window still 0. Boundary: at high temperature k̄ is often 1, buffering adds almost no delay while rewind risk is highest — ban drafts from the screen. Do not blame “rewound two characters” on a large γ; γ only caps how much you might delete. The error is sending before verify.

**Follow-ups:** Is the accepted prefix “accepted after target-distribution correction” or “greedy match,” and how does that change the send boundary at temperature 0.8; the gateway needs 80 ms to fill a window — which of speech playback and text chat breaks first; if a reject lands mid-code-unit of a multibyte character, does the rewind protocol carry a byte offset or a token index.

**Extended questions:**
- Draw two user-visible timelines: “wrong streaming: fake TPOT = T_v/γ, rewind length = γ−k̄” versus “window commit: perceived TPOT = T_v/k̄, silence = T_v.”
- If the frontend already painted the draft into an input box, how does a server rewind event avoid fighting the user’s local caret?
- Buffer only speculative tokens and still push ordinary decode tokens immediately — how does the send path branch inside a mixed batch?

**Reasoning:** The goal is to kill “see it, then take it back” without giving up the TPOT speculation already earned. The constraint is that verification is a left-to-right prefix and an unaccepted suffix does not exist mathematically. Pin the send point to the accepted prefix, price jitter with T_v and k̄, and do not go back to retuning γ or disabling the feature.

## SERVE-023. Eighty percent of a coding assistant's traffic is "edit this file from the diff"; open chat is rare. With no draft model, you look up the current suffix n-gram in the prompt and partial output and verify the following span. How do you use one day of logs to choose n, draft length, and which request classes stay off by default?

**Answer:** N-gram speculation (prompt lookup) takes the current generated suffix, finds the same string in the prompt and prior text, uses the following tokens as a draft, and lets the target verify them in one forward. There is no second set of weights; a miss costs little more than a failed lookup. It pays when output copies or lightly edits context; open chat almost never finds a true match. Use a day of logs for hit rate, mean accepted length given a hit, and whether a miss makes verify more expensive — then set n, γ, and the default switch.

**Deep dive:** Flow: let s be the last n tokens; find s in prompt+output; take the next γ tokens as the draft; verify the prefix in one forward. Under greedy decoding, accepting the longest matching prefix keeps the output aligned with the original model; if you need the sampling distribution, you still apply accept/reject correction from the target and proposal distributions — "looks similar" is not enough. Too small an n (1–2) creates spurious hits and wasted verifies; too large an n (8–12 on code with unique identifiers) makes hits rare. Sweep n∈{2,3,4,5} and γ∈{4,8,16} on one day's traces, optimizing E[accepted tokens] − α × extra verify on misses (α from your kernel). On multiple hits prefer the most recent occurrence (the span being edited) or a very shallow tree of the top two sites. Code edits, quotations, and rewrites of a given paragraph hit often; chat and fresh narrative can sit at a few percent — gate those off by task tag or "contains a large fenced code block" so you do not disturb a fused kernel. The lookup is a CPU scan; doing a full scan every decode on a huge prompt can stretch the TTFT/ITL tail, so long context needs a sliding window or a suffix structure. Log at least: task type, hit, draft source (prompt vs already generated), accepted length, γ, and edit distance to some prompt span.

**Follow-ups:** How do you break ties among multiple hits; does a greedy string compare under temperature sampling change the target distribution; can a naive scan become a new CPU bottleneck on long context.

**Extended questions:**
- Build a payoff table by task type: hit rate, mean accepted length on a hit, extra forwards on a miss.
- The prompt repeats `return None` but the model should write new logic; how does verify kill that false hit quickly?
- Why does this method barely grow GPU memory yet still raise TTFT on very long prompts?

**Reasoning:** The goal is fewer target decode steps on high-overlap tasks. The constraint is zero training and lookups that can false-hit. Set n/γ from per-task hit and accept stats, keep chat off by default, and do not turn on a "free speedup" for all traffic.

## SERVE-024. A 70B already fills the GPU and ops will not host a 7B draft. If you attach lightweight decoding heads on the last hidden state to guess future tokens and verify a candidate tree in one forward, how do you estimate acceptance decaying with head index, and how do you compare deployment cost with a separate draft model?

**Answer:** Medusa-style multi-head speculation reuses the target's last hidden state h_t at time t; each head independently predicts the distribution at t+2, t+3, … without hosting another full small model. The backbone still produces the true next token; tree attention then verifies the whole candidate tree in one forward and keeps the longest accepted prefix. Deployment cost is a few small matrices, not a second copy of weights and its KV. Later heads never see the tokens earlier heads actually sampled, so acceptance decays with position — keep the tree shallow and widen only the first levels.

**Deep dive:** The hard limit is conditional independence: head k sees only h_t, not the guessed t+1…t+k−1. Once the prefix is wrong, later heads speak on a false context. If training used teacher-forced real future tokens while serving consumes the heads' own mistakes, you get "low train loss, heads 3–4 almost never accepted." That is why head count often stops around 4–5 (an illustrative cutoff from your acceptance curve) with branching at level one and a quick taper. Tree attention masks each node to its own path so one forward covers every node; memory scales with batch × nodes, and a bushy tree at peak can give the gained steps back. You can freeze the backbone and train only the heads so the target distribution does not move; verify must still use the original LM head — the extra heads are proposers only. Versus a separate 7B draft: that draft's FP16 weights are on the order of ten-plus GB plus its own KV, but token-by-token autoregression conditions on its own intermediate tokens and often yields a higher k̄ on structured text. Choose multi-heads when memory is the hard cap and a moderate speedup is enough; choose a separate draft when you have spare memory or a small extra GPU and traffic is predictable. Do not treat a method report's speedup as a spec for this workload.

**Follow-ups:** Why not make the heads a tiny autoregressive net (that slides toward a feature-level draft); where does acceptance usually hit a ceiling if you train heads only; under the same verify budget, is width-2 depth-4 or width-4 depth-2 worth more.

**Extended questions:**
- Head k has low train loss but is rarely accepted online; how do you isolate this with a "real future vs self-guessed prefix" pair of probes?
- Without changing backbone weights, how do you regress that the speculative path matches greedy output from the target alone?
- When tree nodes explode at high concurrency, do you cut width or depth, and which histogram decides?

**Reasoning:** The goal is fewer target forwards without hosting another model. The constraint is that heads cannot see one another's guesses. Trade "head parameter bytes vs a full draft's memory" against accepted length by position, and keep the original model as the verifier.

## SERVE-025. Continuous batching wants a captured CUDA graph, but the live sequence count and each sequence’s page-table length change every step. How do you split variable page tables from the static graph (indirect tables, bucket padding, a graph pool) so you keep paged concurrency without recapturing on every iteration?

**Answer:** Graph capture wants a stable launch topology; paging wants a block table and live count that change every step. Those cannot live in one graph that bakes page numbers into constants. Keep a static shell in the graph — “read an indirect block table from a device pointer, then run attention / GEMM” — and rewrite table contents before each launch. Snap live batch and max pages to a few buckets (for example 8/16/32/64 × page-count buckets), one pre-captured graph per bucket, pad unused slots. Paging still charges real tokens in HBM; the graph is captured when a bucket misses, not on every iteration.

**Deep dive:** A continuous-batch step may reclaim three sequences on EOS and insert two new prefills; each sequence’s physical block list also grows by a page on decode. If you capture the current block-table address as a graph constant, the next pointer change invalidates it. Recapture often costs milliseconds to tens of milliseconds and eats the decode step. Split in three layers. (1) Indirect table: a fixed-capacity `block_table[max_batch][max_pages]` on device; the graph records kernels that read this table, not one frame’s page ids; the CPU or an H2D updates dirty rows. (2) Bucket padding: actual batch=11 uses the 16-slot graph and masks the extra five; page count rounds up to a 64/128/256-style bucket; extra entries on short sequences are marked invalid. Padding wastes a little empty-sequence launch width and buys graph hits. (3) Graph pool: capture the first time a bucket is seen; pool size is the number of buckets, not QPS; inside a bucket you only refresh the table, not the grid. Paged concurrency still comes from “as many blocks as tokens used” — padding is the index table and kernel dimension, not a contiguous max_model_len reservation. Boundary: too few buckets (only 64) make small steps carry a fat grid; too many grow the pool and the first visit to a new bucket still hitch-stops — warm the hot buckets with dummy requests. Do not realloc the page table every step: preallocate to max_pages and keep current length in `seq_len[]`. Only if this step’s max_pages exceeds every graph in the pool may you capture once synchronously or punt that request to eager; the rest of the batch must not sit through a recapture.

**Follow-ups:** Does the indirect table live on host or device, and who is on the critical path; after padding to the 64 bucket, is the empty-slot mask applied in attention or in sampling, and what breaks if one layer is missed; why must the whole graph pool be discarded after a driver upgrade.

**Extended questions:**
- Sketch batch 7→12→9 and max pages 20→21: which steps hit the pool, and which step is forced to capture.
- Why does “pin the page table in graph constant memory” look like it saves a load, yet is incompatible with continuous batching?
- Eager path for whale contexts, hot-bucket graphs for median sessions — can the two paths share one KV block allocator?

**Reasoning:** The goal is paged variable concurrency and graph-low launch cost at once. The constraint is that a graph cannot swallow a block table and batch that change every step. Move mutable state behind an indirect table, discretize the rest into a bucket pool, and pay capture only on a bucket miss.

## SERVE-026. After a support bot stuffed request_id and a live timestamp at the top of the system prompt, TTFT returned to cold-start overnight. How do you reconstruct the cache key and rearrange the prompt?

**Answer:** Prompt-cache hits are keyed by an exact token prefix from position 0, not by semantically similar sentences. Putting a fresh request_id and now() at the front mints a new prefix key on every call, so the following thousands of tokens of policy and tool schema are recomputed. Pin the stable blocks (system instructions, tool definitions, full policy) at the front with byte-stable tokenization, and append the clock, request id, and user question at the tail so the next request only prefills the delta.

**Deep dive:** Prefill writes K and V for positions 0…S-1, with shape roughly `[layers, H_kv, S, Dh]`. Servers typically hash fixed blocks (for example 16 or 128 tokens): the key for block i is the token sequence of blocks 0…i, so any earlier edit invalidates every later block. Hosted APIs either auto-match prefixes or ask you to mark cache breakpoints; billed input is often cheaper on a hit, but the output is still regenerated — the cache stores intermediates, not answers. That is not semantic cache, which would return an old string for a similar question and can serve a stale policy as truth. In multi-turn chats, append already-stable history as-is; do not reorder fields, re-space, or re-serialize tool JSON. Caches have TTL and HBM quotas and are evicted when idle; a hit-rate drop at peak can be capacity, not layout. Orders of magnitude are illustrative: a cold 4k prefix on 7B–70B can cost tens to hundreds of milliseconds of prefill; a hit often drops TTFT to the cost of the user's few hundred new tokens.

**Follow-ups:** What happens to the hit rate if a codec reorders JSON keys in the tool schema; can two chat templates wrapping the same policy share a cache; when HBM is tight, do you evict cold prefix blocks first or shorten TTL.

**Extended questions:**
- If many tenants share one inference process, must prefix cache be isolated per tenant, and where is the leak surface?
- The system prompt ships every Friday: how do you dual-run two versions so the cutover is not a fleet-wide cold start?
- How do you prove from logs that a request was a prefix hit rather than a lucky short queue?

**Reasoning:** Start from “KV is indexed by an exact prefix” and move volatile fields from the high-order part of the key to the tail. Accept on prefix hit rate, the TTFT quantile gap between hit and miss, and a day-stable byte fingerprint of the prompt.

## SERVE-027. A user drops in an ~80-page contract and wants every automatic-renewal clause marked. Where do token cost and tail latency differ between stuffing the whole window and retrieve-then-read, and how do you split traffic in production?

**Answer:** Eighty pages is commonly tens of thousands to about a hundred thousand tokens. Stuffing pays one expensive long prefill; attention and KV grow with length, so TTFT and dollars track the whole file and may exceed the window. Chunk by clause, hybrid-retrieve spans about renewal / auto-extension / term, and send only hits plus source coordinates for a close read—cost and first token then track the retrieved volume, and miss-recall is the main risk. In production, point extraction of clauses goes retrieve-then-read; tasks that must align definition sections, or an explicit “read the whole file,” take a long-context lane with its own rate limit and price.

**Deep dive:** Sketch: an 80-page Chinese contract might be roughly 40k–80k characters; depending on the tokenizer that is tens of thousands to ~100k tokens (measure with yours). Stuffing: prefill compute and KV memory are billed on the full length, and one such request crowds short ones. Prefix-caching the full text pays off only if the same contract is asked several times. Retrieve-then-read: parse → chunk by clause id → hybrid retrieve → the model sees, for example, 8–20 spans and must emit page-quoted excerpts → hits without coordinates are discarded. Plug recall holes with a keyword list (automatic renewal, expiry, tacit extension) and table-of-contents rules; OCR failure escalates to a human instead of borrowing a neighbor page. Cost: the retrieve path bills recalled tokens plus generation and is often an order of magnitude cheaper than repeated full reads, with a one-time index cost. Tail latency: retrieve p99 sits in parse and rerank; stuffing p99 sits in long prefill and queueing. Give long-context requests their own quota so one contract cannot stall a pool of short support questions. Do not irreversibly summarize first to save money—the summary can drop a proviso.

**Follow-ups:** The renewal number lives in an annex and you only indexed the body—how do you miss; the same contract is hit with five questions, when does “cache the full-document KV and ask short follow-ups” win; the window is advertised at 128k but quality slides after 32k—who sets the split threshold.

**Extended questions:**
- The user says “miss nothing”; how do you prove the retrieve path with clause-id coverage instead of stuffing the file again?
- When a chunk straddles a definitions section and a renewal section, do you always carry the definitions into the window?
- How do you price and prioritize the long-context lane above retrieve-then-read so the product does not default to stuffing?

**Reasoning:** The goal is complete renewal-clause coverage; the constraints are cost, tail latency, and missed recall. Localized extraction uses retrieval plus coordinates; only global alignment pays long context. Accept with coordinate completeness, sampled misses, and per-lane latency.

## SERVE-028. Why might shortening a long chat history by rewriting it make prefix-cache reuse worse?
**Answer:** Prefix cache reuses KV for an identical token prefix; rewriting history or changing earlier messages makes later prefixes no longer the same. Compression saves input length, but you may lose existing cache benefit.
**Deep dive:** Compare billed tokens, prefill time, and hit rate, rather than looking only at the compressed character count.
**Follow-ups:** How should a stable system prompt and a dynamic summary be laid out? Keep the stable content as unchanged as possible and put the dynamic part after it, but first satisfy message-role, safety, and model-semantic requirements.
**Extended questions:**
- How do you design a compression-threshold experiment that jointly measures token savings, cache hits, and answer quality?
- Why can changing only whitespace, tool-definition order, or serialization format also affect prefix reuse?
**Reasoning:** Account for both the length reduction and the recomputation cost, and experiment against the actual serving cache semantics.

## SERVE-029. After a prefix-cache hit, why are the newly emitted tokens usually no faster to decode?
**Answer:** A prefix-KV hit avoids repeating prefill; new output still must be computed step by step. The gain comes mainly from sharing a long prefix; when the output is very long or hits are rare, the overall benefit is limited.
**Deep dive:** Interpret hit rate together with the number of tokens skipped and the prefill time saved.
**Follow-ups:** Hit rate is high but end-to-end latency did not drop—what should you check? Check the number of tokens hit, queueing time, and output length; decode or another stage may dominate the time.
**Extended questions:**
- Two services have the same cache hit rate but save different amounts of prefill time. What might explain that?
- How do you avoid treating semantically similar prompts as the same prefix whose KV can be reused directly?
**Reasoning:** Break down time to first token versus later generation time, so a local optimization is not mistaken for an overall speedup.

## SERVE-030. PagedAttention maps logical sequences onto noncontiguous physical blocks. Does that remove every kind of KV-cache fragmentation?
**Answer:** It maps a logical sequence onto noncontiguous physical blocks, which reduces external fragmentation and enables sharing; unused space in the last block, metadata, and allocation granularity still have overhead.
**Deep dive:** Block size affects internal fragmentation, scheduling, and kernel efficiency; you must not simply pick the smallest block.
**Follow-ups:** Will the optimal block size be the same for many short requests and a few long ones? Not necessarily; the relative share of last-block waste, metadata, and kernel efficiency changes with the request distribution.
**Extended questions:**
- How do you use effective token count, allocated block count, and block size to measure internal waste and sharing gain separately?
- When a write forks a shared prefix, how do you verify that block references and lifetime management do not break other requests?
**Reasoning:** Measure effective-token occupancy and reserved space separately, so logical capacity is not treated as physical capacity.

## SERVE-031. How do you keep the final tokens on the target law, instead of just saying a draft 'looks verified'?
**Answer:** Exact speculative sampling computes an acceptance probability from the target and proposal distributions, and after rejection samples from the corrected residual distribution; you must not only judge that the candidate text looks reasonable.
**Deep dive:** Distribution preservation depends on the correct algorithm and a correct numerical implementation; it does not mean the same random seed produces token-for-token identical output.
**Follow-ups:** Why can accepting only tokens with the same argmax not replace general sampling correction? Argmax describes only the highest-probability item and cannot guarantee that the remaining candidates' probability-mass allocation matches the target distribution.
**Extended questions:**
- How do you use a frequency check on a small-vocabulary toy model to verify the accept and reject-correction implementation?
- When comparing speculative sampling with sampling from the target model, why is token-for-token identical output not a necessary condition?
**Reasoning:** Distinguish greedy equivalence from distributional equivalence, and verify the implementation under the target decoding mode.

## SERVE-032. A colleague says extra decoding heads are enough; you want a one-layer draft net that autoregresses the next hidden state and reuses the original LM head. What signals show that feature-level autoregressive drafting is worth the extra sequential steps versus independent multi-heads?

**Answer:** Independent heads jump to future tokens from a single snapshot h_t, so a wrong first guess wastes everything after it. EAGLE-style feature-level methods train a draft network on the order of one layer: they consume the target feature sequence plus the shifted embedding of the token that was actually chosen, predict the next hidden state, and reuse the frozen LM head for a token distribution. Each step conditions on the previous drafted token, so mean accepted length is usually longer — that is what amortizes a few cheap but serial draft steps.

**Deep dive:** Predicting in feature space is typically more stable than a softmax at a distant position over a 100k-class vocabulary: the last hidden state is already the continuous summary the LM head reads, and regressing h_{t+1} is smoother than guessing the discrete token at t+4 from nothing. The shifted token removes sampling ambiguity — the same h_t can take different words; without telling the draft which one was chosen it can only aim at an average branch. The draft walks γ steps sequentially, which multi-heads avoid, in exchange for a higher k̄ and a tree that can grow deeper where draft confidence is high. Total nodes still need a hard budget, or one verify costs more than a vanilla decode. Feature-level drafting is worth it when the profile shows rejects clustering at tokens 2–3, later multi-heads are almost all dead nodes, and a draft step is only a sliver of a target step. If γ cannot exceed 2, memory is too tight even for one layer of draft KV, or the first extra head is already strong, adding heads is simpler. Verify must still run the original model; the draft distribution is not the output. Distribution-preserving accept/reject is a separate contract from "the text looks fine" — here the only requirement is that the target is never skipped. If you finetune draft and backbone together, watch reject rate so the draft does not become "another model" that verify constantly slaps down.

**Follow-ups:** Why can the draft be as thin as about one layer; how does the acceptance curve collapse if the shifted token is omitted; when a confidence-grown tree is used, which cap hits first, total nodes or max depth.

**Extended questions:**
- Comparing "four independent heads" with "four feature-autoregressive steps" under the same verify budget, do you look at mean accepted length or wall time?
- Should the draft network cache its own KV, and how do those positions align with the target KV?
- If the backbone is frozen and only the draft is trained, why must you retrain the draft after a quant or finetune shift in feature space?

**Reasoning:** The goal is a longer mean accept, not more mute heads. The constraint is that multi-heads cannot see intermediate guesses, while a feature draft must walk step by step. Pay the serial cost if rejects sit in the multi-head tail and a draft step is cheap; otherwise keep multi-heads.

## SERVE-033. Which observations should decide how long a speculative draft you propose each step?
**Answer:** A longer draft may accept more tokens in one step, but it also increases draft work, verification work, and work discarded after rejection. Tune it from the accepted-length distribution, target-model load, and measured latency.
**Deep dive:** A high acceptance rate is not necessarily a net speedup; you must count draft-model occupancy and batch-size changes.
**Follow-ups:** Is it still worth enabling when throughput is already saturated? Not necessarily; draft compute and extra verification may contend for resources, so compare net throughput and latency at the target concurrency.
**Extended questions:**
- After draft length increases, acceptance rate falls but tokens accepted per round rise. How do you judge the net gain?
- How do you dynamically adjust the draft budget by request type or accepted-length history without over-tuning?
**Reasoning:** Compare end-to-end cost and latency quantiles, rather than maximizing acceptance rate alone.

## SERVE-034. The same 7B ships as an FP16 server build and an INT4 edge pack. Multiple-choice scores are close, but the INT4 pack starts inventing clause numbers when asked to quote retrieved passages. How do you explain that BF16/FP16 and INT8/INT4 damage different error modes, and which tasks decide which layers must stay at higher precision?

**Answer:** FP16/BF16 are floating formats: they change mantissa and exponent width, so matmuls pick up rounding but rarely wipe the logits of rare identifiers. INT8/INT4 pack a real range into a short integer grid and recover it with a scale (and often a zero-point); outlier weights and spiked activations saturate. Multiple-choice can still pick the right letter from a coarse semantic cluster; copying a clause number, a name, or a line of code needs fine logits that, once clipped, lose to a fluent hallucination. Use a "must be able to quote" set to decide which layers stay wider — not whether generic accuracy still looks close.

**Deep dive:** FP16: 5-bit exponent, 10-bit mantissa — good precision, narrower range than FP32, rare overflow, common rounding. BF16: 8-bit exponent (FP32-like range), 7-bit mantissa — favored in training for range; inference is usually close to FP16, not bit-identical. INT8 has 256 bins; a per-tensor scale hurts when channels differ, per-channel or per-group is safer. Heavy-tailed activations (some MLP layers) need per-token or per-group dynamic scales or they clip. INT4 has 16 bins and is almost always grouped (group sizes in the 32–128 class) with higher precision for outliers. These are method families; bit width does not promise "no loss" or a fixed speedup. Citation breaks first because the correct continuation is a low-frequency token sequence; noise in attention/MLP can drop the right logit under a more fluent neighbor, while a multiple-choice key still sits in the coarse cluster. Tensors commonly kept out of the lowest bits are the embedding, the LM head, LayerNorm scales, and sometimes the first and last blocks — mixed precision exists for this. Calibrate on domain activations: Wikipedia-clean scales will be wrong for legal RAG. Error accumulates over long generations; a short multiple-choice item will not show it. Toggle weight and activation quantization separately: weight-only may still pass citation, then activation clip collapses it. If BF16-trained weights are run as FP16, watch a few layers for inf/NaN — that is not the same accident as INT4.

**Follow-ups:** Which fails citation first, weight quant or activation quant; how do quality and kernel speed trade when group size goes 128→32; which layers do you inspect for inf/NaN when a BF16-trained checkpoint is served in FP16.

**Extended questions:**
- Design ~50 held-out "must quote verbatim" items and explain why they expose INT4 damage better than multiple choice.
- Which layers stay out of INT4 by default, and why protect the embedding and output head before an arbitrary MLP?
- If the business says "a bit worse but faster is fine," which online metric proves it is no longer acceptable?

**Reasoning:** The goal is to explain "generic scores hold, copy tasks are already broken." The constraint is that an integer grid clips outliers and fine logits. Match format capacity to the task, then use mixed precision and domain calibration to protect the identifier path.

## SERVE-035. Quantizing the KV cache versus the weights: which bytes shrink, and where does each error show up?
**Answer:** Weight quantization compresses model parameters; KV quantization compresses attention state that grows with the request. They can be configured independently and affect different memory-access and error sources.
**Deep dive:** For KV quantization, watch scales, kernel support, long-context accuracy, and extra conversion overhead.
**Follow-ups:** Why does lower GPU memory not guarantee lower latency? Quantization can add conversion or scale-handling overhead; if the original bottleneck was not KV memory access, a capacity gain may not become a speed gain.
**Extended questions:**
- How do you use a long-context experiment and a high-concurrency experiment to separate KV quantization's quality impact from its capacity gain?
- When weights stay at original precision and only KV is quantized, how should you build an independent regression baseline?
**Reasoning:** First verify the current bottleneck and the quantization kernels, so a capacity gain is not equated with a compute gain.

## SERVE-036. 70B weights already fit INT8 on one 80GB GPU; KV is still BF16, and what is left only holds 8 sequences at full 4k. Peak traffic wants about 16. How many slots does storing KV in FP8 or INT8 actually buy? Which fails first—long-context exact retrieval or long-chain reasoning—and how do you gate and roll back?

**Answer:** Cut KV from 2 bytes/element to 1, so resident KV roughly halves; after runtime reserve and fragmentation, eight full 4k sequences usually buy only some extra ways—do not sign off on a clean double to 16. Quality drops first on **verbatim clause copy and “the k-th item”** in a long window. Fluent recent chain-of-thought is tougher, but the same chain cracks if it must reuse an early number. Canary by task slice, and let a replica flip KV back to BF16 without reversing weight quantization.

**Deep dive:** Illustrative ledger (use your 70B GQA layer / KV-head / head-dim): bytes/token ≈ 2 × layers × H_kv × Dh × element width. At 80 layers, 8 KV heads, Dh=128, BF16, about 320KiB/token; 8-way × 4k ≈ 10GiB, which on top of ~65GiB of INT8 weights already fills the card. FP8 or INT8 is about 160KiB/token, so those eight ways shrink to ~5GiB and the freed ~5GiB could theoretically hold exactly ~8 more full 4k sequences. But prefill and activation workspace grow with the batch, INT8 also stores scales, and paged blocks fragment—all out of the same headroom—so these usually cap sellable concurrency around 12–14, not 16; a tail longer than 4k must be planned at p95 length. FP8 has an exponent and is often kinder to K after rotary (heavier tails). INT8 typically needs per-channel or per-token scales or outlier channels saturate and attention scores clip. Neither is a free halving: without a mixed-width attention kernel, decode dequantizes before the dot product, so TPOT may not fall—you only bought slots. Failure order, same weights, KV precision only: needle lookup, clause-id copy, and multi-hop “the third number above” break first; short chat and decode that only needs the recent window last. That axis is not weight-quant math/JSON damage; do not recode already-written KV with a new global max mid-decode. Gate: freeze 100–300 prompts spanning full-4k exact cite, multi-step items with intermediate numbers, and short chat; canary 5%–10% on KV dtype only; watch sellable ways, OOM, citation exact match, and multi-step numeric agreement. Any slice red → whole replica back to BF16 KV, INT8 weights unchanged.

**Follow-ups:** Paper capacity is 16-way but TPOT already hits bandwidth at 14—do you still sell those slots; quantizing only V and leaving K in BF16, do you recover about half the slots or much less; in a rollback drill, how many minutes to drain in-flight FP8 sessions.

**Extended questions:**
- Write sellable-ways from bytes/token, target concurrency, p95 length, and reserve, and mark why 8→16 often does not fill.
- How do an exact-cite set, a multi-step number set, and short chat prove the regression is KV precision rather than weight quant?
- If KV dtype is its own flag, how do you bind it with weights, kernels, and max length so rollback is one pack?

**Reasoning:** The goal is concurrency from KV width, not another weight cut. Attention scores are sensitive to K/V error, and reserve eats the paper doubling. Compute real ways after the halving, canary with exact retrieval failing before local reasoning, and roll back only KV dtype.

## SERVE-037. The same 7B must run as a laptop-local assistant: sharded weights plus an external tokenizer and chat template on one side, a single mmap-able mixed-precision GGUF file on the other. Where do startup time, multi-process sharing, and quant metadata actually bind, and when is the conversion to one file worth it?

**Answer:** GGUF packs a versioned header, key-value metadata (architecture, vocab, merges, chat template, quant types), a tensor directory (name, shape, dtype, offset), and aligned payloads into one file. A runtime can map it by page so only touched layers fault in, and several processes can share the read-only pages. Sharded weights plus an external tokenizer fit training and cluster loads that stream tensors into HBM once, but startup opens many files and the vocab/template easily drift from the weight revision. Convert to one file for local, fast-start, mixed-quant serving; keep shards when the server already pours shards into HBM and needs hot-plugged extras.

**Deep dive:** Layout is magic+version → metadata → tensor info table → payloads aligned to a boundary (commonly a 32-byte class of alignment for SIMD and page-fault granularity). Alignment is one reason the format exists; dumping a serialized dict makes mmap and vectorized loads awkward. Self-containment means a CLI can point at one path: the usual silent failure is "weights are quant recipe A, vocab json is B, template is last month's" — a one-id tokenizer shift yields fluent but wrong text. Quant metadata lives at tensor granularity, so layers may use different integer schemes (8-bit or grouped 4-bit families common in that ecosystem). That is a file-format capability, not a promise that any scheme is lossless. Under mmap, RSS can look large while dirty pages stay small; the first token includes page-fault cost for the layers you actually hit, which helps CPU offload and partial load. Multiple assistant processes mapping one file avoid multiplying DRAM. Conversion is typically: read config, vocab, and shards → write metadata → optionally quantize per tensor → write aligned payloads; going back after quant is usually lossy. Tensor-parallel servers that stream layer slices, or that hot-swap adapters as separate files, are happier with shards. Treat versions and fields as mechanism, not as an unverified spec recitation.

**Follow-ups:** Why must the chat template live in the file rather than assuming the caller builds the prompt; why is overwrite-in-place unsafe after mmap; how is mixed precision expressed in the tensor directory, and what happens if the loader misses one dtype.

**Extended questions:**
- Compare working set on a 16 GB laptop for "read a full 7B FP16 pack into DRAM at start" versus "mmap + per-layer quant."
- If the vocab stays in an external file while weights are already in the single file, what class of "reads fluently but is all wrong" failures appear on mismatch?
- Why keep training checkpoints in a sharded format and convert only when publishing an edge bundle?

**Reasoning:** The goal is a local runtime that obtains weights, vocab, and template in one grab. The constraints are random disk reads, memory, and version alignment. One aligned mmap file solves start and sharing; training and cluster interchange stay sharded. Verify with start time, unique dirty pages, and one mismatch incident — not file count.

## SERVE-038. After INT4, chat scores barely move, but arithmetic and tool JSON break in bulk. How do you decide whether to restore higher precision on sensitive layers, grow the calibration set, or keep those requests off the 4-bit replica entirely?

**Answer:** Mean chat scores hide the tail. INT4 is often enough for fluency; error accumulates across layers on exact arithmetic and strict schemas. Slice first: do math, code, long context, and tool JSON all fail together? If the damage is brackets and numerals, try mixed precision (`lm_head`, first/last layers, norms stay wider) and calibration that covers those patterns. If the chain is already wrong in the middle, those routes should not hit the 4-bit replica—leave them on INT8/FP16 or unquantized weights. Do not try to rescue arithmetic by labeling more chat on a distorted 4-bit model.

**Deep dive:** Post-training quantization estimates scales and zeros (or equivalents) on a small calibration set. If that set is all dialogue, activation ranges miss long numbers and special tokens, and quantization noise lands on those channels. Illustrative, method- and model-dependent: `lm_head` and embeddings are extremely sensitive to token choice, so many stacks keep them wider; outlier channels in attention outputs and MLPs are what you protect. Math fails when an intermediate value is nudged and later steps write on the wrong number—fluent but unable to count. JSON and tools fail when braces, escapes, or enum values are swapped for a neighbor token. Action tree: (1) compare the same weights at higher precision to rule out a prompt or decoding-parameter change; (2) mixed precision plus a better calibration mix (formulas, JSON, tool traces in proportion); (3) if that is not enough, route math and tools to a wider replica and keep INT4 for chat throughput; (4) if you own training budget, quantization-aware training or a short recovery on key layers is possible, but ship on slices, not perplexity. KV quantization is a separate axis—do not A/B it with weight quantization. Ban a single average score; report exact match, JSON parse rate, and hidden number items. If the HBM you saved never became sellable concurrency and the fix is expensive, revert bit-width.

**Follow-ups:** Restoring only `lm_head` to higher precision fixes JSON but not math—calibration next, or routing? With a 128–512 example calibration set, how do you stop it from becoming all chat again? Does activation quantization or weight-only quantization usually break arithmetic first?

**Extended questions:**
- Build a slice table for chat, short extract, math, tool JSON, and 8k context, and write the minimum acceptable bit-width in each cell.
- After quantization, top-1 tokens are often replaced by neighbors—how do you see that in logits rather than in text similarity?
- INT4 chat and INT8 tool models share a card: how do you isolate HBM and scheduling so they do not steal each other’s KV?

**Reasoning:** The goal is to keep exact tasks correct; the constraint is that INT4 error is asymmetric between fluency and precision. Use a controlled comparison to separate “calibration or layer precision is insufficient” from “this task should not run 4-bit,” and route by slice instead of one bit-width for the site. Accept on parse rate and numeric exact match, not on a mean chat score declaring quantization a success.

## SERVE-039. You have one week and no retrain budget. Can post-training quantization get a 7B chat model to 4-bit production? If the product then asks for 2-bit, which capabilities crack first?

**Answer:** With one week and no retrain, the only path is post-training quantization (PTQ): estimate per-layer or per-group scales on a small calibration set, write the existing weights into a 4-bit codebook, and compare on chat, math, code, and safety-refusal sets. 4-bit with grouped scales (for example one scale per 64/128 weights) and protected outlier channels can be shippable for many 7B-class models, but only if the task set — not perplexity alone — agrees. 2-bit has about four representable values; the error is no longer “a little off.” Reasoning chains, arithmetic carries, and rare proper nouns break first. Without quantization-aware training (QAT) or heavier compensation, 2-bit should not be the production default.

**Deep dive:** PTQ does not backprop; wall time is a calibration forward (illustrative: hundreds to a few thousand samples) plus one weight rewrite, which fits frozen open weights. QAT quantizes the forward pass during training and uses a straight-through estimator so weights learn to live on the grid; quality is better, but it needs data and GPU time that a one-week freeze-the-eval schedule rarely allows. The shared 2–4-bit problem is dynamic range: a few large weights sharing one scale with the layer crush everything else toward zero. Grouping, rotations/transforms, and protecting critical channels move that error without retraining. 7B is more brittle than 70B because there is less redundancy. Quantizing activations to 4-bit as well hurts more than weights alone. Low-bit also needs a dedicated kernel or decode does not speed up. Illustrative, not a guarantee: 8-bit is often near-lossless; 4-bit plus a decent PTQ is acceptable for much generation; 3-bit is case-by-case; 2-bit is usually “needs QAT.” Flat perplexity with a falling business metric usually means a tail slot — format, tool JSON, multilingual — broke.

**Follow-ups:** A calibration set of about 128 generic documents misses which parts of a chat product’s distribution; given one week, do you run a layer-wise least-squares method or a channel-protection method first, and how do you A/B them; if 2-bit is applied only to attention or only to the FFN, which side becomes unusable first.

**Extended questions:**
- Shrinking groups from 128 to 32: how do you trade accuracy against extra per-layer scale storage?
- What signal says stop tuning PTQ scales and request a QAT run?
- After quantization, tool-call brackets start breaking while chit-chat still looks fine — which eval slice was missing from the ship gate?

**Reasoning:** The constraint is “no retrain + one week,” so PTQ to 4-bit first, and the task set decides the ship. 2-bit turns the problem from error into an undersized codebook; refuse it without QAT evidence. Accept on sliced tasks, not PPL alone.

## SERVE-040. Serving 70B, tensor-parallelize every layer across 4 GPUs versus 4 full replicas: who wins on TTFT, and who wins on cluster throughput?

**Answer:** Tensor parallel shards each layer's GEMM and attention heads across 4 GPUs, so one request's compute and memory drop by about 4× and TTFT/TPOT usually fall — if the AllReduce is cheaper than the compute you saved. Four full replicas have no in-layer communication and aggregate throughput ≈ ×4, but each replica still needs the whole weight file. 70B BF16 does not fit on one GPU, so the pure-replica plan is out immediately. Use tensor parallel when memory does not fit; use replicas when it does and you want throughput.

**Deep dive:** Column/row-split an MLP: `Y = SiLU(X W1) W2`. Shard W1 by columns so each GPU owns 1/4 of the inner channels and applies SiLU locally; shard W2 by rows and AllReduce the partial sums to recover Y. Attention is usually split by heads (1/4 of the heads per GPU) and the outputs are merged. A 70B hidden size of about 8192 becomes N=2048 at TP=4, so compute is ~1/4 and so are weights and head-sharded KV. Decode pays one or two AllReduces every step on a `[B, H]` activation. At B=1 that is tens of KB, but the cost is collective tail latency — hundreds of microseconds to milliseconds on PCIe — which can erase the compute win. So tensor parallel belongs inside a node at 2/4/8, not as a high degree across machines. Replicas run a full forward on each GPU, communicate nothing in-layer, schedule simply, and isolate failures; BF16's 140 GB must fit first, or you quantize first. A common hybrid is TP=2/4 inside the node for capacity and single-stream latency, plus copies across nodes for QPS. Higher is not always faster: at TP=8 the collective count stays the same but each GEMM is thinner, occupancy drops, and decode can slow down.

**Follow-ups:** Why decode fears tensor-parallel communication more than prefill does; how you shard when GQA has fewer KV heads than the parallel degree; with tensor and pipeline parallel both on, how many cross-stage transfers sit on one request's path.

**Extended questions:**
- Why is failing one GPU in a 4-way tensor-parallel group harder to fail over than failing one of 4 replicas?
- Can an AllReduce in this layer overlap unrelated work in the next? Why is that hard in decode?
- If you switch to expert parallel instead of tensor parallel, what does the AllReduce turn into?

**Reasoning:** Ask whether one GPU holds 70B; if not, pure replicas are not an option. If yes, trade “in-layer communication for single-stream latency” against “zero communication for linear throughput”: tensor-parallel inside the fast domain, replicas outside it for QPS.

## SERVE-041. Even INT4 leaves a 70B working set too large for one GPU. When should you shard the model across cards instead of pushing precision further or switching to a smaller model?

**Answer:** Sharding solves “the full working set does not fit on one device.” It is not a default accelerator. First exhaust options that keep the model intact: a smaller model that still hits quality, weight quantization, and smaller max context or concurrency to shrink KV. Only when quality or latency SLOs forbid further compression, and you accept cross-device communication plus operational complexity, should you split weights (and KV if needed) across devices. Shard too early and collectives at small batch blow the latency SLO; shard too late and you only OOM or reject.

**Deep dive:** Working set ≈ weights + KV + activations + runtime. 70B bf16 weights are about 140 GB and will not fit an 80 GB card; INT4 weights are about 35 GB, leaving tens of GB for KV. Many “does not fit” incidents are actually high-concurrency long-context KV — cap concurrency or quantize KV before sharding. When you do shard, typical cuts are by layer or by matrix dimension, or by MoE expert; each device keeps only a slice of parameters and uses point-to-point or collective communication to assemble activations or shards when that slice is needed. Illustrative communication: a matrix split pays a cross-card sync every layer every step, including every decode step; a layer split ships activations between stages and loses utilization to bubbles. Single-request latency often falls as you add devices (more compute) then rises when communication and bubbles dominate. That is the opposite of replicating a full copy on N cards: replicas do not reduce per-request memory, they only add throughput. Sharding optimizer state in training is a different decision; do not fold it into serving-time weight splits.

**Follow-ups:** INT4 already holds the weights but 32k context × 64 concurrency still OOMs — do you shard the model or the KV pool; on inter-node links around 10–25 GB/s, what does an 8-way split do to interactive decode; if neither quality nor latency can drop further, how do you use an eval set to choose 2-way sharding versus switching to 32B.

**Extended questions:**
- Putting only the embedding and LM head on a second card, leaving the middle layers on one card — is that a useful shard, or worse communication?
- After sharding, per-GPU utilization drops about thirty percent; how do you tell bubbles, sync waits, and missing compute-communication overlap apart?
- When should you refuse to shard and instead run the large model asynchronously offline, keeping only a single-card model on the live path?

**Reasoning:** Write the working-set formula and decide whether the wall is weights or KV. If quantization, admission control, or a smaller model removes the wall, do not introduce communication. Confirm “should shard” (not merely “can shard”) with single-request latency, communication share, and OOM rate.

## SERVE-042. You are shipping a minor inference-engine upgrade that also changes KV block size and scheduler defaults. What canary and replay gates do you put on throughput, VRAM, time-to-first-token, and same-prompt output drift? When greedy decoding is no longer token-identical, how do you tell numerical nondeterminism from a real regression and decide whether to roll back?

**Answer:** Canary the engine bundle (kernels + block size + scheduler defaults) as one unit, and replay with frozen prompts and a frozen concurrency mix. Hold four gates together: sustained throughput / in-SLO completion, KV and workspace VRAM, TTFT percentiles, and token sequences on the same prompts at `temperature=0`. If greedy is no longer byte-for-byte identical, do not roll back yet: measure logit gaps on near-tie tokens and task-level metrics (slots, refusals, schema). Roll the whole bundle back only when task metrics drop or VRAM/TTFT break the line. String inequality alone is not a regression.

**Deep dive:** Illustrative minor bump: KV block 16 → 64 tokens, `max_num_seqs` 256 → 128, default chunked-prefill flipped. Larger blocks change intra-page fragmentation and kernel tiling; the new scheduler changes batch-mates; both change GPU reduction order. fp16/bf16 add is not associative, so the last bits of attention accumulation drift and greedy flips when the top-2 gap is tiny. That is not a weight change, and it is not a question of how a paged block table allocates. Gates: (1) replay yesterday’s peak length mix; compare tokens/s and the share finished inside the latency SLO, not peak throughput alone; (2) VRAM: used KV, reservation, OOM rate — larger blocks often raise internal fragmentation and cut concurrency first; (3) TTFT p50/p95, split cache hit vs miss; (4) output drift: freeze 100–300 prompts, greedy-run old and new, score token agreement on mismatch positions. Discrimination: repeat each prompt N times on the new engine (illustrative N=5); if it already disagrees with itself, record “engine nondeterminism” before calling it a cross-version regression. Where old and new diverge and logprobs exist, treat `logp1-logp2` below about 0.05 (illustrative; calibrate to your dtype) as a near-tie numerical flip. Task gate: JSON parse, key-slot F1, refusal agreement — if those hold and only wording synonyms move, accept or pin RNGs and ship. A flipped number, tool name, or refuse/comply flip is a real regression no matter how close the logits. Rollback granularity is the whole engine bundle; do not revert block size while leaving the new scheduler behind. Do not use speculative decoding as the control (that is a different speed path), and do not make “did the block table save memory” the primary gate here.

**Follow-ups:** Greedy is token-identical at batch=1 and starts drifting at production batch sizes — do you still call that numerical; TTFT improved but fragmentation causes rare OOM — do you keep the throughput win or roll back; if replay omits the real prefix mix, which class of “scheduler default” regression do you miss.

**Extended questions:**
- How do you use a “near-tie flip share” table and a slot-F1 table to choose ship, watch under a cap, or roll the whole bundle back?
- Which single factor do you replay first, block size or scheduler defaults, to learn whether fragmentation or batch shape is hurting TTFT?
- Greedy already drifts and production temperature is 0.7 — do you still put token agreement in the gate, or keep only task-level metrics?

**Reasoning:** The goal is a revertible engine bump that can separate “reduction order changed” from “serving behavior broke.” The constraint is that block size and scheduling move both the numeric path and the queue shape, and greedy token identity was never a cross-kernel contract. So run four gates in parallel, classify drift with near-ties plus task metrics, and roll the bundle back only on a broken line. Acceptance is the task contract and the SLO, not whether two strings match exactly.

## SERVE-043. After you stop assembling operators at runtime and start compiling an engine, swapping to a different NVIDIA GPU architecture forces a rebuild. What does that compile step freeze in place, and why is the engine file not a portable checkpoint?

**Answer:** Compilation pins the graph to this card, this Tensor Core generation, this precision, and this parallelism cut: it fuses small ops, picks autotuned attention and GEMM kernels, inserts quantization scales, and plans workspaces for paged KV and in-flight batching. The artifact is kernel choices and shared-memory layout, not a portable weight container, so a different SM architecture, precision, or tensor-parallel width needs a rebuild. You gain fewer runtime kernel searches and fewer extra memory round-trips on that NVIDIA GPU; you pay build time, hardware lock-in, and a lag until new model structures are supported.

**Deep dive:** Typical path: load weights → pick precision (for example FP16 / FP8 / INT8 / INT4, depending on your compiler version) and sharding → build the engine → load it in the runtime or serving stack. Fusion commonly targets QKV plus attention, residual plus norm, and the small kernels around the decode sampler, to avoid writing intermediates back. Kernels are searched for the target GPU’s compute, shared memory, and Tensor Core generation; the best choice on generation A can be illegal or slower on generation B, so you cannot treat the engine as a “copy to any card” checkpoint. In-flight batching stays a runtime concern: compile owns the step kernels, the scheduler owns admit/evict. Boundary: a structure change or a new max sequence length needs a rebuild; replicas that share architecture, compiler version, and config can be distributed; this path does not apply off NVIDIA. Do not put an unverified speedup figure into a capacity plan; replay your own length mix and concurrency.

**Follow-ups:** If you only change max batch size and not precision, do you rebuild; does an FP8 build fail or silently fall back on a GPU without matching Tensor Cores; when engine builds live in CI, do you archive artifacts by GPU SKU or by machine label.

**Extended questions:**
- The same engine is loaded on two same-generation cards with different memory sizes; which workspace or max-concurrency limits will you hit?
- Which intermediate writebacks does fusion remove, and why does that make a ordinary profiler worse at attributing a single layer?
- A new open-source architecture must ship tomorrow and the compiler has no matching layer yet: wait, write a plugin, or serve with an eager engine first?

**Reasoning:** The goal is to use that GPU’s low-precision units and fused kernels; the constraint is reproducible deploys and rebuilds when hardware changes. Keep portable weights separate from the tuned executable graph and rebuild on card changes. Accept with TTFT/TPOT under the same traffic plus build time, not engine-file size.

## SERVE-044. You want twenty people on a private network to switch models with one command and call them through a compatible HTTP dialect. Who owns model pull, the recipe file, the chat template, and the actual matmuls—and at what concurrency should this local runtime give way to a dedicated serving engine?

**Answer:** Split four layers: a local daemon owns lifecycle and the compatible HTTP surface; a pull layer fetches by blob and caches on disk; a recipe file declares base weights, system prompt, sampling knobs, and chat template so one name means one behavior for the whole group; the real GEMMs and quantized kernels stay in the local inference library. Twenty people taking turns at one session each is usually fine. Once you have a dozen concurrent long-context chats, or you need paged KV and continuous batching to fill a GPU, replace the convenience wrapper with a dedicated serving engine instead of cloning this desktop runtime.

**Deep dive:** On “run this name”: the daemon checks the local cache → pulls by layer if missing → applies the recipe’s system prompt and template → probes hardware and places as many layers as fit on GPU, the rest on CPU → unloads after idle so a laptop is not pinned full. A compatible dialect only promises that message arrays and streaming fields work with common clients; it does not promise byte-for-byte tool-calling or logit-bias parity with a hosted API. The recipe’s job is to turn “the same 8B weights + different system prompts” into distributable names so nobody edits an unauditable local snippet. Hardware-probe failure must say “CPU mode / partial offload” out loud; silently running ten times slower than yesterday is not success. Boundary: if the intranet needs audit, tenant isolation, quotas, and high GPU utilization, this runtime lacks production scheduling—it is for developer machines, demos, and privacy-sensitive single-box trials. Pin a content digest on model updates; a tag that silently floats to another quant file without regression is a defect.

**Follow-ups:** If two people `run` the same 13B at once, does the daemon share one weight image or load two; the recipe pins temperature=0 and the client sends 0.8—who wins; how do you pick the idle-unload window so the first morning request is not a cold start and a 16GB laptop is not pinned all day.

**Extended questions:**
- The recipe changes only the system prompt; how do cache keys and public names stop teammates from thinking the weights changed?
- If the compatible dialect is missing a tool-calling field, do you patch it at a gateway or ban that client from talking to the daemon directly?
- Which concurrency and TTFT thresholds trigger a move from this local runtime to a cluster serving engine, instead of a gut feel?

**Reasoning:** The goal is low-friction local model switching and a shared dialect; the constraint is small hardware and a small group. Keep the convenience layer off the inference kernel, and change engines when people or concurrency outgrow single-box scheduling. Accept with concurrent sessions, unload counts, and whether the same tag was ever reused for different bytes.

## SERVE-045. Chat, embedding, and an overnight eval job share one GPU pool. At the chat peak the embedding service starts OOMing. How do you carve memory quotas instead of buying another row of cards?

**Answer:** Split device memory into a resident weight region and a request-grown KV/activation region. Give chat a hard cap (max concurrent sequences × max context) so its KV cannot eat the bytes the embedding weights must keep. Do not let embedding and eval share chat's growable cache: at peak, keep chat weights plus quota-capped KV resident, pin embedding in a separate process or MIG slice with a fixed few GB, and load eval off-peak then unload it. The usual root cause is not “too few GPUs” but failing to isolate expandable KV from weights that must stay pinned.

**Deep dive:** A card roughly holds CUDA context plus allocator fragmentation (often about 1–3 GB, depending on driver and allocator), each model's weights, activations, and KV. A 7B-class model is about 14 GB in bf16 and about 7 GB in INT8; chat KV is the peak variable. Illustrative: 32 layers, GQA with 8 heads, head dim 128, bf16 → K+V is about `2 × 32 × 8 × 128 × 2 B ≈ 128 KB` per token per request. One hundred concurrent 4k-context sequences is about 50 GB, enough to evict embedding weights on the same card. Mitigations in order of intrusion: (1) set `max_num_seqs` / `max_model_len` per model and reserve a non-borrowable KV pool; (2) keep hot models resident, unload cold ones (overnight eval) after use, and check free memory ≥ weights + one minimum-batch activation before loading; (3) share one base for many LoRA adapters; (4) if they must co-reside, cut physical memory with MIG or separate processes rather than hoping one process stays polite. The scheduler must reserve space for weights it is about to load before admitting more chat sequences; the reverse order is “KV already full → load embedding → OOM.” Break monitoring down per model (weight bytes, KV bytes, allocation failures), not just card-level used.

**Follow-ups:** When chat KV is already at quota, do you queue, truncate context, or evict the oldest session, and which SLA decides; how do you estimate peak activations for embedding at batch 64, and can they exceed its weights; if eval loads a larger checkpoint at 2 a.m., how do you guarantee it is gone before the morning chat peak.

**Extended questions:**
- Four 7B chat variants are one base plus different LoRA adapters; how many models should the memory ledger count?
- KV quantization can free space for embedding — why is it not a substitute for a hard quota?
- In multi-tenant serving, how do you stop tenant A's long context from taking down tenant B's embedding service?

**Reasoning:** Start from “KV grows, weights must stay pinned,” size the chat-peak KV, then choose isolation (quota, process, MIG, or off-peak). Accept the design when embedding OOM rate is zero, chat latency percentiles hold, and weight regions no longer cross.

## SERVE-046. A troubleshooting agent resubmits the system prompt, tool schemas, and the full trajectory on every step, and by step 12 time-to-first-token is already seconds. With a radix tree indexing KV, which prefixes hit automatically, and what happens if you insert a timestamp or shuffle message order?

**Answer:** The radix tree indexes token sequences by prefix: walk from the root along the overlap with the current request, reuse the KV pages already on that path, and prefill only after the fork. System prompts, tool schemas, few-shots, and unforked dialogue history usually hit; a per-step timestamp, a request id, or a reshuffled message order cuts the shared prefix at the first differing token and forces the rest to recompute. The tree evicts by recency, so under memory pressure an old prefix disappears and the “same” prompt misses on the next step.

**Deep dive:** The runtime treats in-flight requests as paths in the tree: a new request matches from the root, and hit length is how much prefill you skip. If steps 1–11 only append observations, step 12 is an extension of one branch and should pay only for the new observation tokens. Scheduling can prefer requests with deep hits so a hot prefix is not evicted. If the frontend describes branches and parallel calls as one program, the runtime can see which sub-calls share a prefix, which is stronger than treating every generation as an unrelated HTTP call. Constrained decoding can also skip schema-determined tokens with a compressed state machine; that is separate from tree hits—the tree saves historical KV, the machine saves constrained decode steps. Boundary: one-shot long documents with almost no shared prefix, or a system prompt that changes every step, degenerate the tree into one branch per request, close to ordinary paged caching. Do not store the answer itself in the tree; you reuse intermediate KV and still resample the output.

**Follow-ups:** If every step writes the current time into the system prompt, at which layer does the hit rate collapse; if eviction counts tokens versus requests, can a long-tail agent push out the hot support prefix; do deterministic tokens skipped by constrained decoding still need to be inserted into the radix tree.

**Extended questions:**
- The agent changes a tool argument at step 5 but the history bytes are identical; how deep does the tree still hit?
- Two requests share the first 3k tokens and differ at token 3001; who forks first, a block-level hash or a token-level radix tree?
- How would you use “mean hit prefix length / step index” to show that step 12 got slower from tree misses, not from a larger model?

**Reasoning:** The goal is that longer traces pay roughly incremental prefill; the constraint is left-to-right token identity. Draw the stable prefix versus the per-step delta and move volatile fields such as timestamps out of the prefix. Accept with hit depth and TTFT plotted against step count.

## SERVE-047. Production traffic is 60% multi-step agents that share a ~4k system prompt and 40% one-shot long summaries with almost no shared prefix. When you compare vLLM, SGLang, and TensorRT-LLM, which traffic features drive the experiment design instead of repository popularity?

**Answer:** Score prefix-sharing, input/output length mix, concurrency, hardware lock-in, and ops cost—not stars. On the agent slice, measure TTFT and useful GPU time after a radix tree or automatic prefix cache has absorbed the stable 4k prefix. On the summary slice, measure throughput and tail latency for long, non-overlapping prompts, where prefix reuse barely helps. TensorRT-LLM reaches the final only if you are already on NVIDIA, can compile per GPU class, and need that generation’s low-precision kernels. vLLM is the general default and model-coverage bet; SGLang is the programmatic multi-step and prefix-heavy bet. Let replay on your cluster decide.

**Deep dive:** Build two replays: set A puts the same system prompt and tool schema first and only appends the trajectory; set B swaps in a nearly disjoint long document each request. Record TTFT, TPOT, the fraction of completions that meet the latency target, KV occupancy, and compile or startup time. If one engine’s mean hit prefix on A is near 4k and another recomputes 4k every step, the gap shows up in the first token—do not average it away as tokens/s. Set B asks whether a long prefill stalls short work: some engines mix chunks, some lean on compiled large kernels, and A’s winner need not win B. Ops: who runs a new architecture first, whether upgrades force a rebuild, whether the team can debug a block table or a compile log, whether it fits the existing orchestrator. Hardware: non-NVIDIA drops the compile-to-engine path. All three move quickly; write the test date and versions and rerun the same replay next quarter. Do not plan capacity from an unverified public leaderboard.

**Follow-ups:** If 10% of set A rewrites the system prompt, how much prefix advantage remains; if set B becomes “eight questions against the same document,” does the ranking flip; FP8 on an H-class card looks strong but your eval is FP8-sensitive—how does a quality gate enter the comparison table.

**Extended questions:**
- With only a week, which traffic features and hardware constraints do you collect so you can skip a full three-way bake-off?
- A new model loads on only one of the three engines: wait for the others, or ship with a migration shim?
- How do you stop a synthetic short-prompt bench from making a prefix-oriented engine look identical to “no cache”?

**Reasoning:** The goal is stable agent TTFT and summary throughput on a real mix; the constraints are hardware and ops. Split “feeds on prefixes” from “feeds on long unique context,” then add compile lock-in. Accept with per-scenario SLO hit rate and a rerun date, not repository heat.

## SERVE-048. A 16GB laptop is asked to run a nominal 70B open-source checkpoint. How do you use parameter count and bit width to show it will not fit, and how do commodity-hardware engines use quantization and memory mapping to make the size class that *does* fit start up?

**Answer:** First compute weight bytes as `parameters × bits / 8`, then leave room for the OS, KV, and runtime. 70B is about 140GB at 16-bit, still about 35GB at 4-bit, and still around 20GB even at 2-bit, so a 16GB machine cannot host 70B—you pick a 7B/8B or 13B class instead. For a model that does fit, quantize weights to 4–8 bit, pack them in one file, map the file so pages fault in instead of reading the whole file at start, then use SIMD, threads, and optional layer offload to GPU so decode is interactive.

**Deep dive:** Sketch: 13B × 4 bit ≈ 6.5GB of weights, plus a few GB of KV and system, is a viable chat on 16GB; 70B × 4 bit ≈ 35GB, and even a clever mapping starts paging once the working set unfolds, so decode becomes unusable. Each decode step rereads the weights it needs and is memory-bandwidth bound, so fewer bits both shrink the footprint and raise how many parameters you can stream per second. A single-file format binds tokenizer, hyperparameters, and quantized tensors so the runtime does not reassemble raw shards. `mmap` charges physical pages only for layers the current step touches, so cold start need not wait for the whole model; the cost is a page fault the first time a layer is hit, which can hitch the first sentence on a slow disk. When offloading some layers to a GPU, the cut must fit in `GPU memory − activations − KV`; cut too aggressively and PCIe bouncing dominates. Throughput at many concurrent streams is not the design point: single user, offline, or edge. For tens of concurrent chats, switch to a serving engine. Low bit width hurts math and long-tail instruction following; regress on your task set, not on “it printed a token.”

**Follow-ups:** How does the working set of the same 13B quant file differ on unified-memory Apple silicon versus an x86 laptop with separate DRAM and VRAM; in a Q4 filename, which part of the scheme changes accuracy versus size; if you raise CPU threads past physical cores, does decode speed up or just fight for bandwidth.

**Extended questions:**
- On 8GB RAM running 7B, can an 8k context let KV eat the memory that quantization just saved?
- Which layers are worth putting on GPU first, and which stay on CPU if you care about time-to-first-token?
- How do you reject 70B with a one-page estimate of “weight bytes + expected KV + 2GB OS slack” instead of downloading and watching it swap?

**Reasoning:** The constraint is physical RAM, not a more impressive parameter label. Kill or admit with the bit-width formula, then apply quantization, mapping, and offload only to the admitted class. Accept on stable residency plus task regression, not on emitting the first token.

## SERVE-049. An on-phone assistant must rewrite SMS and summarize notifications inside about 6 GB of usable RAM and a roughly 3 W thermal wall, with only a weak uplink to the cloud. How do you cut model size, context window, and NPU/CPU fallback so you neither force a full-precision 7B on device nor send every request to the cloud?

**Answer:** On device, memory and heat come first; FLOPs come second. Pick a task-sized model for SMS rewrite and notification summary (often about 1B–3B, or a low-bit 7B only if the kernels actually run), and keep context to the current thread rather than the server's long window. Quantization, distillation, and a smaller KV (GQA, short window) are the reliable levers; an NPU graph is worth betting on only if every op is covered. Long context, low confidence, and hard multilingual cases go to the cloud when the radio is good; if the user refuses upload or the link is weak, local extractive fallback still has to work.

**Deep dive:** The bill is weights + activations + KV + OS/app. 7B FP16 is about 14 GB and is dead on arrival. A 7B at ~4-bit is roughly 3.5–4.5 GB of weights plus workspace, which is tight in 6 GB; a 2B-class INT8/INT4 leaves room for a 2k–4k window. KV at 2k tokens can still be hundreds of MB — cut the window and KV heads before chasing another half bit. Prefill's large matmuls prefer the vendor NPU/GPU delegate; decode is a weight-bandwidth job, and if NPU launch is heavy, batch-1 stepwise generation may be steadier on CPU. A single unsupported op (some RoPE or GQA variant) can bounce the whole graph to CPU and blow both the 3 W and the latency budget. Energy-wise, emitting one token often rereads most weights; the product metrics are joules/token and thermal throttle, not lab tokens/s. Keep prompts short and stop conditions strict — "two bullets" saves more than another quantization tweak. Hybrid: a tiny on-device classifier or rules keep rewrite/summary local (privacy, offline); mailbox-scale retrieval or low-confidence cases go to the cloud. The UI must not block on a cloud timeout — time out to the raw notification plus "could not summarize." Quality is 50–100 real SMS/notification items for garbled Chinese, truncation, and invented facts; do not quote unverified on-device leaderboard scores. After thermal throttle halves frequency, cut max output length before swapping models, so you do not scramble mid-session engine state.

**Follow-ups:** When frequency halves, do you cut output length or switch models; how do you fall back gracefully if the NPU lacks one attention variant, without failing the whole session; if the user disables upload, how is the entire cloud path killed in config.

**Extended questions:**
- Build a decision table for a low-bit 2B, a low-bit 7B, and a cloud-scale model across memory, power, weak radio, and privacy.
- If context drops from 4k to 1k, what does notification summary lose, and how does extractive preprocessing put sender and time back?
- On-device serving almost never continuous-batches; why must you still recycle KV instead of pinning max_len?

**Reasoning:** The goal is to finish frequent short tasks inside the RAM and thermal wall. The constraints are that a full-precision 7B does not fit and a weak radio makes the cloud unreliable. Choose a small model, a short window, and a quant the device can run; leave the tail to the cloud; hold quality with a tiny on-device set against garble and hallucination.

## SERVE-050. The same cluster must stream live chat and finish ten thousand contract reviews before dawn. Why can't both use one synchronous long-lived HTTP connection, and what state must the async path add?

**Answer:** Chat must stream tokens in seconds while the caller holds the connection. Each contract may take minutes; a sync path dies on gateway timeouts, connection count, and naive retries. Contracts should go submit → job id → queue → worker → durable store → callback or poll. The async path needs at least a state machine, an idempotency key, a visibility timeout, retries with a dead letter, result TTL, and cancel. Otherwise you only dropped work into an unowned queue.

**Deep dive:** Sync inference binds the connection to one generation. It fits interactive work whose TTFT and TPOT are under an SLO and whose tokens must be pushed one by one. A burst can only be rejected or scaled; you cannot pile up ten thousand open long connections first. Async inference returns a job id immediately, generates in the background, and lets the caller poll. Overnight batch can also fill the GPU with a larger batch and optimize throughput instead of inter-token smoothness. Minimum states: `queued / running / succeeded / failed / cancelled`. `running` needs a lease so a crashed worker's job can be picked up after expiry — otherwise one contract is reviewed twice or never. Retries must dedupe on the same idempotency key: generation is not freely replayable; a second run can emit different text and burns twice the GPU. Persist results in object storage or a database with TTL; a failed callback retries delivery and does not rerun the model by default. Split queues or even pools so a contract's long prefill cannot wreck chat SLO.

**Follow-ups:** If a sync chat disconnects mid-stream, how do you settle occupied KV and billing; if a user cancels a job that is already running, how do you guarantee the GPU sequence is actually freed; if all ten thousand jobs arrive in one minute, does backpressure hit admission or workers.

**Extended questions:**
- Should contract review stream partial results, or deliver once at `succeeded`?
- The sync API times out at 60 seconds while the model is still decoding; what duplicate side effects does a client retry create?
- How do you serve sync and async from the same model replicas without letting batch fill every slot?

**Reasoning:** Choose the interaction from latency magnitude and connection hold time: second-scale streaming stays sync; minute-scale batch becomes a job. Async correctness comes from the state machine and idempotency, not from adding a message bus. Accept the design on chat timeout rate, contract completion rate, and duplicate-execution count.

## SERVE-051. When a client aborts, how do you prove the engine stopped scheduling and returned that request's KV?
**Answer:** Propagate the client cancel to the gateway and the inference engine, stop scheduling, and release that request's KV and other resources; record the cancel-to-release latency, and verify the disconnect and timeout paths.
**Deep dive:** Cancel does not automatically undo external tool side effects that have already occurred, and a shared cache is not necessarily evicted immediately.
**Follow-ups:** After the client drops the stream, the GPU is still busy—how do you localize it? Follow the request ID through gateway cancel propagation, engine scheduling, and resource-release events; do not infer that compute has stopped from connection close alone.
**Extended questions:**
- How do you test that billing, logs, and resource reclamation stay consistent when cancel and normal completion happen concurrently?
- When a shared prefix cache exists, how do you distinguish releasing a request's reference from evicting cache blocks that other requests still use?
**Reasoning:** Trace the same request's cross-layer lifecycle, and distinguish output stopping, compute stopping, and resource reclamation.

## SERVE-052. The support page must render tokens as they arrive. The user hits Stop while a tool-call JSON is still unclosed. Which increments may paint immediately, which must wait for a complete event, and how does cancel reach the inference engine?

**Answer:** Natural-language deltas that the user is meant to read may paint immediately. Tool names, argument JSON, and any side effect must wait for a complete frame that parses and passes schema plus ACL; a half JSON is neither painted as a “command” nor sent for execution. Cancel enters the gateway from the browser `AbortSignal` and becomes an abort of the inference session: the engine stops decode and frees KV. The app also drops any unexecuted partial tool call and marks already-painted text as user-aborted, rather than archiving it as a finished answer.

**Deep dive:** Split the event stream by type: `text-delta`, `tool-call-start`, `tool-args-delta`, `tool-call-end`, `error`, `done`. The UI auto-renders only `text-delta`; the tool pane may show “filling arguments” without displaying unclosed JSON, so a partial argument is not treated as fact. The executor fires only on `tool-call-end` after `JSON.parse` succeeds and fields pass the allowlist. Safety: low-risk chat can paint per token; refunds, medical advice, and outbound mail should flush after a sentence or a fixed token window through a classifier—trade a little perceived speed for a chance to block. Mid-stream failure sends `error`; the client freezes painted text and marks it incomplete, and must not treat a dropped connection as “the model finished.” Cancel path: client closes the reader → gateway sees disconnect → `abort(request_id)` on the engine → confirm the concurrency slot is free. Closing only the UI without abort leaves billing and KV running. Streaming does not shorten total generation time; it changes time-to-first-character and cancelability. Total time is still output length × TPOT. After the stream, run citation/schema checks for the archive and the ticket; do not block already-shown low-risk text, but high-risk conclusions can show a “generating” placeholder until the check. Reconnect with `Last-Event-ID` or a session cursor so you neither recompute the whole answer nor replay a tool that already ran.

**Follow-ups:** The user hits Stop after a funds-inquiry tool already ran—what do you roll back and what do you keep? A sentence-level safety window fights the TTFT SLO—which one yields? The client sees out-of-order or duplicate deltas—how do you dedupe?

**Extended questions:**
- Give pseudocode for handling `text-delta` versus `tool-args-delta`, and mark the step that must not have side effects.
- After cancel, how do metrics separate “user abort” from “model stop” so error rate is not inflated?
- If the perceived-latency metric becomes “first sentence that carries a citation,” how do streaming policy and the safety window change?

**Reasoning:** The goal is perceived speed, cancelability, and no execution of half actions. Tool arguments are illegal for most of the stream, and cancel that does not reach the engine keeps billing. Paint text incrementally, wait for complete tool events, and send abort to the engine. Accept when Stop produces no further token charges and no unfinished tool runs.

## SERVE-053. A GPU replica needs 40–90 seconds from process start to serving the first 7B request, but autoscaling still adds machines when GPU utilization exceeds 70%. The peak queue explodes first and new replicas idle later. How do you change triggers and the warm pool so you scale out on queue and SLO, and scale in only after sustained low load?

**Answer:** An LLM replica becomes Ready slowly: load weights, create context, warm kernels — often tens of seconds. Scaling on GPU utilization is late and noisy; decode is frequently bandwidth-bound, so SM% can sit near 40% while the queue is already long. Scale on queue wait, live tokens/KV watermark, and TTFT SLO burn, and keep a warm pool of already-loaded replicas. Scale in with hysteresis, drain in-flight generations, and never go below the warm floor, or you will load, unload, and load again.

**Deep dive:** Signals that work: arrival rate × percentile service time → required concurrent slots; queue depth and its derivative; KV occupancy (a full KV is hard capacity even when SM is low); separate pools if prefill and decode are split. Signals that lie: SM utilization, raw QPS that ignores token sizes, gateway CPU. If T_ready ≈ 1 minute and a spike lasts ~3 minutes, you must start a replica T_ready before the SLO breaks, so combine scheduled/predictive scale for office hours with a reactive term on queue derivative. Illustrative: 5 req/s and 20 s mean generation need about 100 in-flight slots; at 16 slots per replica that is ~7 busy plus warm standbys. The warm pool holds N_min loaded replicas, weights on local disk, and marks Ready only after a few dummy generates — "process is up" is not "first request compiled." Interactive traffic follows TTFT/ITL; summarization and embeddings can scale on backlog age, even to zero. Scale-in must wait for streaming requests to finish (often tens of seconds) or you cut live connections. The utilization rule fails exactly as in the prompt: the peak already queued before load starts; after load the peak is gone; the new replica idles and is removed; the next peak pays the same tuition. Do not hook scale on temperature or chassis power — heat can be a room problem, not traffic.

**Follow-ups:** Should you scale out when KV is 90% used and SM is 35%; on scale-in do you migrate, drain, or cut streaming requests; how many dummy generates make a replica Ready.

**Extended questions:**
- Write "replicas ≈ ceil(arrival rate × service time / concurrency per replica) + warm" and explain why service time should be a percentile.
- How do scheduled and reactive scale stack so the morning peak and a news spike do not double-hit.
- Why is hooking scale-out to GPU temperature or whole-box power almost always a misfire?

**Reasoning:** The goal is to hold TTFT when bring-up is slow. The constraint is that utilization lags and capacity is counted in tokens and KV. Scale early on queue and watermarks, cover T_ready with a warm pool, and use hysteresis plus drain to stop flapping.

## SERVE-054. Policy flips on the hour, about 40% of FAQ keys expire at once, and 70B prefill saturates. How do you dual-buffer warmup (write new keys early, keep old keys read-only until the switch second) and rate-limit invalidation fan-out so you neither sell last week’s policy as the right answer nor turn the switch second into a full cold start?

**Answer:** The hour is not “delete 40% of keys and let traffic refill them.” It is a keyed namespace cutover with a deadline. Before the switch second, write hot FAQs into the new key space under the new policy version; the read path still hits only old keys. On the hour, flip the read pointer to the new space so old keys become invisible to users. Whatever was not warmed may miss, but 70B prefill refills get a fan-out cap; extra FAQ waits in queue instead of entering the engine together. Old policy is not a correct answer after the hour, and 00:00 does not become a cluster-wide cold prefill.

**Deep dive:** FAQ hits are about 40% of requests. When policy version goes `v` → `v+1` and keys carry the version, 40% of keys miss in the same second. The 70B must prefill those questions again (system prompt plus the new policy text is often thousands of tokens), the continuous-batch prefill budget is consumed by simultaneous refills, and chat decode stalls with it. Dual buffer: from T−Δ a background job generates the top questions under `v+1` (or only prefills prefix KV) into the new space; a write failure must not copy `v` answers across. Until T the read path is pinned to `v`, even if the new space already has values, so a grey zone cannot mix two policies. At T you only flip a pointer — cost independent of key count. Fan-out cap: after the flip, concurrent refills (for example at most N 70B prefills) are bounded; remaining FAQs wait in a “must generate with v+1” queue, or non-hot FAQs generate once under a rate limit without caching. Returning `v` bodies is forbidden. Choose Δ and coverage from history: if 80% of the 40% hits sit on the head keys, warming the head cuts switch-second misses from 40% to about 8%, and N refills drain the tail. Watch separately: new-key warmup completion, post-flip reads of old keys (must be 0), 70B prefill queue height in T±1 min, chat TPOT. Boundary: if 10% of tenants go `v+1` early, split the key space by tenant; do not flip the global pointer early. Warmup must use the same model and sampling knobs as production, or the new keys are a cache of someone else’s answers. Physical delete of the old space can be async after T; the read path must not see it.

**Follow-ups:** Warmup coverage is only 50% — how do you size fan-out N from 70B prefill tokens/s and expected post-flip miss QPS; the pointer flipped while a stream is halfway through a `v` answer — finish the old policy or cut and restart; does warmup store full answers or only policy-prefix KV, and how does that change 70B pressure at the switch second.

**Extended questions:**
- Draw read pointer, write pointer, and the 70B prefill queue at T−Δ, T, and T+1 min.
- Why does “set TTL=0 on 40% of keys on the hour and let them refill naturally” almost always saturate prefill even when every key field is versioned correctly?
- Warmup itself needs the 70B — how do you keep it off daytime chat card-hours and still finish inside Δ?

**Reasoning:** The goal is to sell only the new policy after the hour without a 40% simultaneous miss storm filling 70B prefill. The constraint is that old answers are illegal after T and refill capacity is finite. Dual-buffer writes early and collapses the read cutover to one pointer flip; a refill concurrency cap absorbs the unwarmed tail.

## SERVE-055. Behind one gateway you have a cheap classifier model, an expensive reasoner, and a human path for high-risk work. Keyword rules miss; embedding nearest neighbors send “cancel the order” and “cancel the subscription” down the same pipeline. How does the router hold down both misroutes and cost?

**Answer:** Build a hybrid: rules intercept high-risk intents first, a classifier picks the default lane, and low confidence or a conflict escalates—do not route on embedding similarity alone. Refunds, legal, medical, and account-deletion keywords plus account state go to the high-risk or human lane, not to the cheap model. “Cancel order” versus “cancel subscription” is decided by slots (object type, amount, time window), not by sentence vectors. The router logs expected cost, confidence, and whether it escalated; misroutes are mined from user corrections and downstream failures. Jumping up to a stronger model is allowed; silently dropping from the human lane is not.

**Deep dive:** After auth and tenant binding, extract intent and slots. The rule layer owns a small set that must be stable; everything else goes to a small classifier or light model that emits a lane and a confidence. Vector search only answers “does this look like a past ticket of class X,” with per-class thresholds; open chit-chat should not be forced onto the expensive model. Cost model: FAQ to the cheap lane, multi-step reasoning to the expensive model, high risk to a human or to the strong model with mandatory citations. Misroute cost is asymmetric: sending account deletion to a chit-chat model is far worse than sending weather to a costly model, so risk classes optimize recall and cost classes optimize precision. The classifier call is short-timeout; on failure the safe default is escalate, not downgrade. Refresh a confusion matrix from gold sets and live samples, watching “should have been human.” Keep routing prompts versioned apart from task prompts so a copy change does not silently retune the split. Boundary: a novel intent with no class goes to an observe bucket, not the nearest neighbor.

**Follow-ups:** Confidence is 0.51—do you escalate to the expensive model or ask a clarifying question; two “cancel” sentences sit at 0.9 vector similarity and slots are missing—what is the default lane; if the routing model itself is rate-limited, what is the gateway’s safe default.

**Extended questions:**
- Name at least four intents that must stay on the rule layer (no vectors only) and state the business cost of a misroute.
- If the cheap lane’s success rate is falling, how do you raise the escalate fraction without blowing the bill?
- How do “should-have-been-human count / average cost per request” as a pair prove the router improved, rather than the cheap-lane share alone?

**Reasoning:** The goal is to place high-risk traffic correctly under a cost cap; the constraint is that similar sentences can mean different backend actions. Rules cover asymmetric cost, slots separate look-alike intents, the classifier handles the long tail. Accept with a confusion matrix paired with spend.

## SERVE-056. The engine is already decoding, but the browser paints nothing until the full answer; Chinese streams sometimes show U+FFFD. From per-token generation to the screen, which hop is buffering, and to what granularity should multi-byte characters that span tokens be buffered before send?

**Answer:** Each decode step emits one token (or a small group); streaming means detokenize and push the increment immediately. A browser that waits until the end usually sits behind a proxy, gateway, or framework that coalesced the HTTP body—not a model that is “still thinking.” U+FFFD in Chinese means UTF-8 was cut mid-code-point: a BPE token is not a complete character. The server must buffer until a valid code point (better, a full grapheme cluster) before writing an SSE or WebSocket frame.

**Deep dive:** Path: sampler emits token ids → detokenize to bytes → optional safety window → write SSE as `data: {"text":"..."}\n\n` (or a binary WS frame) → gateway / load balancer / reverse proxy → the browser EventSource concatenates. Proxies such as Nginx default to `proxy_buffering on` and wait until the backend engine finishes or the buffer fills; turn that buffering off, disable application-level gzip coalescing on this stream, and set the read timeout to generation scale (tens of seconds to minutes) or the proxy will hang up first. TTFT is time to the first printable increment, not a full `Content-Length`. Detokenize: some tokens are half of a three-byte Chinese character or an English word piece; `decode(errors='strict')` per token raises, `errors='replace'` writes U+FFFD. Keep a byte buffer, decode through the last complete code point, and hold remainder bytes for the next token. Do not flush every N tokens—N can still split a Chinese character. End with an explicit terminal event (for example `data: [DONE]`) and a `finish_reason`. Cancel must travel from TCP / AbortSignal to the engine, stop decode, and drop KV; otherwise the buffer “looks stopped” while the GPU keeps running. If review wants a full sentence, delay flush to a sentence-final punctuation—that is a product choice and must not be confused with accidental proxy buffering.

**Follow-ups:** The same API streams when you talk to the engine directly and becomes one-shot behind the company gateway—which headers and proxy switches do you inspect? When tool-argument tokens stream out, should incomplete JSON go to the browser? SSE is coalesced by a middlebox on mobile—when do you switch to WebSocket?

**Extended questions:**
- Write at most 15 lines of detokenize-buffer logic: input is token byte slices, output is Unicode safe to paint.
- How do “time to first byte” and “time to first complete Chinese character” tell proxy buffering from character buffering?
- Is streaming billed on engine tokens or on characters sent, and how is a mid-cut stream accounted?

**Reasoning:** The goal is user-visible latency near TTFT and no illegal UTF-8. Token boundaries are not character boundaries, and HTTP middleboxes coalesce by default. Rule out proxy buffering first, then flush on code points at the server. Accept on time-to-first-increment and sampled streams with no replacement characters.

## SERVE-057. Behind the gateway you have an 8B and a 70B. How do you send most traffic to the 8B without silently downgrading contract review to the small model — and how is that different from load-balancing replicas of one model?

**Answer:** A router chooses which model; a load balancer chooses which replica of the same model. Pin hard work — contract review, long-context reconciliation, high-risk tenants — to the 70B (or to a human queue). Send the rest to the cheaper 8B, and escalate on abstention or low confidence. Do not stuff a contract into the 8B because a GPU is free. A silent downgrade is a routing incident, not an elasticity win.

**Deep dive:** Infrastructure-level routing sits after auth and quota and before a concrete inference engine. Inputs are request features (task type, length, tenant policy, each model's health and queue, cost budget); the output is a model id and version, which that model's load balancer then maps onto a replica. Implementations are rules (path, labels, input-length thresholds), a small classifier, or a cascade (8B first, then 70B on low confidence or an abstain template). Track misroutes as their own series: fraction that should have been 70B but hit 8B, extra latency from escalation, quality gap on shadow traffic. Peak degradation may only hit classes marked degradable, and must be visible in response metadata, not only internal logs. On health-check failure, fail over to a healthy 70B replica or fail explicitly — do not automatically switch to 8B; that changes capability, not machine. The routing key should also carry “is a weak model allowed for this task” so it does not fight cache and safety policy. The ceiling on cost optimization is the support or compliance loss from a misroute.

**Follow-ups:** How do you calibrate an 8B “I am not sure” so it is fit to trigger escalation; if the routing classifier itself dies, is fail-safe all-70B or all-8B; how do you constrain “minimize token cost” and “minimize complaints” at the same time.

**Extended questions:**
- The first two turns of a conversation used 8B; the third must quote the contract — can routing escalate mid-thread and keep history?
- How would you use an offline labeled set to estimate the exchange rate between extra 70B calls and missed bad cases?
- With multiple vendors, routing also sees region and data residency — how does health then degrade?

**Reasoning:** Separate “change capability” from “change replica,” draw the non-degradable set from task risk, and spend the remainder on a cascade. Accept the design on misroute rate, 70B share, and quality of non-degradable tasks — not on average GPU cost alone.

## SERVE-058. The gateway round-robins request count across three identical GPUs; one fills KV while the others sit idle, because some turns carry an 8k history and others are a single greeting. How do you change load balancing to route on in-flight tokens, KV watermark, and prefix affinity instead of equalizing connections?

**Answer:** What LLM serving is short of is GPU time times HBM (especially KV), not request count. HTTP round-robin stacks long sessions that happen to arrive together onto one card and sends greetings to the other two. Pick an instance from replica-exported live tokens, free KV blocks, and queue wait, and pin multi-turn sessions or a shared system prefix to the card that already holds that prefix cache. Affinity must be soft: if the target card is KV-full or unhealthy, take a cache miss rather than stall. Unhealthy replicas — high errors, stuck decode, OOM — come out of rotation without waiting for TCP death.

**Deep dive:** Cost(request) ≈ c1×prefill tokens + c2×decode tokens; KV ≈ bytes per token × live length. Continuing an 8k history can be tens to a hundred times a 20-token greeting in prefill alone; three-way round-robin equalizes arrivals, not work. Replicas should export KV used/free blocks, current batch token budget, queue wait, and whether a given prefix is likely hot — the gateway should not guess. Consistent-hash on session id or a frozen system prompt keeps cache hits local. This is same-model instance selection, not picking a different model by difficulty. Too much stickiness creates a hot key (power users); cap sessions per replica and rebalance when idle. You may intentionally pool very long context versus short turns, but do not fully split short and long without dedicated hardware or both sides pack batches poorly. Health: a replica can accept TCP at 95% KV; treat "resource exhausted" as a retryable 503 to the next card; a 500 from a crashed kernel must circuit-break, not get the same retry storm. The decision is at the first packet of each turn, not forever at stream-connect time — as a multi-turn context grows, rebalancing must stay legal. Thundering herd: every new session seeing "the emptiest card" will fill it together; break ties at random or with in-flight credit.

**Follow-ups:** When prefix affinity and the target card's KV watermark conflict, who wins; how do you stop the current emptiest replica from being flooded by simultaneous new sessions; on a long-lived stream, do you balance the connection or each user turn.

**Extended questions:**
- Take three requests with 20 / 800 / 8000 prefill tokens and contrast round-robin versus assignment by estimated prefill+KV.
- Session stickiness raised prefix hits but created a hot key; which metrics decide whether to rebalance the hash ring?
- Why must the gateway retry and eject differently for a 503 "KV full" versus a 500 "kernel crashed"?

**Reasoning:** The goal is to spread work and reuse prefixes, not to spread connection counts. The constraint is highly skewed request cost plus cache locality. Replicas publish watermarks; the gateway routes on capacity plus soft affinity; different status codes separate "full" from "broken."

## SERVE-059. Before the morning peak you must scale a 13B from 2 replicas to 12, and pulling the weight image from the registry once takes 40 s. How do you build node-local / site caches and incremental layers, and which metrics prove the cold start moved from “fetch weights” to “install into the GPU,” so first token lands inside 2 s without changing the scaling trigger?

**Answer:** The trigger can still add replicas to 12 on the old curve; the new replica’s critical path must no longer include a 40 s registry pull. Make the weight image a node-local hit, a second-hop site distribution, and incremental layers that split the runtime base from the weight layer, so image fetch drops to seconds or zero. Prove it with spans: `registry_fetch` falls from about 40 s to near 0, and `h2d_weights + first_forward` become the new dominant terms and together fit in 2 s. If fetch is still on the critical path, the cache is not done.

**Deep dive:** 13B BF16 weights are about 26 GB. A cold start used to be: pull 26 GB through a shared egress (40 s matches roughly 0.6–1 GB/s remote) → unpack layers → process up → copy tensors into HBM → first prefill. Rank optimizations by hit distance. (1) Node local: a node that already ran this digest has the layers or a separate weight volume; later `fetch=0` and you only pay disk→HBM. At several GB/s of local NVMe, 26 GB is a few seconds, and a warm page cache approaches a memory copy. (2) Site cache: the first machine may still pay remote once; the other nine take from a site mirror or peer distribution so twelve replicas do not stampede the registry. (3) Incremental layers: CUDA/runtime base images are pre-seeded across the site; the replica image is a recipe plus a mount to the local weight volume. A weight update that touches a few layers syncs the delta, not another full pack. Leaving the trigger unchanged means “when and why you go 2→12 stays”; what changes is Ready: weights in HBM and a first short forward completed, not merely container Running. Prove with the same spans: `registry_fetch`, `local_or_dc_cache_hit` (hit rate, byte source), `weights_h2d`, `first_kernel_or_graph`, `ttft_after_ready`. Success: before the peak, twelve replicas show `registry_fetch` p95≈0 and `weights_h2d + first_forward` p95 around 0.5–1.5 s (illustrative: 26 GB on a fast host-to-device path can be under 1 s, plus a small prefill), so first token fits in 2 s. Failure: high hit rate but H2D still on a slow path, or every start recaptures a full graph without warmup — then warm the install, do not retune the scale threshold. Boundary: weight volume and image digest must share one checksum so a local hit cannot be an old file. The first replica on a brand-new node still pays a cold pull; expand by admitting nodes that already carry cache, or keep that first copy out of the 2 s SLO capacity.

**Follow-ups:** Twelve replicas pin the site cache at once — does the cache become a second registry; an incremental layer only refreshed a 2 GB adapter — how do you prove you did not pull the 26 GB base again; Ready did H2D but no dummy generate — why can the first real request still miss 2 s.

**Extended questions:**
- For a 2→12 event, list each replica’s byte source (remote / site / local page cache) and the expected `registry_fetch`.
- Why does baking weights into the container layer make every system-library bump re-pull 26 GB, and how does a local volume cut that coupling?
- Without changing the trigger, how do you gate a release on “cache hit rate × H2D percentile” so someone cannot disable the site mirror and still call 2→12 safe?

**Reasoning:** The goal is a 2 s first token. The constraint is that the trigger cannot move and a remote 26 GB pull cannot fit in 2 s. Take fetch off the critical path and use spans to prove the dominant term is now install-to-GPU; if install still misses, optimize H2D and the first forward, not when you scale.

## SERVE-060. The dashboard shows GPU SM utilization at 30%, yet chat p99 jumped from 800 ms to 4 s. In what order do you split queueing, prefill, decode, and memory jitter so you do not reach for quantization first?

**Answer:** Split the 4 s into queue wait, prefill, and stepwise decode; do not stare at one end-to-end number. SM at 30% means the card is not full, so quantization or a new kernel is rarely the first cut — requests are more often stuck on KV reservation, head-of-line blocking, CPU tokenize/schedule, or replica imbalance. Only after the split shows the compute step itself is both slow and idle do you go to kernel-level profiling. Quantizing first perturbs quality and a variable you should not have touched.

**Deep dive:** Suggested order: (1) timestamp enqueue, schedule start, first token, and later tokens per request to get queue, TTFT, and inter-token time. If 3 s of the 4 s is queue, inspect queue depth, per-tenant in-flight, and whether you are waiting for KV blocks rather than SMs. (2) Inspect KV occupancy, allocation failures, and prefix-block evictions: when the pool is full or fragmented the scheduler stops issuing new sequences and SMs idle — the classic “low utilization + high latency” pair. (3) Inspect batch-size histograms and per-step prefill/decode duration. A batch stuck at 1–2 with a cheap decode step is an arrival-rate or gateway problem; a single step that contains a huge prefill is head-of-line blocking — those few steps may saturate SMs while the rest of the window is idle, so a 30% average lies. (4) Only then use engine traces or system sampling on kernels: whether prefill GEMMs are fed, whether decode is HBM-bound. Keep TTFT and inter-token percentiles, throughput, SM and HBM, KV-block use, batch, queue wait, cancels, and OOMs on the board. Profiling must separate prefill from decode; their bottlenecks often oppose. When utilization is low, chase scheduling and memory before “not enough FLOPs.”

**Follow-ups:** Queue time is short but TTFT is still 4 s — what do you cut next; SM is 30% while HBM bandwidth is already maxed, is that still “idle”; how do you prove in a postmortem that the spike was KV allocation failure rather than a larger model.

**Extended questions:**
- Why can GPU sampling alone, without request-level timestamps, almost never explain 800 ms → 4 s?
- Safety filters and tool calls sitting outside the decode loop will pollute which metric into “the model got slower”?
- How would you design an on-call panel that shows queue vs compute vs memory in thirty seconds?

**Reasoning:** Treat low SM plus high p99 as a scheduling or memory problem first. After request-level splits rule out queueing and KV wait, profile the compute step. Quantization is a tool for when compute or memory is already saturated, not the first hypothesis here.

## SERVE-061. Online 13B chat is about 80% prompts ≤512 input tokens and 20% 8k-class RAG. After you write a global TTFT p99 of 800ms, long prompts page constantly and on-call never sees a real slowdown on short chats. How do you bucket TTFT/TPOT by input length, and set error budget plus burn-rate alerts?

**Answer:** Write latency SLOs as **bucket × quantile**, not one mixed p99. Short bucket (illustrative: input ≤512) TTFT p99 ≤ 800ms and TPOT p99 ≤ 40ms. Long bucket (illustrative: input 4k–8k) gets its own wider TTFT (for example 2–3s, from your prefill), while TPOT stays a per-step gap, not whole-response wall time. Error budgets are per bucket: 99.9% over 30 days on the short bucket is about 0.1% budget. Page on fast-burn short windows and slow-burn long windows; long-bucket misses must not debit the short-bucket budget, or 8k RAG drowns short-chat pages.

**Deep dive:** Under mixed traffic a global p99 is almost always the shape of long prefill, not a slower GPU: even “healthy” 8k calls often sit at hundreds of milliseconds to seconds of TTFT and already cross an 800ms short-chat line. Bucket on **tokens actually sent to the model** (system + history + retrieval + this turn), not characters and not output length—output length belongs in a separate whole-response or TPOT×N report. Illustrative SLOs (replace with cluster replay): S0 input <256, S1 256–1023, S2 1024–4095, S3 ≥4096; S0/S1 align to interactive 800ms TTFT; S2/S3 align to prefill capacity with a higher but finite TTFT so queues cannot grow unbounded. Error budget: one per latency SLO, 30-day window, 99.9% ≈ 43 minutes of equivalent miss if you counted minutes—but count **requests**, because LLM traffic is strongly diurnal. Burn rate (illustrative, tune to how hard you page): 1-hour window ≥14 means the monthly budget would vanish in about two days at that pace—page now; 6-hour window ≥6 is a slow leak for daytime work. Compute “(misses in window / requests in window) ÷ budget fraction” with the **bucket** request count in the denominator, never site-wide QPS. Short-bucket burn pages the interactive rotation; long-bucket burn pages capacity/retrieval, and the text names the bucket so two teams do not fight one page. Probes must be generated per bucket or synthetic short chats paint the long SLO false-green. Cancels and safety blocks are their own counters, not latency misses. GPU utilization and tokens/s are not inputs to the error budget.

**Follow-ups:** A call with 400 input tokens and 2k output—which TTFT bucket, how is TPOT reported; canary at 10% burns the short bucket first—do you cut traffic or check that arm’s length mix was biased; budget on requests or on users, and how retries and mid-stream cancels count.

**Extended questions:**
- Sketch short-bucket burn thresholds for 1-hour and 6-hour windows and why the long bucket cannot reuse those numbers.
- With only a global TTFT p99 and no per-bucket request counts, how do you show you cannot tell a short-chat regression from RAG getting longer?
- When the budget is gone, do you refuse S3, move S3 to an offline queue, or add replicas—and which SLO does each choice hurt?

**Reasoning:** Short chats that slow down must page; healthy long prefills must not flood the board. TTFT tracks input length, so a mixed p99 has no explanatory power. Bucket SLOs on input tokens; keep error budget and burn rate per bucket. Accept when the short bucket stays quiet if only long calls worsen, and when a real short-chat regression pages inside the fast-burn window.

## SERVE-062. You are deploying a model with the published Mixtral 8×7B (Mistral, 2023) widths: 32 layers, d_model=4096, GQA with 32 query heads and 8 KV heads (head dim 128), 8 experts per layer, top-2 routing, three 4096×14336 SwiGLU matrices per expert, vocabulary 32,000 with the embedding and LM head untied. Do the bf16 weights fit on one 80 GiB card? Active parameters are only about 13B—can you size memory as if this were a 13B dense model? With expert parallelism 8 and the dense part replicated on every rank, about how many GiB of weights does each card hold, and how many all-to-all bytes move in a decode step at batch=16 versus a 4096-token prefill? If one expert is chosen by 40% of tokens, how many times the uniform load is that?

**Answer:** Add the parameters from the widths; do not use the slogan “8×7B=56B.” Attention is 41,943,040 weights per layer, one expert is 3×4096×14336=176,160,768, eight experts are 1,409,286,144, and with the router, RMSNorm, and two vocabulary matrices the total is 46,702,792,704 parameters. In bf16 that is 93,405,585,408 bytes = 93,405,585,408/2³⁰ GiB, i.e. 86.990730285644531 GiB, which overshoots an 80 GiB card by 7,506,239,488 bytes (6.990730285644531 GiB). A single card cannot hold the bf16 weights. With two experts active per token, the active count is 12,879,925,248 parameters, about 23.990730285644531 GiB in bf16—that figure is only a “compute/bandwidth on the order of 13B” estimate. All eight experts’ weights must stay resident, so memory is a 46.7B bill, not a 13B dense card order. Under expert parallelism 8, each card replicates the dense part (1,605,636,096 parameters) and keeps 1/8 of the experts, i.e. 7,242,780,672 parameters, 14,485,561,344 bytes of bf16 = 13.490730285644531 GiB, which leaves room for KV and activations on an 80 GiB card. All-to-all is “each token sends and gets back two 4096-wide bf16 vectors”: that is the amount for one MoE layer; every one of Mixtral’s 32 layers is MoE, so one full forward pass (one decode step) multiplies the per-layer amount by 32. At decode batch=16, one layer is 16×2×4096×2 = 262,144 bytes (256 KiB) one way and 512 KiB round-trip, so ×32 layers one decode step is 8,388,608 bytes (8 MiB) one way and 16,777,216 bytes (16 MiB) round-trip; a 4096-token prefill is 64 MiB one way and 128 MiB round-trip per layer, so ×32 layers the whole prefill is 2,147,483,648 bytes (2 GiB) one way and 4,294,967,296 bytes (4 GiB) round-trip. Under uniform top-2, each expert is expected to be chosen by 25% of tokens; if one expert is chosen by 40%, that rank’s expert GEMM sees 1.6× the uniform token count, and TPOT for the step is nailed by the slowest card.

**Deep dive:** Split the parameter bill into dense and expert lines. Dense (both vocabulary matrices, all attention, routers, RMSNorm) is 1,605,636,096; all experts are 45,097,156,608, about 96.6% of the total. If you only quantize weights, the whole fp8 book is 46,702,792,704 bytes = 43.495365142822266 GiB, so the weights fit on one card, but KV and runtime still need their own line; saying “fp8 fits on one card” is not the same as “buy a 24 GB card as if it were 13B.” Expert parallelism solves “46.7B does not fit,” not “the 13B compute graph got smaller.” After routing, hidden states go to the card that holds the chosen expert, and expert outputs come back. The vector width is d_model, not d_ff, because the expert’s input and output are hidden states. With only tens of tokens in a decode step, 512 KiB of traffic per layer, 16 MiB across the 32 layers, is often not the first wall; the hard part is uneven expert kernels across eight cards, with ranks that own idle experts still waiting at the sync point. That is the same family of effect as “why a 400B-class MoE can be slower than a dense model with the same active count,” but this question asks for capacity and bytes, not a wall-clock comparison with 13B dense. Prefill has thousands of tokens, a 128 MiB round-trip per layer, 4 GiB across the 32 layers, and much larger expert GEMMs, so utilization is closer to training and EP is easier to saturate. Measure imbalance by the fraction of tokens that select an expert, not by request count: uniform is 2/8=25%; 40% is 1.6×, not 40/12.5=3.2× (that mistake treats top-2 as if it were top-1 with share 1/8). Online, hot experts drift with the tenant mix, so capacity has to be planned against the hot-expert peak, not the average. In the DeepSeek-V2 / V3 (2024) style with a shared expert that every token always runs, that shared expert stays local and does not enter all-to-all, which can cut some variance—but the full weight set still has to be resident. Do not collapse resident, active, and per-card sharded counts into one number.

```python
L, d, V, d_ff = 32, 4096, 32000, 14336
n_kv, n_exp, topk = 8, 8, 2
attn = d * (d + 2 * n_kv * 128 + d)
expert = 3 * d * d_ff
dense = 2 * V * d + d + L * (attn + d * n_exp + 2 * d)
total = dense + L * n_exp * expert
active = dense + L * topk * expert
assert attn == 41_943_040 and expert == 176_160_768
assert total == 46_702_792_704 and active == 12_879_925_248
assert dense == 1_605_636_096
bf16_total = total * 2
assert bf16_total == 93_405_585_408
assert bf16_total / 2**30 == 86.990730285644531
assert bf16_total - 80 * 2**30 == 7_506_239_488
per_rank = dense + L * expert
assert per_rank == 7_242_780_672
assert per_rank * 2 / 2**30 == 13.490730285644531
# all-to-all: B tokens, k vectors of d bf16 both ways, per MoE layer
B = 16
one_way = B * topk * d * 2
assert one_way == 262_144 and 2 * one_way == 524_288  # 256 KiB / 512 KiB per layer
# one full forward (one decode step) runs all L = 32 MoE layers
assert L * one_way == 8_388_608 and 2 * L * one_way == 16_777_216  # 8 MiB / 16 MiB
prefill_one_way = 4096 * topk * d * 2
assert prefill_one_way == 67_108_864 and 2 * prefill_one_way == 134_217_728  # 64 / 128 MiB per layer
assert L * prefill_one_way == 2_147_483_648  # 2 GiB one way, 32 layers
assert 2 * L * prefill_one_way == 4_294_967_296  # 4 GiB round-trip, 32 layers
assert 0.40 / 0.25 == 1.6
```

**Follow-ups:** If attention is also split with tensor parallelism and no longer replicated per card, which line drops from the per-card weight bill, and which collective is added on top of all-to-all? If decode batch goes from 16 to 128, does the 1.6× hot-expert wall-clock grow linearly or hit a different roof? If you also shard KV across the expert-parallel devices, what goes wrong?

**Extended questions:**
- Write the three lines “resident / active / per-card shard” and explain why a 24 GB card can hold the active-parameter budget but not the serving working set.
- If routing becomes top-1, what are the uniform share and the 40% hot-expert multiplier, and how do the all-to-all bytes change?
- If the same weights are stored in fp8 on a single card with no EP, which decode degradation do you still worry about, and what do you measure?

**Reasoning:** The goal is to get MoE serving memory and interconnect right, not to analogize from the active-parameter count to a dense model. All experts must be resident; communication and synchronization follow the chosen experts’ locations; TPOT tracks the slowest expert rank. Sum parameters from the published widths, report the full, active, and EP-shard bills, get all-to-all as tokens × 2 × k × d × 2 bytes for one layer and multiply by 32 layers for one full forward pass, and measure hot experts by selection share rather than request count. Accept when a card actually holds the working set plus KV, and when TPOT at the hot-expert peak is in budget—not when a “~13B” marketing line looks cheap.

## SERVE-063. A 7B model needs weight-side INT4 to fit on an edge card, but after symmetric quantization that takes the scale from the tensor-wide maximum absolute value, copying of clause numbers gets clearly worse. AWQ (Lin et al., 2023) observes that the effect of a weight quantization error on the output is multiplied by the activation of that channel, so channels with large activations are more salient; rather than keeping about 1% of salient weights in mixed precision, scale those channels’ weights by s, divide the activations by s, and then quantize the weights. One output channel (one row of W) has weights [0.08, 0.05, −0.04, 1.40] across 4 input channels, and those 4 input channels have activations [6.0, 0.2, 0.3, 0.15]. Under symmetric INT4 with scale equal to the maximum absolute value divided by 7, what are the dequantized weights, the dot product, and the dot-product error without AWQ? After setting s = 10 on channel 0, what are the dequantized weights and the dot-product error? Why should salient channels be chosen by activation rather than by weight magnitude? How does this differ from the general observation that weight quantization hurts math and JSON?

**Answer:** Symmetric INT4 maps each number onto the integer grid −8…7, with scale equal to the group’s maximum absolute value divided by 7. Without AWQ, the maximum absolute value is 1.40, the scale is 1.40/7 = 0.20, and after quantization and rescaling the four numbers become [0.00, 0.00, 0.00, 1.40]: the first three small values are swallowed by the grid. The true dot product is 0.08×6.0 + 0.05×0.2 + (−0.04)×0.3 + 1.40×0.15 = 0.688; the quantized dot product is 1.40×0.15 = 0.210, so the error is 0.478. Channel 0 has activation 6.0, far above the other channels, so it is the salient channel even though its weight 0.08 is not large. AWQ multiplies that channel’s weight by 10 and divides the activation by 10, so the weights become [0.80, 0.05, −0.04, 1.40]; the maximum absolute value is still 1.40 and the scale is still 0.20; dequantization gives [0.80, 0.00, 0.00, 1.40], and dividing channel 0 back by 10 restores [0.08, 0.00, 0.00, 1.40]. The dot product becomes 0.08×6.0 + 1.40×0.15 = 0.690, and the error is only −0.002. Salient channels are chosen by activation because the output error is about “weight quantization error × activation”: a channel with a large weight but near-zero activation barely affects the output even if it is quantized badly; a channel with a small weight but a large activation amplifies the same absolute error. This is a different layer from “after INT4, math and JSON break first”: the latter describes the drop, while AWQ is a quantization method that protects salient channels by activation in order to reduce that drop. It is still weight-side INT4; at inference the activations must still be divided by s per channel, and implementations usually fold 1/s into the previous layer’s output or an equivalent transform of this layer, rather than doing an explicit divide on every token.

**Deep dive:** Run the grid and the dot products above:

```python
import numpy as np

def q_sym_int4(w):
    w = np.asarray(w, float)
    scale = np.max(np.abs(w)) / 7.0
    q = np.clip(np.round(w / scale), -8, 7)
    return q, q * scale, scale

W = np.array([0.08, 0.05, -0.04, 1.40])
x = np.array([6.0, 0.2, 0.3, 0.15])
q, Wq, scale = q_sym_int4(W)
print(scale, q, Wq, float(W @ x), float(Wq @ x), float((W - Wq) @ x))
s = np.array([10.0, 1.0, 1.0, 1.0])
q2, Wsq, scale2 = q_sym_int4(W * s)
What = Wsq / s
print(scale2, q2, What, float(What @ x), float((W - What) @ x))
assert abs(scale - 0.2) < 1e-12 and np.allclose(Wq, [0.0, 0.0, 0.0, 1.4])
assert abs(float(W @ x) - 0.688) < 1e-12 and abs(float((W - Wq) @ x) - 0.478) < 1e-12
assert np.allclose(What, [0.08, 0.0, 0.0, 1.4])
assert abs(float((W - What) @ x) + 0.002) < 1e-12
```

The first line is the unscaled scale, the integer grid points, the dequantized weights, the true dot product, the quantized dot product, and the error 0.478; the second line is the same quantities after s = 10, where the error becomes −0.002.

How the scale is searched. The paper does not fix s to one integer. It builds s_j = (mean |X_j|)^α from the per-channel mean absolute activation, then searches α in [0, 1] to minimize output error on a calibration set. α = 0 means no scaling; larger α amplifies high-activation channels more. The calibration set must cover the activation distribution seen in production. Random Gaussians, or only casual chat, will miss the activation statistics of clause numbers and code. With grouped quantization (a common group size is 128), the maximum absolute value is taken inside the group, and salient-channel protection also acts inside the group; do not treat the toy bill with one scale for the whole row as a production config.

Difference from mixed precision. Mixed precision keeps salient weights in FP16 and the rest in INT4, so the kernel must handle two bit widths, which edge cards often do not implement efficiently. AWQ keeps every weight in INT4 and only applies an equivalent scaling before quantization, which is tidier for hardware. It is also not SmoothQuant (Xiao et al., 2023): SmoothQuant mainly handles outliers in activations and migrates quantization difficulty from activations onto weights, serving the path where both weights and activations are quantized; AWQ targets low-bit weight-side inference with activations still in higher precision.

Acceptance cannot look only at perplexity. On the same INT4 weights, report exact match separately on clause-number copying, JSON fields, and short chat; if only chat holds and copying is still broken, the salient channels were not protected. Rollback means returning to unquantized or higher-bitwidth weights, not retuning temperature on the broken INT4 copy.

**Follow-ups:** If channel 0 uses s = 2 rather than 10, how does 0.08×2 = 0.16 round against the grid step 0.20, and what error remains? If calibration activation statistics differ from production by 2×, how does the searched s fail? After AWQ, is GPTQ-style Hessian compensation (Frantar et al., 2022) still useful?

**Extended questions:**
- Change s on channel 0 to 8, and recompute the scaled weights, the dequantized result, and the dot-product error.
- If the salient channel is chosen by mistake as channel 3, which has the largest weight, and s is applied there, how does the dot-product error change?
- If the group size changes from all 4 numbers to 2 numbers per group, can channels 0 and 1 stay nonzero without AWQ?

**Reasoning:** The goal is to keep the channels that actually affect the output after weight INT4. The constraint is that the symmetric-quantization grid is set by the group’s maximum absolute value, so small weights are easily rounded to 0, and the output error is then multiplied by the activation. First find the salient channel by activation, then compare dequantized weights and dot-product error before and after scaling. Choose salient channels by activation, not by weight magnitude. Accept the answer if the unscaled error 0.478 and the error −0.002 after s = 10 are both right, and if acceptance uses slices such as clause-number copying rather than average perplexity alone.

## SERVE-064. The inference service will place the same model on two lines: “large-batch offline scoring” and “low-latency online chat.” How do you use a roofline to decide whether the current bottleneck is compute or bandwidth? Why do the same kernels often want different optimal batch sizes and quantization tiers on the two lines?

**Answer:** A roofline treats attainable performance as the smaller of the compute ceiling and the bandwidth ceiling. Arithmetic intensity is compute divided by bytes moved: high intensity is more likely to fill Tensor Cores; low intensity is more likely to be stuck on HBM bandwidth. Offline scoring can use a large batch and amortize weight reads across more tokens, so intensity rises and the bottleneck more often sits near compute. Online chat decode is often small-batch, and every step rereads weights and KV, so intensity is low and the bottleneck more often sits near bandwidth. Therefore the two lines usually want different optimal batches, different FP8/FP4 choices, and different willingness to trade precision for compute.

**Deep dive:** First measure two numbers: peak compute and peak bandwidth of that GPU, then estimate the arithmetic intensity of the current kernel. Decode rereads the weights roughly once per generated token; at batch 1 the intensity is low; raising the batch to 32 or 64 amortizes the weight read and intensity rises. Illustrative scale: if the ridge intensity implied by peak compute is 200 FLOP/byte and online decode is only 20, stacking more compute is almost useless, and you should first cut bytes or raise effective batch. Boundary: a roofline is a ceiling, not measured throughput; a weak kernel, heavy synchronization, or non-contiguous KV can leave measured speed far below the roof. Accept on each line’s intensity, measured throughput as a fraction of the roof, and whether the bottleneck actually moves after a batch or quantization change.

**Follow-ups:** Why do prefill and decode often land on opposite sides of the roof; if FP8 cuts bytes, why does throughput sometimes still not rise; if online serving pins the batch at 4 for latency, can the offline line reuse that config.

**Extended questions:**
- Write the definition of arithmetic intensity, and explain how a batch increase from 1 to 32 amortizes the weight read.
- If online decode intensity is only one tenth of the ridge, do you change batch, quantization, or move to a higher-compute card first?
- Why can “same model, same kernel” not imply “the two lines share the same optimal config”?

**Reasoning:** The goal is to choose configs for the offline and online lines by their bottlenecks. The constraint is that small-batch decode has low arithmetic intensity and more often hits the bandwidth roof. Estimate intensity against the roof first, then set batch and quantization per line rather than sharing one config.

## SERVE-065. The inference cluster is moving from BF16 to FP8 and evaluating next-generation FP4. Must weights, activations, and the KV cache use the same tier? How should the calibration set, outlier channels, and “average accuracy dropped 0.3 but the refusal set collapsed” enter the ship gate?

**Answer:** Weights, activations, and KV do not have to share a tier. A common choice is FP8 or FP4 on weights and activations to save compute and bandwidth, while KV stays FP8 or a higher precision, because KV error accumulates across a long decode. The calibration set must cover the real prompt distribution, including long context, code, and safety refusals, not only short encyclopedia sentences. The ship gate cannot look only at the average score: if average accuracy drops only 0.3 but the refusal set or the tool-use set clearly worsens, you do not switch. Outlier channels need a separate check; a few channels with huge activation magnitude can pull the whole layer’s quantization scale off.

**Deep dive:** FP8 has more than one format, and training versus inference often trade range and precision differently; FP4 saves more and is more sensitive to calibration and outliers. Quantization error is not uniform: long generation, rare tokens, and safety boundaries often break first. Illustrative scale: moving KV from BF16 to FP8 roughly halves memory on long chats, but repetition and drift after 8K need a separate measurement. Boundary: FP8 in training does not automatically mean inference can switch the same way; inference also has to handle KV, sampling, and batching. Accept on slices: general, long context, code, tools, and refusals, plus the maximum error on outlier channels. If any safety slice falls through the threshold, a pretty average score still does not ship.

**Follow-ups:** If weights are FP4, activations FP8, and KV BF16, do the kernels all support that mix; if the calibration set lacks refusal samples, how does the scale drift; if one tenant’s long chats drift online, do you roll back KV precision or the whole model.

**Extended questions:**
- Write why the weight/activation/KV tiers can differ, and give one scene for each where higher precision must stay.
- Design a ship gate: average score, refusal set, tool set, and long-context set; what happens if any one fails?
- Why can “average accuracy dropped only 0.3” not be the sole reason to switch to FP4?

**Reasoning:** The goal is to save memory and bandwidth without letting long generation and safety slices break first. The constraint is that quantization error appears unevenly across slices and channels. Set weight, activation, and KV tiers separately, and accept with a calibration set that covers the real distribution plus a per-slice gate.

## SERVE-066. The inference engine already runs, but 32K prefill is still slow, and decode wastes memory because KV lengths differ. Which stage do FlashAttention-style tiled attention, paged KV, and low-precision Tensor Core matmuls each optimize? Why does turning one of them on not automatically produce the gains of the other two?

**Answer:** Tiled attention optimizes the attention compute itself: it does not write the full attention matrix back to memory, which lowers prefill’s memory peak and some of the bandwidth cost. Paged KV optimizes cache storage: it allocates by block, reduces the contiguous large-allocation waste from mixed request lengths, and raises concurrency. Low-precision Tensor Core matmuls optimize the large GEMMs in QKV projection, output projection, and FFN, and raise compute utilization. The three act on different layers: the attention kernel, KV memory management, and linear-layer compute. Tiled attention alone can still leave KV unable to hold more concurrent requests because of contiguous allocation; paging alone can still leave prefill attention slow and peak-memory heavy; low-precision GEMM alone can still leave attention and KV reads stuck on bandwidth.

**Deep dive:** Long-sequence attention in prefill is heavy in both compute and intermediate results; a tiled implementation uses online softmax and avoids materializing the full score matrix. Decode computes only one new token per step and more often stalls on reading weights and reading KV, so paging and KV quantization matter more there. Illustrative scale: if 32K prefill materializes attention scores, the intermediate result grows with the square of length; after tiling, peak memory returns to a servable range, but KV still occupies memory linearly with length, and paging solves fragmentation and concurrency rather than making KV disappear. Boundary: tiled attention does not change the mathematical full-attention result, but the implementation must handle the causal mask and online statistics correctly; paging does not reduce compute. Accept separately on prefill peak memory and time, concurrent request count, and whether the GEMMs actually take the low-precision Tensor Core path. Do not mix the three gains into one end-to-end tokens/s number.

**Follow-ups:** Why does decode often fail to fill the large Tensor Core path prepared for prefill; what extra index cost appears if the page block is too small; if low-precision GEMM is already on and attention still runs in higher precision, why can overall throughput barely move.

**Extended questions:**
- In three columns, write what tiled attention, paged KV, and low-precision GEMM each optimize, the stage where each mainly pays off, and what does not automatically improve if only that one is turned on.
- If 32K prefill peak memory falls but 8-way concurrency still OOMs, do you inspect the attention kernel first or KV allocation first?
- Why can “the engine already supports FlashAttention” not imply “the decode KV-bandwidth problem is already solved”?

**Reasoning:** The goal is to optimize prefill compute, KV storage, and linear-layer compute separately. The constraint is that the three act on different layers, and turning one on does not automatically bring the other two gains. Measure prefill peak, concurrent request count, and the GEMM path separately, then decide which stage to fix first.

## SERVE-067. Prefill and decode have already been split onto different GPU pools. KV must move from the prefill node to the decode node, and the transfer itself becomes the new bottleneck. What is transferred, when is it transferred, and how do failures retry? How do you stop “prefill already finished, decode still waiting for KV” from pushing time-to-first-token back up?

**Answer:** What moves is that request’s KV cache, not the prompt text again. After prefill computes each layer’s KV, push it to the target decode node as soon as possible and overlap the transfer with later-layer compute, rather than waiting for the whole prefill to finish before the copy starts. A failure must be able to retry to the same decode node or reassign, and decode must not start generating before the KV has fully arrived. Time-to-first-token now includes queueing, prefill, KV transfer, and decode start. Optimizing only prefill compute still leaves transfer queueing able to raise first-token latency.

**Deep dive:** KV size grows with layer count, head count, sequence length, and precision. A long prompt’s KV can be much larger than the prompt text; cross-machine transfer needs a high-bandwidth link and a per-layer pipeline: layer i can move as soon as it is done, without waiting for layer N. Illustrative scale: if a 32K prompt’s KV is several GB, cross-machine transfer of tens to hundreds of milliseconds is possible and can erase the gain of a short decode. Boundary: if decode already consumed a partial KV after a transfer failure, it will generate garbage; the whole span must be discarded and redone. Accept on KV transfer time, the overlap fraction with prefill, transfer failure rate, and a breakdown of time-to-first-token.

**Follow-ups:** If the decode node does not have enough memory to receive this KV, do you switch nodes or lower precision; if the same prefix’s KV is already in the decode pool, do you still transfer; when transfer and compute overlap, how do you confirm decode will not read a layer that is not fully written.

**Extended questions:**
- Write the four-part breakdown of time-to-first-token, and name the part that is new after the pool split.
- If KV transfer is 40% of first-token latency, do you add bandwidth, pipeline by layer, or keep short prompts on the same machine first?
- Design a failure drill: after a transfer interrupt, decode must not start generating from a partial KV.

**Reasoning:** The goal is for KV after the pool split to arrive at the decode node quickly and completely. The constraint is that the transfer itself enters time-to-first-token. Pipeline by layer and overlap with compute, redo the whole span on failure, and accept with a latency breakdown.

## SERVE-068. Long-context serving has chunked prefill, prefix caching, and paged KV all turned on. What does each one save, and how do they interfere? When a 128K request and a 2K request share a batch, how do you stop the long request from stalling the short request’s first token?

**Answer:** Chunked prefill cuts a very long prompt into chunks so one request does not fill compute and memory at once; it saves peak usage. Prefix caching reuses an already computed identical prefix; it saves repeated prefill. Paged KV stores the cache in blocks; it saves contiguous large allocations and fragmentation. The three can be on together, but they interfere: chunking changes when a prefix becomes cacheable; page-block size affects how a cache hit is stitched; and if long-request chunks keep jumping the queue, short requests wait a long time. In mixed serving, reserve a scheduling share for short requests, or put very long prefill on a separate queue, so a 128K request does not stall a 2K request’s first token.

**Deep dive:** The scheduler has to see both “how much of this prefill remains” and “how long the short request has already waited.” A common choice is to cap the prefill chunk size and let short requests insert between chunks. Illustrative scale: if a 128K prefill runs in one shot, it can hold the GPU for hundreds of milliseconds to seconds; after cutting it into 2K or 4K chunks, short requests can insert between chunks, P99 first-token latency falls, and the long request’s own finish time rises a little. Boundary: after a prefix-cache hit, the unmatched suffix still needs prefill; paged KV does not reduce compute, it only improves storage. Accept on P50/P99 first-token latency for short and long requests separately, plus prefix hit rate, rather than only on total throughput.

**Follow-ups:** If chunk size moves from 2K to 8K, how do short-request latency and long-request throughput trade; when prefix caching and chunking are both on, is the cache key the whole prefix or each chunk; what extra cost appears if the page block is too small.

**Extended questions:**
- In one sentence each, say what chunked prefill, prefix caching, and paged KV optimize.
- Design a mixed-serving rule: when 128K and 2K share a batch, how many milliseconds may the short request be delayed at most?
- Why can a rise in total throughput still mean the short-request experience got worse?

**Reasoning:** The goal is for long-context optimizations not to sacrifice short-request first-token latency. The constraint is that the three save different resources, and mixed serving lets long requests hold the scheduler. Cap the prefill chunk and leave insertion room for short requests, then accept latency separately for short and long requests.

## SERVE-069. After one layer’s weights are rounded directly to multiples of 0.5, the output error on calibration samples grows clearly. GPTQ (Frantar et al., 2022) does not rescale activations first. When one weight is quantized, it uses the Hessian of the calibration activations to change the weights that are not yet quantized. For one weight row w = [0.74, −0.26], the calibration activations are the two rows of X: [1.0, 1.0, 1.0, 0.9, 1.1] and [1.0, 0.95, 1.05, 1.0, 0.9]. What is H = 2XXᵀ before damping? After a damping of 0.01 times the mean diagonal, what is H? Which two values does nearest-grid rounding produce, and what is the squared output error on the calibration set? After left-to-right quantization and compensation, what does the second weight become before rounding, which two values are stored, and what is the squared error? Why can the second weight move farther from its original value while the output error becomes smaller? How does this differ from protecting salient channels by activation scale?

**Answer:** GPTQ writes layer quantization as: on calibration inputs X, the quantized weights times X should stay close to the original weights times X. For one weight row the error is a quadratic form, and the Hessian is H = 2XXᵀ. Nearest-grid rounding only asks which grid point is closest to each weight, and ignores how that error is amplified or cancelled by the other input channels. GPTQ quantizes in a fixed order: after the current weight is rounded, it uses H⁻¹ to push that rounding error onto the weights that are not yet quantized, then continues. Before damping, H is [[10.04, 9.78], [9.78, 9.63]]. The mean diagonal is (10.04+9.63)/2 = 9.835, the damping is 0.09835, and after damping H is [[10.13835, 9.78], [9.78, 9.72835]]. Nearest-grid rounding sends 0.74 to 0.5 and −0.26 to −0.5, because the distance from −0.26 to −0.5 is 0.24, smaller than the distance 0.26 to 0. On the five calibration samples, the squared output error of those rounded weights is 1.129824. Left-to-right GPTQ also rounds the first weight to 0.5. After compensation, the second weight moves from −0.26 to about −0.018726, and rounding then lands on 0.0 rather than −0.5. The stored pair is [0.5, 0.0], and the squared error falls to 0.004374. The second weight’s distance from −0.26 changes from 0.24 to 0.26, so the weight itself is farther away, but the two activation columns are highly correlated, and the pair 0.5 and 0.0 is closer to the original outputs on these samples. Protecting salient channels by activation scale first enlarges the weight channels whose activations are large, then quantizes; the object being quantized is still the rescaled weight. GPTQ does not change channel scales. It changes the compensation of the remaining weights after a rounding step. The two can be used one after the other, but they are not the same operation.

**Deep dive:** Nearest-grid rounding, compensation, and calibration error can be run directly:

```python
import math

def nearest_half(x):
    return math.floor(x / 0.5 + 0.5) * 0.5

def invert2(H):
    det = H[0][0] * H[1][1] - H[0][1] * H[1][0]
    return [[H[1][1] / det, -H[0][1] / det], [-H[1][0] / det, H[0][0] / det]]

def sse(w, wq, X):
    err = 0.0
    for t in range(len(X[0])):
        y = w[0] * X[0][t] + w[1] * X[1][t]
        yq = wq[0] * X[0][t] + wq[1] * X[1][t]
        err += (yq - y) ** 2
    return err

w = [0.74, -0.26]
X = [[1.0, 1.0, 1.0, 0.9, 1.1], [1.0, 0.95, 1.05, 1.0, 0.9]]
H = [[2.0 * sum(X[i][s] * X[j][s] for s in range(5)) for j in range(2)] for i in range(2)]
print(H)
damp = 0.01 * (H[0][0] + H[1][1]) / 2.0
H[0][0] += damp
H[1][1] += damp
print(damp, H)
rtn = [nearest_half(w[0]), nearest_half(w[1])]
Hinv = invert2(H)
cur = w[:]
q0 = nearest_half(cur[0])
err = (cur[0] - q0) / Hinv[0][0]
cur[1] -= err * Hinv[0][1]
cur[0] = q0
q1 = nearest_half(cur[1])
gptq = [q0, q1]
print(rtn, sse(w, rtn, X))
print(cur[1], gptq, sse(w, gptq, X))
assert rtn == [0.5, -0.5] and gptq == [0.5, 0.0]
assert abs(sse(w, rtn, X) - 1.129824) < 1e-12
assert abs(sse(w, gptq, X) - 0.004374) < 1e-12
```

The first line is H before damping. The second line is the damping and H after damping. The third line is the nearest-grid result and the error 1.129824. The fourth line is the second weight after compensation, the stored pair [0.5, 0.0], and the error 0.004374.

Order and sign. The paper’s compensation is δ = −(w_q − quant(w_q)) / [H⁻¹]_{qq} · (H⁻¹)_{:,q}. Here the first rounding difference is 0.74−0.5 = 0.24, and the off-diagonal entry of H⁻¹ is negative, so compensation pushes the second weight upward, from −0.26 to about −0.018726. GPTQ quantizes every row of a layer in the same left-to-right order, so H⁻¹ can be shared across columns. An earlier procedure that chooses the next weight separately in each row is too slow for large models. Implementations often take a Cholesky factor of H⁻¹ and update in blocks of 128 columns. Those are speed changes; the objective is still “round one weight, compensate the rest.”

Boundaries. The calibration set must cover the activations seen in serving. Random Gaussian inputs have the wrong correlation structure, and the compensation direction is then wrong. Damping makes H invertible, and the ratio belongs in the record; change the ratio and the toy value −0.018726 also changes. With group quantization, the grid scale comes from the weights inside the group, while compensation still runs along input channels. Do not treat the group size and the Hessian’s channel dimension as one number. GPTQ optimizes calibration output error. It does not promise that every weight stays closer to its original value, and it does not automatically protect channels whose activations are especially large. Report calibration output error, the change in the weights, and both clause-number copying and short chat. Weight mean squared error alone would mark this example, where the weight is farther and the output is closer, as a failure.

**Follow-ups:** If compensation moves the second weight to 0.26, does nearest-grid rounding land on 0.5 or on 0.0? If the two activation columns are made almost uncorrelated, does compensation still push −0.26 across 0? If damping changes from 0.01 times the mean diagonal to 0.1, how does the second weight change after the first rounding?

**Extended questions:**
- Change the grid from 0.5 to 0.25, recompute the nearest-grid result, and say whether GPTQ still changes the second rounding.
- Write the original output, the nearest-grid output, and the GPTQ output on the first sample.
- Design a calibration check with three groups: correlated channels, nearly uncorrelated channels, and activations whose scale differs from serving by a factor of two.

**Reasoning:** The goal is to keep calibration outputs close to the original layer after weights land on a coarse grid. The constraint is that nearest-grid rounding looks at one weight, while output error depends on activation correlation. First compute H and the nearest-grid error 1.129824, then compensate left to right and see the second weight move to about −0.018726 and round to 0.0, with error falling to 0.004374. Then explain why a weight farther from its original value can still make the output closer, and separate this from rescaling channels by activation. Accept the answer if the pairs [0.5, −0.5] and [0.5, 0.0] and the two squared errors are right.
