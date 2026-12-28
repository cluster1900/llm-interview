# Pre-training, Fine-tuning and Distributed Training

[← Back to contents](../README.md)

## TRAIN-001. A batch-mean cross entropy of 2.3 nats is what token perplexity? If the correct logit leads by only 0.1, where does the gradient land?

**Answer:** Language-model cross entropy is −log p_θ(y*), in nats when the log is natural. Perplexity is PPL = exp(mean CE), so 2.3 nats is PPL ≈ e^{2.3} ≈ 10: the model is about as uncertain as guessing among 10 equally likely candidates. The gradient on logits is softmax minus one-hot: g = p − e_{y*}. When the correct class leads the runner-up by only 0.1 the distribution is still flat, p_{y*} is often only ~0.2–0.3, and a visible slice of gradient lands on nearby wrong tokens, pushing them down and the correct class up.

**Deep dive:** Let z be vocab logits, p = softmax(z), L = −log p_{y*}. Then ∂L/∂z_j = p_j − 1[j = y*]. Confident and correct ⇒ small gradient; as p_{y*} → 1, g → 0. Label smoothing replaces the one-hot with (1−ε)e + ε/V, so the gradient is no longer a single spike. Scale check: uniform over a 10⁵ vocab is CE = log(10⁵) ≈ 11.5 nats, PPL = 10⁵. Reaching 2.3 nats means mass has concentrated on about 10 candidates—this is intuition, not a reported number from a released model. Edge cases: mean CE is dragged by hard tokens (code, numbers, rare entities), so bucket it. Falling train CE can be memorization; you still need a validation set and downstream tasks. Sampling temperature changes the generation distribution, not the trained CE. High probability is not factual correctness; do not treat CE as accuracy.

**Follow-ups:** With a one-hot target, why do cross entropy and KL differ by a model-independent constant? Why is a language model rarely trained from scratch with BLEU or RL? What numerical failure does a penalty on logsumexp (z-loss) suppress?

**Extended questions:**
- If loss is computed only on the answer span and prompt positions are masked, how do gradient scale and convergence change?
- Does 2.3 nats mean the same “confidence” at vocab 32K versus 128K?
- If validation CE falls while chat scores fall, do you inspect data duplication or an alignment-target mismatch first?

**Reasoning:** From the CE definition, PPL = exp(CE); 2.3 → about 10 gives scale. Differentiate softmax CE to get g = p − e, and “correct class only 0.1 ahead ⇒ flat p” places gradient on nearby classes. Use a per-token CE histogram to check that a few outliers are not driving the mean.

## TRAIN-002. Under a fixed compute budget, growing parameters 4× without more tokens often worsens validation loss. How should you split N and D? If online QPS is huge, does that split still hold?

**Answer:** Pretraining loss falls roughly as a power law in parameter count N, token count D, and compute C. The 2022 compute-optimal study’s rule of thumb is: at fixed C, grow N and D together rather than only stacking parameters, at about 20 training tokens per parameter, with the budget C≈6ND. Quadrupling N at fixed D is a larger model on thinner data — worse validation loss fits the curve. After launch, if decode steps dwarf training steps, compute-optimal is not deploy-optimal: train a smaller model on far more than 20× tokens to buy lower per-request latency and memory.

**Deep dive:** C≈6ND comes from ~2ND for a forward pass and about 2× that for backward, ~6ND total (order-of-magnitude; ignores log-attention terms and comms). With D≈20N you get C≈120N², so N≈√(C/120) and D≈20N. For example at C on the order of 6×10²³ that is about 70B parameters and 1.4T tokens, which typically buys more loss reduction per FLOP than a much larger model on fewer tokens. The curve assumes nearly independent, even-quality data; duplicates, low-quality crawls, and a bad mix bend the exponents. It forecasts pretraining loss, not a sudden jump in tool use or long-horizon reasoning. When data is short of 20N, extra epochs hit memorization of repeats quickly; synthetic data needs its own check that you are not replaying templates. On the serving side the objective becomes task score at a latency cap, which tilts toward over-trained small models.

**Follow-ups:** How does the 6 in C≈6ND split across forward and backward, and does it still hold for MoE? If you have fewer than 20N tokens, do you try extra epochs, heavier dedup, or synthetic data first? Can you extrapolate LR or step count in finetune or RL with the same power law?

**Extended questions:**
- Given C, estimate N and D at 20 tokens/parameter, and say whether you shrink N or accept repeats if you only have half the tokens.
- When inference QPS is high, how do you rewrite “compute-optimal” as an objective with a latency constraint?
- At one compute budget, fit two small curves — grow N versus grow D — how do you tell which side you are on?

**Reasoning:** First set the goal to lowest pretraining loss at fixed C; N and D compete for the same FLOPs. C≈6ND plus D∝N says split them in proportion, which explains why 4× parameters alone lose. Switch the goal to high-QPS serving and the constraint becomes per-request memory and latency, so you want a small model and more tokens. Accept by whether a small-scale loss–C fit still extrapolates, not by one downstream score killing the whole law.

## TRAIN-003. A 7B fits on one GPU and a 70B does not. For a two-week pretrain, when do you pick data vs model parallelism, and what does each step synchronize?

**Answer:** When a 7B fits with forward, backward, and optimizer state on one GPU, use data parallelism: a full replica per card, different microbatches, AllReduce gradients at step end. When a 70B does not fit, model-parallel first (by layer or by tensor) so a slice lands in memory, then wrap data parallelism around it to scale samples. They synchronize different objects: data parallel syncs the full-model gradient; model parallel syncs per-layer activations or sharded partial sums.

**Deep dive:** Data-parallel cards share one compute graph and differ only in the data slice. Traffic per step is about 2× parameter bytes (both directions of a gradient AllReduce). 7B BF16 gradients are ~14 GB and often overlap the backward on an in-node fast link. Peak memory per card does not drop — if the optimizer keeps two extra state tensors per parameter, a 7B may add tens of GB, still usually fine on 80 GB. Model parallel splits parameters. Pipeline parallel cuts by layer and ships activations and their gradients point-to-point; volume is the microbatch activation, not the whole model. Tensor parallel cuts a matrix dimension and AllReduces / AllGathers inside the layer; the number of collectives grows with depth and wants in-node high-speed links. 70B BF16 weights are 140 GB plus a several-times-larger optimizer, which cannot live on one 80 GB GPU, so model parallel answers “does it fit” and data parallel answers “are samples fast enough.” A common 3D mix is in-node tensor parallel × cross-node pipeline × outer data parallel. Do not confuse parameter-sharded data parallel with tensor parallel that cannot finish a single layer on one card: the former still computes a full layer per card; the latter cannot.

**Follow-ups:** Why a data-parallel AllReduce can overlap the backward while a tensor-parallel AllReduce sits on the in-layer critical path; which hurts step time more, a pipeline bubble or a data-parallel sync wait; if you only add GPUs and do not change the parallel plan, does a 70B OOM first or stall on communication first.

**Extended questions:**
- If you insist on pure data parallel for 70B with activation recomputation and CPU offload, what throughput order of magnitude should you expect?
- You raise the data-parallel degree but hold global batch fixed — what happens to convergence and to communication?
- Do you still want data parallelism at serve time, and how is that different from just running more replicas?

**Reasoning:** The fork is “does one GPU hold the model plus optimizer?” If yes, data-parallel to spread samples; if no, model-parallel to spread parameters. Then compare whether each step syncs gradients or activations to choose in-node versus cross-node cuts.

## TRAIN-004. Fine-tuning 70B, Adam's first and second moments blow GPU memory. Where do FSDP and ZeRO-3 each place parameters, gradients, and optimizer state — and when do you pick one of them instead of switching to layer-wise pipeline split?

**Answer:** Both shard, along the data-parallel ranks, the parameter shard, gradient shard, and Adam m/v shard of every parameter, then briefly gather parameters when a layer or unit runs. ZeRO-3 is DeepSpeed's full shard; FSDP is the PyTorch-native counterpart (gather a wrapped unit, compute, reshard). Optimizer state is usually the bulk: Adam's m and v are commonly fp32, about 8 bytes/parameter, and with parameters and gradients the unsharded footprint is often more than ten bytes/parameter. Choose FSDP versus ZeRO by whether you want DeepSpeed's offload and existing configs or to stay in vanilla PyTorch. Only after a full shard still cannot hold activations or cannot afford the communication do you add a layer-wise pipeline.

**Deep dive:** Illustrative: 70B × about 16 bytes/parameter ≈ 1.1 TB of training state before activations. Full-shard that across 8 cards and each card still holds on the order of a hundred GB of state; activations are extra, so activation checkpointing is common. ZeRO-1 shards only optimizer state; ZeRO-2 also shards gradients. Both communicate less than also sharding parameters, and they fit mid-size models whose parameters still replicate but Adam does not. 70B bf16 training usually goes straight to parameter-sharded ZeRO-3 or FSDP. The communication pattern is similar: gather a full unit's parameters before forward/backward, reduce-scatter gradients, and hide latency by overlapping with compute. FSDP's grain is the module you wrap (often each Transformer block): too coarse raises peak memory, too fine multiplies gathers. DeepSpeed's path to dump state to CPU or NVMe is more mature; if the team already has a stable ZeRO config, do not migrate just to match a name. A layer pipeline cuts depth, ships activations between stages, and trades bubbles for fewer layers per card. It does not replace optimizer sharding and is often stacked with data parallelism. When the fabric is weak and gathering a full layer already exceeds compute time, add pipeline or a matrix-dimension split — not “more FSDP replicas.”

**Follow-ups:** Can ZeRO-1 alone train 70B, and which memory piece is still missing; wrapping the whole model as one FSDP unit versus wrapping every block — how does peak memory differ; after CPU offload, how does the bottleneck move from HBM to host memory bandwidth and PCIe.

**Extended questions:**
- Why are FSDP and ZeRO-3 shards along the data-parallel axis, yet people describe them as “another way to split matrices”?
- On one 80 GB card, what shape is activation peak under 8-way FSDP versus an 8-stage layer pipeline?
- Using per-layer gather time versus compute time, how do you decide to shrink wrap grain versus change the parallel strategy?

**Reasoning:** Use bytes/parameter × 70B / GPUs to see that both optimizer and parameters must be sharded, then pick FSDP or ZeRO-3 from the ecosystem. Add pipeline only when activations or gather traffic become the new wall. Accept the setup on per-card peak memory, communication share of step time, and loss matching a small single-card implementation.

## TRAIN-005. An 8-stage pipeline training 70B loses nearly 40% of step time to bubbles. Should you add microbatches, switch to 1F1B, or admit you have too many stages?

**Answer:** Bubble fraction is about `(P−1)/(M+P−1)`. With P=8 and only 8 microbatches, idle time is 7/15≈47%, which matches “nearly 40%.” Raise microbatches well above the stage count (e.g. M=32 → 7/39≈18%), or switch to 1F1B so forward and backward interleave and in-flight activations are no longer “every microbatch at once.” If global batch is locked and you cannot grow M, eight stages do not pay — drop P, lean on more tensor parallel, or buy more memory per GPU.

**Deep dive:** Pipeline parallel places adjacent layer blocks on different devices: microbatch b finishes stage 1's forward, ships activations to stage 2, and stage 1 takes the next microbatch. A schedule that runs all forwards then all backwards must store M activation sets, so memory pressure is high and bubbles sit at fill and drain. 1F1B alternates one forward and one backward per stage in steady state, so in-flight activations fall to about P copies; step time is still gated by the slowest stage — uneven cuts or a fatter MLP in one block leave the others waiting. Communication is point-to-point activations of volume `[microbatch, seq, hidden] × dtype`. For example seq=4K, hidden 8192, BF16, microbatch=1 is about 4K×8192×2 ≈ 64 MB and often overlaps on the inter-node link; too many stages make the tiny boundary layers communication-heavy. Serving pipelines are worse: decode is often microbatch 1, the pipe never fills, one request walks 8 GPUs serially, and same-width tensor parallel usually wins. Training pays when M ≫ P, stage FLOP is balanced, traffic stays point-to-point rather than full-model collectives, and pipeline is one axis of a 3D plan — not an excuse to keep adding stages.

**Follow-ups:** Why adding stages alone makes both bubbles and imbalance worse; exactly how 1F1B cuts activation memory; why a serve-time decode with almost no microbatches usually loses to tensor parallel.

**Extended questions:**
- If convergence locks global batch so you cannot fill the pipe with more microbatches, what bubble-reduction tools remain?
- Isolating a fat MLP as its own stage versus cutting by layer count — which one is more likely to create a straggler stage?
- When a stage boundary crosses two machines, which direction is more likely to become the tail, activation forward or gradient backward?

**Reasoning:** Plug P and M into the bubble formula until it reproduces the 40% idle; then choose among “grow M / switch to 1F1B / cut P” the option that still honors memory and global batch. If M cannot grow, eight stages are the wrong shape — move work into tensor parallel or reduce P.

## TRAIN-006. You have 20 billion unlabeled manual tokens but only 3,000 instruction pairs. When is continued pre-training worth the compute, and when is it just expensive forgetting?

**Answer:** When the base’s perplexity on the manuals is clearly high—terms fragment, boilerplate will not continue, and after SFT internal abbreviations still look like ordinary words—it is worth continuing causal language modeling on raw domain text (continued pre-training). If the pain is only “it can write manual-like sentences but will not answer in ticket format,” the 3,000 pairs plus a prompt are enough; CPT first only twists the model back into a completer and washes out existing alignment. After CPT you still need instruction/chat SFT, or production becomes “keep writing the manual.”

**Deep dive:** CPT and SFT optimize different losses. CPT minimizes next-token loss on raw domain prose and absorbs term co-occurrence, section boilerplate, and long tables. SFT minimizes acceptable answers under an instruction. Data path: clean the manuals (headers, OCR junk, folded duplicate clauses) → pack long document sequences → low-LR causal LM → then the 3,000 pairs in a chat template. Signals it is worth doing: domain words tokenize long and fragmented, the base is lost on internal part numbers zero-shot, and you have far more clean unlabeled tokens than instruction pairs (for example tens of billions, with room to mix some general text). Signals it is not: the “manuals” are a few million repetitive tokens, facts change weekly, or the task is classify/extract rather than “write like an insider.” Forgetting risk: domain-only CPT raises general perplexity and damages refusals; use replay (general text or a slice of the original pretrain distribution), fewer steps than pretraining, and a learning rate one to two orders of magnitude smaller. The 3,000 pairs overfit easily in the SFT that follows CPT—early-stop and keep a general-instruction mix. Cost: 20B tokens is heavy even on a small model; first measure on a manual slice whether domain PPL actually falls and general probes stay acceptable, then scale. Boundary: if retrieval already places the clause in context, do not CPT just to memorize the manuals into weights.

**Follow-ups:** Domain PPL fell but ticket format got worse after SFT—what did CPT break; manuals:general at 1:1 vs 9:1—which two probes decide; at what CPT step do you stop so safety alignment is not trained away.

**Extended questions:**
- Draw one training stack for “high domain PPL / few instructions” and one for “low domain PPL / only the format is wrong.”
- When CPT packs long sequences, what spurious dependence does stitching across manuals introduce?
- How do you evaluate unseen internal part numbers to show CPT absorbed terminology rather than memorizing one chapter?

**Reasoning:** The goal is to repair the domain language distribution first, then task behavior. The constraint is that raw text has no instruction labels, so CPT pulls the model back to completion. Pay for CPT only when domain PPL and broken terms show the base cannot read the manuals; otherwise go straight to SFT. Keep general replay in both stages and accept on domain PPL plus general probes together.

## TRAIN-007. Regulations change every month. The model must use the new clauses without wiping last year’s refusal policy or general writing style. In what order do you try retrieval, LoRA isolation, replay, and parameter regularization?

**Answer:** Ask first whether the knowledge must enter the weights. Regulatory text is retrievable, must cite clause numbers, and must be withdrawable as a block, so version-stamped, permissioned retrieval is usually first: the base stays frozen and the forgetting surface is smallest. Only tone, internal jargon, or rules that must work offline go into training. When you train, freeze the base and put new clauses in a small adapter; mix old regulations plus safety/general replay into the new data; only then regularize sensitive parameters or add a KL to the old policy.

**Deep dive:** Catastrophic forgetting is new-task gradients overwriting old decision surfaces on shared weights; even a low-rank update can hit refusal and safety directions. There is no universal replay mix: too little and old skills drop, too much and new clauses do not stick. A practical start is roughly half-and-half, then let a regression set decide. Isolation weakens when adapters are merged back or several months of adapters are mounted together. Continual pretraining on text and instruction tuning of behavior are different evaluations—do not collapse them into one “full retrain.” Every release should run old-clause QA, new-clause QA, refusal/jailbreak, and general writing, and keep data and weight snapshots for rollback.

**Follow-ups:** How do you define “too much forgetting to ship” as a number of points on the old set? Do monthly adapters merge, route, or get dropped? If retrieval cannot change tone to a new regulatory register, how do you write the training target? Is an exact Fisher regularizer affordable at billion-parameter scale, and what approximation do people use?

**Extended questions:**
- Sketch the monthly release pipeline: which metrics gate data freeze, train, regression, canary, and rollback?
- If the replay set is thin on safety examples, which behaviors usually break first?
- When a new clause contradicts an old one, should the model refuse, prefer the new text, or leave the conflict to a retrieval freshness field?

**Reasoning:** The goal is usable new knowledge; the constraints are no silent regression on old skill or safety, and reversible change. Writing shared weights is the least reversible move, so rank by reversibility: retrieval, isolated parameters, replay, then full-parameter regularization. Each layer uses a two-way old/new eval to decide whether to go further.

## TRAIN-008. After the customer-support base model ships, three tickets land together: yesterday’s price list changed, replies miss the ticket template fields, and internal abbreviations get expanded into plain language. Which tickets are actually asking you to change weights?

**Answer:** Fine-tuning continues gradient updates on a pretrained or instruction checkpoint so a class of inputs maps to a class of outputs inside the weights. Missing template fields and expanded abbreviations are stable format and jargon habits; they are worth collecting demonstrations for when prompts cannot lock them and you need short, low-latency context. Yesterday’s price change is a fact that will rot; writing it into weights makes it wrong again tomorrow. Send that ticket to retrieval or a query API, not to fine-tuning.

**Deep dive:** One fine-tuning step is demonstration (instruction + target continuation) → forward next-token distribution → cross-entropy usually on answer tokens only → backward on all or some weights. After training, the mapping lives in the checkpoint, so the system text can shrink from a couple of thousand tokens to a couple of hundred and schema variance usually drops. Order of magnitude: locking one ticket JSON and one departmental voice often starts to show a trend at 10³–10⁴ clean demonstrations. Trying to “remember this week’s SKU prices” via fine-tuning means the set rots with the price list and rollback requires another run. The boundary is sharp: if the failure is “missing a current fact,” do not touch weights; if the failure is “same intent, four of ten replies drop a field or expand an abbreviation,” and a longer prompt is still unstable or too expensive, then fine-tuning is a candidate. Fine-tuning does not provide freshness or citable sources.

**Follow-ups:** If constrained decoding with a JSON schema still drops a field 10% of the time, do you still fine-tune or add a repair pass; with a two-hundred-entry abbreviation table that barely changes, how do you rank fine-tuning vs glossary substitution vs stuffing a lookup table into the prompt; if the business insists on baking prices into an offline package, what expiry clock and rollback condition do you use to refuse.

**Extended questions:**
- When format errors and factual errors each make up half of the same ticket set, how do the two contaminate one training mix, and how do you split the adaptation paths?
- After fine-tuning you shortened the prompt and also lost refusal boundaries — which regression must run before launch?
- Traffic is only a few hundred requests a day and demonstrations need expert writing: how do you compare the fixed cost of fine-tuning with “add 800 more tokens of rules”?

**Reasoning:** Write the goal as a stable mapping versus an updatable fact, then apply the constraints: latency, context budget, half-life of the fact. Only when the mapping is unstable and context levers are exhausted do you hand the problem to weights; factual failures must be replaceable without a retrain. Accept on field-compliance rate, jargon consistency, and whether price questions still hit retrieval — not on a few pretty replies.

## TRAIN-009. Instruction-tuning budget locked at 80k examples: spread to 400 task types, or thicken 50 core types to 1,600 each? How many phrasings per task, what share of chain-of-thought and refusals do you mix in, and how do you prove held-out instruction types are not a memorized catalog?

**Answer:** Spend the budget on covering “see a spec → pick a behavior type,” not on saturating a handful of already-seen tasks. Give each type just enough examples to lock its output contract (a few hundred high-quality pairs often stabilize simple classify/rewrite; multi-constraint or multi-step work may need on the order of a thousand), then spend leftover slots on new task families and alternative phrasings of the same gold label. Keep a small slice of chain-of-thought and of refusals, each paired with “short answer only” / “this should be completed” controls, so those two behaviors are switches the instruction can flip rather than a default register. Evaluate by holding out entire unseen instruction families, plus same-family rephrasings and recombined constraints—do not call a random 10% split of seen tasks generalization.

**Deep dive:** Eighty thousand is a sample budget, not a task budget. Instruction tuning fits P(answer | spec); a changed verb, constraint order, or material placement can leave the training support. Dumping all 80k into about 50 frequent types (~1,600 each) makes those 50 formats rock-solid, but a 51st spec—e.g. “reorder events on a timeline, not by person”—gets swallowed by the nearest rewrite task: fluent, still catalog-matching. Spreading to about 400 types × 200 examples covers more mappings, but each cell barely locks a simple contract: jittery label sets or on-and-off units make within-type gradients fight. A workable cut is to list families first (extract, classify, rewrite, compare, plan, calculate, code, write, multi-turn clarify, meta-instructions such as “shorter / change person”), fill each family until the contract holds, then give the marginal budget to long-tail families and hard constraint pairs instead of cloning a template that already works. Phrasing must be varied on purpose: several surface forms per gold (imperative, question, constraints-before-material, material-before-constraints, limits in the system turn), or the model binds to the slogan. Start chain-of-thought around 5%–15% of rows, then immediately re-check by tokens—an 8% row share of drafts that are 4× longer can be about a quarter of the tokens, so the gradient leans toward “always draft first.” Keep a same-question “final answer only” twin so short instructions can shut the reasoning channel. Refusals have to be positive examples, or the complete-the-request majority pushes “always fill everything”; keep them clearly smaller than completions (try about 2%–8% first, bucketed by harm, missing critical slots, over-scope) and mix easy-to-confuse should-complete items so “looks hard” does not become close. Three hold-outs are all required: (1) instruction types whose whole family never appeared; (2) same family, new template; (3) Cartesian recombination of constraints seen separately (“≤80 words” and “as a table,” tested as “table and ≤80 words”). Report “reasoned when it should not” and “refused when it should not” as their own columns. An in-family split that reuses training templates is not an unseen type.

**Follow-ups:** Chain-of-thought is only ~8% of rows but four times as long as short answers—do you rebalance by row count or by tokens; if whole-family hold-out is poor while rephrasing is strong, are you missing the task concept or the surface form; after refusals hit ~15% and requests missing one fillable slot start getting closed, do you cut refusal count or rewrite “missing but askable” as a clarify, not a shutdown.

**Extended questions:**
- Same task, 12 phrasings vs 2, same total rows: where does held-out rephrased instruction-following come from, and how do you use embedding clusters to show the 12 still sit in one sentence pattern?
- If you lack real families to fill the budget, does rewriting instructions with another model count as a new type? How do you drop “diversity” that still lands in the original cluster?
- If almost all chain-of-thought is math and almost all refusals are safety, what bad habits move into open writing, and which two probes catch them first?

**Reasoning:** The goal is a Cond(spec) that generalizes past the training menu, not an 80k-row catalog the model can memorize. The constraint is a fixed row budget, with long reasoning and refusals distorting the nominal mix via tokens and gradient weight. So thicken a type only until its contract is stable, spend the margin on new families and phrasings, and write reasoning/refusal as gated behaviors with controls. Accept only after whole-family, rephrase, and constraint-recombination tables, with the mix corrected by token share—not by the average on seen tasks.

## TRAIN-010. In one supervised fine-tuning step, what bad habit do you teach if user tokens also enter the cross-entropy? Why is the learning rate usually a notch below the pretraining peak, and which behavior breaks first if you run extra epochs?

**Answer:** The step is the same as language-model training: pack (instruction, answer) → forward → shifted cross-entropy → backward → update the chosen parameters with a conservative learning rate. Labels on user tokens are usually ignored (for example −100); otherwise the model spends capacity copying the question and learns “echo the ask, then answer.” The learning rate sits below the pretraining peak because you are already in a usable basin; a large step shoves the general prior first. Extra epochs first break surface n-grams: the model starts quoting demonstrations verbatim, refusals loosen, or a training catchphrase becomes the task format.

**Deep dive:** Prompt tokens still enter the forward pass because the answer distribution is conditioned on them; the mask only stops gradients from the “predict what the user just said” path. Full fine-tuning updates every W; PEFT lets only the add-on or prefix receive updates; the loss definition does not change. Learning-rate magnitudes are illustrative: full SFT often starts near 1×10⁻⁵, LoRA can sit a bit higher (for example 1×10⁻⁴), both with warmup and early stopping on a validation set — do not copy the pretraining peak. A tiny effective batch makes an already narrow task gradient noisy; a huge one blows activations first. With a few hundred demonstrations, watch the train/validation gap at 2–3 epochs; more epochs rarely buy new skill and mainly raise verbatim parroting and membership-inference risk. Use this loop when format or voice must live in the weights; if you only need facts, do not pour more steps.

**Follow-ups:** In multi-turn data, should earlier assistant turns enter the loss, and what do you miss if you train only the last assistant message; loss is already low but field compliance does not move — do you inspect the mask, the template separators, or the learning rate; if you change PEFT and the learning rate together, what single contrast lets you say “update surface, not step size.”

**Extended questions:**
- Why does putting the system prompt into the loss sometimes make the model echo internal rules into user-visible text?
- Duplicating one demonstration ten times for a single epoch versus seeing it once per epoch for ten epochs — how do the overfitting shapes differ?
- If you compute loss only on the first JSON key and ignore the rest, what does training bias toward?

**Reasoning:** From “learn the answer distribution conditioned on the instruction,” the loss must point at answer tokens; from “keep the pretrained basin,” use a small learning rate and few epochs. Draw which parameters get gradients and which tokens return loss, then treat parroting and overfitting as default failures of this loop, not a separate curse. Accept on validation loss, field compliance, and a small general suite versus the base — not on training CE near zero.

## TRAIN-011. You have 200 gold pairs and expand them to 10,000 with a larger model before SFT. In which steps does the student amplify teacher hallucinations, and which filters are mandatory?

**Answer:** Amplification happens in three steps: the teacher invents slots with no evidence and nothing filters them; synthetic instructions crowd around a few templates near the gold, so the student freezes that bias; the synthetic count dwarfs 200, so the gradient is dominated by teacher style. Filters you cannot skip: near-duplicates versus gold and versus each other, schema/rule checks, entailment or tool checks on retrievable facts, toxicity and PII, and overlap with the eval set. Mix synthetic with gold on a ratio (try 1:1 first) and keep a source tag; the teacher’s self-score is not a sufficient quality signal.

**Deep dive:** A typical pipeline: extract task patterns from the 200 seeds → teacher rewrites instructions (new entities, new edges) → teacher or rules write answers → filter → mix with gold and train. Hallucinations enter at steps two and three: on “order status” the teacher invents a plausible logistics hop; without a check against system records, the same fake hop repeats across 10,000 rows and the student treats it as domain knowledge. Diversity collapse is common too: rewritten instructions look different but embeddings form one blob, equivalent to copying the 200 rows fifty times. Filter in layers: (1) string or simhash dedup and length outliers; (2) JSON schema, enums, required fields; (3) check what you can (ticket-id format, amount reconciliation) and mark the rest “not auto-trusted,” then down-weight or drop; (4) toxicity, user abuse, PII; (5) longest common substring or neighbors versus val/test, so you do not paint the score. Human spot-checks should sample by cluster, a few per cluster, not 20 random rows—random draws miss systematic errors in small clusters. Upsample gold or up-weight its loss so, for example, 9,800 synthetic rows do not drown 200 truths. Boundary: when teacher and base are the same family, the student copies teacher boilerplate and confident errors faster; open narrative tasks have weak filters, so keep the synthetic fraction lower. The aim here is coverage of rare edges, not cloning the teacher’s full distribution.

**Follow-ups:** What do you do if filters kill every long-tail edge; if the teacher is self-consistently wrong (same invented tax rate every time), will a majority vote let it through; should you deliberately generate bad answers as negatives.

**Extended questions:**
- Design a filter funnel: what error each layer drops, and the spot-check rate you will fund.
- As gold:synthetic moves from 1:1 to 1:20, which two curves tell you to stop?
- How do you show the student learned the task rule rather than the teacher’s catchphrases?

**Reasoning:** The goal is coverage from synthesis, not rewriting the student with the teacher’s prior. The constraint is that teachers err stably and volume will overpower gold. Verify first, then mix, and tilt the gradient toward gold. Accept on held-out real gold and adversarial edges, not on self-consistent accuracy on the synthetic set.

## TRAIN-012. You pulled 8,000 live support conversations for SFT. Which turns belong in the training set, and which will teach the model the wrong behavior?

**Answer:** Keep turns whose intent is clear, whose final reply a human or business rule already marked acceptable, whose roles are complete, and whose tool calls match the schema. Drop or rewrite turns that still contain raw national-id / phone / card numbers, pasted macros, agents’ own bad promises, a hallucinated model reply treated as gold, or the same user question paired with conflicting dispositions. Split train/val/test by conversation or user, not by random turn, or adjacent sentences of one complaint leak. Keep missing-field and “hand off to a human” dialogues as refuse/handoff positives; do not delete them as noise.

**Deep dive:** Raw logs are not a dataset. A usable example at least has a normalized role sequence, the user-visible input, the desired assistant output, and optional tool observations. A practical path: conversation segmentation → PII scan and hash replacement → near-dedup (simhash or normalized hash) → rule filters (empty replies, “okay” only, obviously unfinished) → conflict detection (same user text, different canonical action) → stratified sample into train/val/test by conversation id. Two contaminations matter: treating the then-live model’s bad reply as the label (supervising yesterday’s error); pasting internal ticket notes, debug prefixes, or whole retrieved passages into the assistant role (teaching the model that privacy and scratch notes are product copy). Tool tasks must keep legal function names and JSON shapes; a trajectory missing a closing brace is better left out. Stratify by the live class prior, but oversample rare incidents (fraud, escalation) or the gradient drowns in “where is my package.” Magnitudes: 8,000 conversations shrinking to one or two thousand true gold rows after cleaning is normal; fewer and clean beats more and dirty. Keep a source tag on each row (human rewrite / rule rewrite / replayable ticket id) so you can trace failures. Boundary rows (abuse, requests for disallowed actions) should be written as correct refusals, not vanish from the set, or the model only looks good on polite tickets.

**Follow-ups:** If a conversation changed disposition mid-thread, do you keep the new policy, keep both, or drop the whole thread; should live inventory numbers inside tool observations be written into the supervised text; if val is split by conversation but test is still split by time, which leak do you miss.

**Extended questions:**
- Write pass/drop rules for the cleaning pipeline and, under stated assumptions, estimate how many of the 8,000 conversations survive.
- How do you detect “one question, two golds” without relying on exact string match?
- If refuse/handoff rows are 2% vs 20% of the train set, which live behaviors does each mix skew?

**Reasoning:** The goal is that the supervision signal equals the assistant behavior you actually want. The constraint is that logs mix PII, old model errors, and conflicting policies. Isolate splits by conversation first, then filter on privacy, consistency, and schema legality; count rows last. Accept on held-out conversation accuracy and leakage checks, not on the pre-clean count.

## TRAIN-013. One 7B backbone must carry 12 departmental voices: storing a full copy per department versus freezing the base and training a tiny parameter set. What do you trade in disk, rollback, and cross-department interference?

**Answer:** Full fine-tuning gives each department a complete weight file. Capacity is high, but one 7B bf16 copy is about 14GB, twelve copies are hundreds of gigabytes, rollback means swapping a whole pack, and optimizer state raises training memory again. Parameter-efficient fine-tuning freezes the base and trains a small set such as low-rank matrices, bottleneck modules, or prefixes: one backbone plus twelve add-on files, often tens to a few hundred MB, and rollback is unloading that file. Departments stay isolated by default; interference appears only if someone adds several add-ons into the same weights.

**Deep dive:** On the full path every trainable parameter has a gradient; Adam-style optimizers also keep first and second moments, so peak training memory is often several times the weight footprint and needs sharding or activation checkpointing. On the PEFT path the base can stay frozen and even low-bit, trainable parameters are often 0.1%–2% of the base, and optimizer state is sized to that small set. At inference, linear LoRA-style deltas can merge into W and match base latency; prefixes and nonlinear bottlenecks cannot merge for free and keep an extra branch in the forward pass. Boundary: with a few hundred departmental examples, full updates readily wash out general ability, so the small PEFT degrees of freedom are safer; if the goal is a language or reasoning-depth shift and data is in the hundreds of thousands, a small add-on can underfit and full updates earn their capacity. “It trains” is not the same as “each department deserves another 14GB.”

**Follow-ups:** If twelve add-ons hot-load in one process per request, how do you avoid a memory spike at load; if one department’s data leaked another’s confidential honorifics, is isolation the add-on file or the training ACL; if compliance says departmental weights must vanish from disk after unload, why is merging into the base harder to erase.

**Extended questions:**
- After the backbone moves to the next 7B revision, must all twelve add-ons be retrained, and what evidence decides?
- Two voices are opposites (one terse, one mandatory apology boilerplate). Why is sharing one full checkpoint plus a prompt usually worse than two add-ons?
- Only the add-on is trained and general safety regressions fail: do you lower the add-on learning rate or mix safety demonstrations into that department’s set?

**Reasoning:** Start from “12 swappable voices” under “one backbone, rollback, bounded disk and memory,” and compare copying all weights with copying a small delta. Judge add-on capacity from data volume and how deep the rewrite must go; define interference as “whether anyone summed the deltas.” Accept on each department’s task set, one general regression, and whether unloading an add-on restores base behavior.

## TRAIN-014. Each tenant needs a voice, production may keep only one base weight file, and you are not allowed to hot-merge. Learning a set of virtual tokens versus learning low-rank deltas on attention projections: which part of the forward pass does each change, and which one saturates first on strict JSON?

**Answer:** Prompt Tuning learns a short soft embedding prepended to the input — a “virtual history” seen by the first layer. Prefix Tuning concatenates a trainable prefix onto each layer’s attention K and V (or an equivalent prefix state), so every layer carries that virtual history. LoRA does not occupy sequence positions; it edits selected linear operators. Virtual tokens are tiny (length 20 at hidden 4096 is about 8×10⁴ numbers) and spend their capacity on a sliver of context, so they saturate earlier on hard constraints such as strict JSON or tool calls. Low-rank deltas edit the operators and usually reach field compliance sooner on the same data; but if you forbid merging they must keep a BA branch in the forward pass, whereas prefixes naturally leave the W file untouched.

**Deep dive:** Data-flow contrast: Prompt Tuning embeds [P; x] and runs the original stack; P appears as tokens only at layer 0, and deeper layers read it only through attention. Prefix Tuning turns each layer’s K, V into [Pₖ; K], [Pᵥ; V]; prefix length adds to kv_len and the decode cache must reserve those virtual slots. LoRA is y = Wx + (α/r)BAx with unchanged sequence length. Serving: prefix methods can keep a single base file and put tenant differences in a small vector pack, so a hot swap does not write W; the cost is prefix_len extra attention per request, and that length cannot be merged away. Boundary: greetings and a few refusal lines are often enough for soft prompts; for parseable JSON or multi-tool schemas, do not keep lengthening a saturated prefix until it eats user context — switch to operator-level deltas (still unmerged, load BA per request). “Fewer parameters” does not mean “always a better fit.”

**Follow-ups:** Growing prefix length from 16 to 64 spends prefill and KV growth; growing LoRA rank from 8 to 32 does not — who hits an 8k window budget first; why does the same soft prompt often die after a backbone revision; an unmerged LoRA pays one thin GEMM per decode step, a prefix lengthens kv_len — what is each latency curve sensitive to.

**Extended questions:**
- If two tenants’ prefixes are packed on the batch axis and the attention mask forgets the prefix span, how badly do the voices bleed?
- Prefixes only on the bottom layers versus every layer: where in depth does JSON compliance usually diverge?
- If the platform forbids even a BA branch and only allows vectors outside the embedding table, how do you still do multi-tenant voice?

**Reasoning:** Draw the deploy constraint “do not change or merge W,” then classify methods by injection point: input embeddings, per-layer K/V, linear operators. After a merge is forbidden, prefixes fit operations better and operator deltas still win on hard format capacity. Accept with the same JSON gold set for compliance, plus an ops check that only the tenant pack loads and the base file hash is unchanged.

## TRAIN-015. The same LoRA run shows three curves: loss spikes, domain up while general drops, train perfect while val is flat. Which hyperparameter do you touch first in each case, and why not three at once?

**Answer:** Loss spikes: cut the learning rate first (or add warmup / grad clip)—do not raise rank. Domain up, general down: reduce effective update strength—lower LR, fewer steps, drop rank or mix replay if needed; that is a forgetting signal. Train perfect, val flat: cut epochs/steps and check dedup first, then dropout or weight decay; that is overfitting. Turning three knobs at once destroys attribution: a better curve tomorrow does not tell you whether LR or dedup saved it.

**Deep dive:** In LoRA the update is scaled by η and α/r: the effective bypass is (α/r)BA. A common starting point (illustrative; verify in your stack): LR about 1e-4–2e-4, r=8 or 16, α=16 or 32, warmup about 3%–5% of total steps, small weight decay (for example 0–0.01), target modules first q/v of attention. Spikes: η too large or one batch of pathological long rows explodes the grad norm; halve η, clip grads to e.g. 1.0, and check whether packing glued two instructions into one. Forgetting: η and step count too large, so ΔW shoves base behavior aside; a jump to r=64 also raises effective capacity toward full-parameter. Overfitting: repeated rows × many epochs, val neighbors recited; drop to 1–2 epochs and watch val before adding LoRA dropout. Effective batch = micro_batch × accumulation × GPUs; too small looks like a high LR, too large can make the same η too aggressive—do not change it with LR in the same run. Sequence length sets activation memory and truncation: chopping an 8k ticket to 2k drops gold fields at the end; loss looks fine, val is all wrong. Discipline: one knob per run, same seed, same frozen eval pack. Boundary: conflicting labels will not yield to any hyperparameter—return to cleaning.

**Follow-ups:** α fixed, r from 8 to 32—what happens to the effective scale, and must you move α with it; which spikes a 0→500-step warmup kills and which it cannot; if accumulation pushes effective batch to 256, do you scale LR linearly or with the square root.

**Extended questions:**
- Draw a table: symptom → first hyperparameter → items you must not change in the same run.
- Training only q/v versus also adding the MLP—what changes in capacity and overfitting risk?
- Val is flat but live traffic improves—how was the val set built wrong?

**Reasoning:** The goal is one causal answer per experiment. The constraint is that LR, steps, and rank couple into the same ΔW scale. Pick the first knob by spike / forget / overfit and freeze the rest. Watch val and general probes together, not train loss alone.

## TRAIN-016. A reviewer treats “hang a small dense layer beside each linear” as LoRA. Which two matrices are actually added, what must stay frozen, and why is the decode graph identical to the base after a merge?

**Answer:** LoRA does not insert a nonlinear layer. It approximates an update with two thin matrices: for frozen W₀ ∈ R^{d×k}, learn B ∈ R^{d×r} and A ∈ R^{r×k} (r ≪ min(d,k)), and compute y = W₀x + (α/r) BAx. Only A and B receive gradients; if W₀ is not frozen this is full fine-tuning plus extras. Because ΔW = (α/r)BA has the same shape as W₀, serving can form W′ = W₀ + ΔW and drop A, B. Decode is still one original-sized matmul — no extra layer and no extra sequence length.

**Deep dive:** Common attach points are the attention q and v projections, sometimes also k, o, or MLP gate/up projections. For a 7B-class model with width about 4096 and about 32 layers, r=8 on q and v only is millions of trainable parameters, not 7×10⁹. Initialization usually takes small random A and zero B so ΔW starts at 0 and the first step does not shove the base distribution. α/r decouples effective step size from rank; raising r without watching α drifts the increment scale. Rank too low underfits strict formats and multi-constraint voices; rank too high overfits a small set and grows memory and checkpoint size. Implementation trap: if the framework still builds gradients for W₀ or enables a full-parameter learning rate, memory returns to full-update levels and the run is not LoRA even if metrics look fine. Merging is an inference optimization; training must keep A and B separate or you cannot hot-swap by task.

```python
# y = W0 @ x + (alpha / r) * (B @ (A @ x))  # W0 frozen
```

**Follow-ups:** On which tasks does attaching all four projections beat q,v-only on format compliance; after a merge, do you keep unmerged A, B to swap per tenant, or store one W′ per tenant; if you sweep r at fixed α versus α at fixed r, which split better separates “did not learn” from “step too large.”

**Extended questions:**
- If a layer’s W₀ is already served as a low-rank factorization, what shape and numeric conditions must hold before you wrap LoRA and merge?
- Dropout is applied to A’s input in training — why must that path be off when you merge for inference?
- If only the training domain improves and general items drop, do you lower r or pull attach points back from the MLP to attention?

**Reasoning:** From “approximate a weight update in a low-dimensional factor and keep the inference graph unchanged,” write the freeze contract and ΔW=BA shape, then show why a merge is legal (both branches are linear in x). Accept with trainable-parameter counts, per-token logit agreement before vs after merge, and attach-point ablations — not with “there is a small matrix nearby.”

## TRAIN-017. Task modules must hot-plug: a residual bottleneck drops into the layer, the backbone stays frozen, and retiring a task means deleting the module. Which extra GEMMs do you pay at decode, and why can this not merge into W the way a low-rank delta can?

**Answer:** The usual design inserts a down-project → nonlinearity → up-project bottleneck (d → r → d, r ≪ d) on the residual branch after the attention sublayer and/or the feed-forward sublayer, near-zero initialized so it starts near identity, and only those small modules train. W never moves; retiring a task is unloading that module file. At decode, each insertion pays two thin matmuls plus a nonlinearity every step. The branch is not linear in x, so it cannot be written as a ΔW of the same shape as W and added back once. LoRA can, because its increment is the linear map BA.

**Deep dive:** Insertion density is often two sites (after attention and after FFN) or one site per layer to buy latency back. Parameter sketch: one site, d=4096, r=64, 32 layers is about 2×32×4096×64 ≈ 1.7×10⁷ trainable numbers, still far below 7B. The forward step is h ← h + U σ(Dh) (optionally with a tiny LayerNorm). During training the base can freeze completely; multi-task means multiple (D, U) packs. Decode is already bandwidth-bound; extra small GEMMs scale with layers × sites per layer, while merged LoRA pays nothing extra after the increment is folded into W. Boundary: if the product needs zero extra layers and latency bit-aligned with the base, a nonlinear bottleneck is the wrong tool; if the platform hot-loads by task name and wants a little nonlinear capacity inside the module, the bottleneck matches operations better than a purely linear low-rank delta. Do not call adapters, LoRA, and prefixes “insert a small block” as if they were one thing — they edit the residual stream, an operator increment, or an attention prefix, and they fail differently.

**Follow-ups:** After unload, must the forward pass match the numeric base, and which per-layer activation check proves nothing lingered; two sites per layer versus FFN-only — which saturates first, throughput or task score; why Adapter r and LoRA r are not the same capacity unit.

**Extended questions:**
- If you replace the nonlinearity with identity, can this bottleneck legally merge into a neighboring linear layer, and what do you give up?
- Several task modules chained in one layer: does swapping order change the output distribution, and must you pin load order?
- Insert modules only in the back half of the stack: which side do you hurt more, voice or reasoning format?

**Reasoning:** From “hot-plug and unload returns the base,” the trainable piece must be a standalone residual module; from “it contains a nonlinearity,” it cannot merge into W, so decode must pay extra GEMMs. Put latency budget and isolation ahead of capacity: satisfy unload and delay first, then choose r and insertion density. Accept on the task set, a base regression after unload, and the per-token latency increment.

## TRAIN-018. A single 80GB GPU OOMs while initializing Adam, before the first step of 7B full-parameter bf16 training. Spread the per-parameter bytes, then show which rows LoRA and QLoRA actually save?

**Answer:** Optimizer init attaches a master weight and Adam’s two moment tensors to every trainable parameter, so the bill can explode before the first forward. A common mixed-precision ledger (illustrative): about 2 bytes bf16 weight + 2 bytes bf16 grad + 4 bytes fp32 master + 4+4 bytes Adam m/v ≈ 16 bytes per parameter; 7×10⁹ × 16 ≈ 112GB. An 80GB card cannot hold that parameter-state row alone, and activations are not included yet. LoRA shrinks “trainable parameters” from 7B to millions–tens of millions; the base occupies memory only as frozen weights (about 14GB in bf16). QLoRA further stores the frozen base in 4-bit (about 3.5GB plus a little quant metadata). That saves the base-storage row; it does not make every training compute 4-bit.

**Deep dive:** Those 16 bytes are state, not FLOPs. Adam’s first and second moments are fp32 per parameter, so moments alone are 56GB on 7B, plus 28GB fp32 master and 14GB each for bf16 weights and grads. Some implementations drop the fp32 master and land near 12 bytes/parameter ≈ 84GB—still tight on 80GB, and any activation or scratch buffer tips it into OOM. Activations scale with batch, sequence length, hidden size, and depth; gradient checkpointing trades recompute for a lower activation peak, but it cannot shrink optimizer state. Fitting 112GB of state across cards needs ZeRO/FSDP-style sharding: stage 1 shards optimizer state, stage 2 adds gradients, stage 3 shards parameters too. Full-parameter, full-state on one 80GB card is essentially a non-starter. LoRA: frozen W needs one bf16 (or lower) copy, about 14GB; trainable A/B at 0.1%–1% of the model (a few million to a few tens of millions of parameters) often cost under 1GB at 16 bytes each; the rest is activations. At a moderate length (for example 2k) plus checkpointing, a whole card often lands around 16–24GB, so a 24–40GB GPU can start. QLoRA: frozen weights at 4-bit are 7B × 0.5 bytes ≈ 3.5GB; forwards/backwards dequantize to compute precision per the implementation, and LoRA grads/optimizer stay in higher precision, so do not budget peak memory as 3.5GB. You pay dequant throughput and possible quant error. In every recipe, stretching sequence from 2k to 8k usually grows activations fastest, not Adam state.

**Follow-ups:** Which row does 8-bit Adam cut from 4 bytes, and can full-parameter then squeeze into 80GB; once ZeRO-3 shards state, what new communication and trainability costs appear; why can QLoRA lower memory while stretching step time.

**Extended questions:**
- Recalculate 13B full-parameter at 16 bytes/parameter: how many 80GB cards do you need for the state row alone?
- If LoRA r goes from 8 to 64, about how does adapter state scale, and is it still negligible next to a 14GB base?
- Sketch peak-memory composition from “load weights” through the first backward.

**Reasoning:** The goal is to explain OOM at init, before step one. The constraint is that Adam state grows linearly with trainable parameters. Write bytes per parameter, multiply by 7B, compare to 80GB; then show LoRA shrinking the trainable row and QLoRA shrinking frozen-weight storage. Count activations separately; parameter storage is not peak training memory.

## TRAIN-019. Full-parameter 7B bf16 fine-tune, sequence 4k, microbatch 2, activations fill one 80GB GPU; optimizer state is already FSDP-sharded. Turning on activation recomputation: how much extra forward compute buys how much activation VRAM? Which of attention, FFN, and embeddings are worth checkpointing? How do you tell whether throughput goes up or down?

**Answer:** Save only the hidden state that **enters** each Transformer block and redo that block’s forward during backward. Versus keeping every intermediate, the activation peak often drops by a large fraction of an order of magnitude (illustrative: from “layers × per-layer activations” to “number of checkpoints × one block’s recompute workspace”), and extra compute is about one more forward of whatever you checkpointed. Fat FFN intermediates are worth dropping and recomputing; embeddings are small and not worth it; if attention already uses a tiled kernel that never materializes n×n, wrapping the whole block in another checkpoint pays twice. If recompute lets microbatch go 2→4 or sequence fill out, tokens/s often **rises**; if you are already compute-bound and cannot grow batch, you only bought about 20%–40% more step time (illustrative, profile it).

**Deep dive:** Backward needs forward intermediates. At 7B, 4k, microbatch 2, each layer’s residual stream is on the order of `2 × 4096 × d`, and SwiGLU FFN intermediates multiply by the expansion ratio; tens of layers outgrow a sharded optimizer slice—that is this question’s wall, not Adam. Full save: activations grow linearly with L. One checkpoint per block: the forward still runs once, but only the block input (plus RNG if needed) is kept; backward replays the block to rebuild locals. Arithmetically the covered forward is about ×2, so a step moves from ~3 forward-equivalents (1 fwd + 1 bwd ≈ 2×fwd) to ~4, i.e. a constant-factor slowdown, not an order of magnitude. Coarser segments (a boundary every √L layers) trade recompute length against number of saved tensors on very deep stacks. What to pick: (1) FFN intermediates are the largest—checkpoint the block or only the FFN sublayer; (2) tiled attention already does not keep S/P, so an outer whole-layer checkpoint stacks kernel recompute with layer recompute—keep one layer of recompute; (3) token embeddings and the final LM head are relatively small and sit next to the loss—usually not checkpointed. Throughput: `tokens/s ≈ B·S / t_step`. Checkpointing raises t_step, but if peak falls enough that B goes 2→4, the doubled numerator often beats a 1.2–1.4 denominator (illustrative). If B is already capped by data or communication, tokens/s only drops. Measure on the same stack: peak allocated, t_step, and max fitting B or S; do not disable checkpointing only because a single step got slower with B frozen. Boundary: recompute must replay the same dropout / stochastic-depth RNG or forward and backward disagree; under mixed precision, store the compute dtype or a declared downcast copy so a second quant noise is not treated as gradient.

**Follow-ups:** Checkpointing only even layers, odd layers fully saved—do you expect peak and step time to sit between all-on and all-off; sequence 4k→8k at B=2, which activation that grows fastest with S did checkpointing actually cut; FSDP already gathers parameters per layer—does the recompute forward pay that communication again.

**Extended questions:**
- Estimate saved tensors and extra forwards for “save every layer” vs “one checkpoint per block” vs “one every √L layers.”
- How does a table of t_step × peak at B=1,2,4 tell you whether checkpointing exists so you can train, or whether it is hurting an already compute-bound step?
- If a tiled attention kernel already recomputes P, how do you prove a second outer checkpoint paid two attention forwards on that layer?

**Reasoning:** Free 4k × microbatch-2 activation peak for a trainable batch or a longer sequence. Backward must rebuild intermediates, and FFN activations dwarf embeddings. Drop block interiors, recompute on the way back, spend the budget on FFN not already-tiled attention. Decide on tokens/s at the largest fitting B, not on a slower step at frozen B.

## TRAIN-020. If QLoRA stores the base weights at 4-bit, does that make every forward, backward, and optimizer step 4-bit arithmetic as well?
**Answer:** No. Base weights are stored at low bit-width and are usually frozen; at compute time they are dequantized to the compute precision according to the implementation, and it is the LoRA parameters that are trained. Activations, gradients, and optimizer states are not all 4-bit.
**Deep dive:** Memory estimates must include adapters, activations, the optimizer, and temporary buffers.
**Follow-ups:** Why can long-sequence training still OOM? QLoRA only reduces part of the weight storage; activations, temporary buffers, and the optimizer can still be the source of peak GPU memory.
**Extended questions:**
- How do you measure peak GPU memory separately for the model-load, forward, backward, and optimizer-update stages?
- When you change storage precision and compute precision, which quality and performance metrics should you verify separately?
**Reasoning:** Low-bit weights reduce only part of the memory; do not substitute parameter storage size for peak training memory.

## TRAIN-021. Three thousand tickets made LoRA format-stable, but multi-hop attribution barely moved. Raising rank, changing inserted layers, or switching to full-parameter updates: which controls tell you the adapter ran out of capacity versus this data cannot teach the reasoning?

**Answer:** Hold the three thousand rows and the learning-rate scale fixed, and run three one-factor controls: for example raise rank from 8 to 64, expand target layers from attention projections to MLPs, and run a short full-parameter slice at a smaller learning rate (or full-parameter with early layers frozen). If extra capacity still leaves attribution glued to the base while train loss is already low, the data probably lack a learnable reasoning trace. If full-parameter pulls ahead and LoRA still does not move after another rank bump, the low-rank update cannot express the behavior. Exhaust layers and rank before full-parameter: full updates are expensive, hard to roll back, and more likely to hurt general skill.

**Deep dive:** LoRA approximates a weight update as `ΔW ≈ BA` with rank r much smaller than `min(d_in, d_out)`. Format, tone, and field order often lie in low-rank directions and a few thousand rows suffice; multi-hop attribution needs more intermediate computation, which may exceed the subspace or may simply be missing because samples give conclusions without paths. Control hygiene: (1) `r=8` vs `r=64`, with the usual scaling of α with r, and check whether validation attribution falls with the loss; (2) q/v only vs q/k/v/o+MLP; (3) fewer full-parameter steps and a smaller learning rate so the control is not an overfitting contest. Scale: on a 7B, r=64 on all linear layers is still often tens of millions of trainable parameters, far below seven billion; if that is not enough and full-parameter barely moves, do not expect a different trainer to rescue the data. Boundary: a written path cut by max length looks like a capacity miss; a too-large LoRA learning rate that causes forgetting looks like “full-parameter is better” but is a hyperparameter bug. Operationally LoRA can be turned off and loaded per product line—that is why it is a baseline, not a proof of an effect ceiling. Split format compliance from attribution correctness, or a more ticket-like tone will be counted as reasoning progress.

**Follow-ups:** After rank 64, validation loss falls and attribution does not: do you blame shallow labels or an eval that asks for knowledge the set never had; is full-parameter on embedding and lm_head only a fair control; if several product lines must coexist, how would full-parameter give you LoRA-like plug-in rollback.

**Extended questions:**
- Draw a decision tree over data size, depth of the behavior you need to change, rollback need, and memory, and mark where you rule out full-parameter or rule out another rank bump.
- If full-parameter wins a few attribution points and loses more on general instructions, do you still take full-parameter, or split a domain model plus routing?
- How would the effective rank of the merged weight update, before versus after, tell you the low-rank budget is already spent, rather than looking only at validation curves?

**Reasoning:** The goal is better attribution with a reversible setup. The constraints are three thousand rows and the low-rank assumption. One-factor controls split “not enough capacity” from “not learnable from this data”; do not go full-parameter while capacity is unused. Accept on format, attribution, and general skill as three separate scores.

## TRAIN-022. Three LoRA adapters sit on one base (tone, tool calling, locale). Serving wants a single merged checkpoint. When is a weighted sum safe, and when must you route by intent?

**Answer:** If the three adapters share one base, touch the same target modules, and point roughly orthogonal ways (boilerplate vs tool JSON vs lexicon), you can try W' = W + Σ λᵢ BᵢAᵢ and accept only after all three held-out task sets pass. If two ΔW point opposite directions in the same linear layer (locale wants more formality, tone pushes colloquial), a linear sum cancels or writes a chimera. Then route by intent and load one adapter, or merge and repair conflicting layers with a small set—safer than adding blindly. Merge saves extra adapter compute at inference; routing saves cross-task interference.

**Deep dive:** One LoRA learns ΔW ≈ (α/r)BA on frozen W. After merge into the base, inference matches the no-adapter path and the serving topology is simple. Adding adapters requires the same base checksum and the same insert points (all q/v to add layer-wise; mixing MLP and attention must still align by layer). Grid-search λᵢ on each task val set; they need not be 1:1. Conflict check: cosine of each adapter’s ΔW or BA on the same layer; do not add layers near −1. You can also drop small-magnitude deltas and keep only sign-consistent directions before adding, which reduces cancellation—but you still run three eval suites, not just merged loss. Routing: classify intent → load the matching A/B (or keep all three on GPU and branch the matmul). Tool calling and tone often should not fire at full strength together—tools want a cold decode, tone wants warmth—so routing is cleaner than fusion. Sequential merge (fold tools first, then train locale on top) reduces the later task being washed out, at the cost of rewriting the earlier one. The eval matrix is 3×2: per-task score × (merged / loaded alone), plus a cross set where one sentence needs both honorifics and a tool call. Boundary: adapters from different base versions must never be added; different ranks can be zero-padded then added, but that still only makes sense on the same layers.

**Follow-ups:** After averaging λ, tool JSON compliance drops while tone holds—do you retune λ or return to routing; if you load all three without merging, what do you pay in latency vs memory; if the merged model beats every single adapter on the cross set, what does that mean.

**Extended questions:**
- Write the merge formula, and say which coefficient you align first when α/r disagree.
- How do you use per-layer cosine similarity to decide “safe to add” vs “must route”?
- After the merge, only the locale set drops—how do you repair locally without retraining the tool adapter?

**Reasoning:** The goal is one weight file serving three behaviors. The constraint is that low-rank updates on the same W can point backward. Verify same base and same layers, try a weighted sum, and accept on three held-out sets plus a cross set; route if conflicting layers or the cross set collapse. Latency savings cannot outrank task correctness and tool compliance.

## TRAIN-023. Friday review of one failure log shows a stale policy, drifted voice, and shifting field names at once. How do you use a one-layer-at-a-time ablation to decide whether the next cut is the prompt, retrieval, or the weights?

**Answer:** Do not change all three. Freeze the model and decoding parameters, then add or remove one layer at a time in this order: contract, prompt, retrieval, weights last. After a schema check, do field names stabilize immediately? After only a system-rule or few-shot swap, does voice come back? After only an index swap or pinning the current PDF, does the policy answer flip? The layer whose single change kills the failure is the only one you cut next. Fine-tuning all three solders changeable facts, tone, and schema into one ΔW, so a single policy edit forces a retrain and you cannot attribute anything.

**Deep dive:** Choose by change frequency × whether the change must enter the conditional. Field names are a finite enum; post-checks beat gradients: validate JSON after generation, retry or fill defaults—if this layer clears, do not open SFT for drift. A prompt changes the conditional under the current prefix and rolls back in hours, so it is the right scratchpad for voice and refusal wording. Only when the same voice must hold on long and short tickets and the prompt is already crowding out retrieval do you turn style demonstrations into a small SFT. Policy text goes stale: retrieval places the current clause in context so the answer can cite and the snippet can be swapped; an old clause in the weights sits beside the next memo and becomes a confident hallucination. Data-path contrast: prompting is rules + optional few-shot → generate; RAG is question → retrieve → generate with citations; fine-tuning is offline examples → update W or LoRA → a short live prompt. Cost (illustrative): validators and prompts are hours; indexing and citation eval are days; a domain SFT cycle is often weeks. Ablation discipline: flip one switch per replay of the same failing input. Boundary: if fields depend on in-house abbreviations a prompt cannot demonstrate, a narrow “abbreviation → field” SFT is fine—still do not put the tax table or the full policy into the weights.

**Follow-ups:** After tone SFT the model starts rewriting retrieved amounts—how do you prove the style data contaminated facts; if policy changes three times a week, why can a fine-tune release train never catch up; at about 15% schema-validation failures do you retry, rewrite the prompt, or open a fine-tune.

**Extended questions:**
- Draw a one-layer-at-a-time experiment table: each row lists what you freeze, what you change, and which log line decides pass/fail.
- If the product insists on one model for everything, how do you route fact questions vs tone questions so a single fine-tune does not try to patch all three layers?
- The prompt is already 2k tokens and voice still drifts—which ticket classes must a fine-tune set cover before a week-scale cost is justified?

**Reasoning:** The goal is to change the right layer with the cheapest, most reversible tool. Constraints: facts change, formats can be checked, style is what belongs in weights. Attribute the failure to contract, prefix, or knowledge source with single-layer ablations, then escalate schema → prompt → RAG → fine-tune. Accept when a policy update needs no retrain, voice is stable, fields parse, and you can name which single-layer change did the work.

## TRAIN-024. Distilling 70B into 8B, why is matching vocab logits not enough? Should you also distill chains of thought and refusals?

**Answer:** Vocab KL only pulls the student toward the teacher’s one-step distribution where the teacher is already confident. It does not teach multi-step decisions or the error the student accumulates when it rolls out its own tokens. Math, tool use, and multi-step plans need the teacher’s intermediate traces in the supervision. Safety refusals are a different output distribution; if they never enter the mix, the student tracks the teacher on “can answer” and collapses on “should stay silent.” Distillation moves behavior, not weights. Missing traces mean missing behaviors.

**Deep dive:** Common layers: (1) Given a prefix, KL(softmax(z_T/T) || softmax(z_S/T))—soft labels carry more information than hard labels but still align one conditional step. (2) Sequence-level: the teacher writes a full answer, the student does supervised fine-tuning. Easy to run; train prefixes come from the teacher and decode prefixes from the student (exposure bias). (3) Put chain-of-thought or tool traces in the target so an 8B has a chance to learn “decompose, then compute.” (4) Let the student generate and have the teacher score tokens or sequences (on-policy) to close the train/decode gap. 70B→8B is a large capacity drop; the student cannot match the teacher’s full distribution, so sample with product weights: extra hard items, extra refusals, extra “I don’t know.” Risks: teacher hallucinations become confident student errors; open-domain QA only washes out refusals; final-answer-only supervision drops process signal. Pass both a capability set and a safety set before calling distillation done.

**Follow-ups:** Which of forward vs reverse KL sharpens the student, and which flattens it? Why does student-generated text scored by the teacher often keep reasoning traces better than pure teacher imitation? If the teacher’s own refusals are unstable, which behavior should the student match?

**Extended questions:**
- If you distill only final answers, where does an 8B fail on two-step arithmetic versus multi-step proofs?
- How do you set the distillation mix so the student does not copy catchphrases and drop constraints?
- To make 70B cheaper, under which constraints is distillation, quantization, or pruning the better spend?

**Reasoning:** The goal is an 8B that reproduces 70B behavior on task quality and safety. List required behaviors (short answers, long reasoning, refusals, tools), see which of those one-step logits cover, and add traces for the rest. Use sliced evals, not a single headline score, to decide whether chains still need to be distilled.

## TRAIN-025. You want to distill an API teacher’s solution traces into a 7B model for offline use. What capability moves if you train on final answers only, on token distributions, or on step-by-step reasoning? Which uses must the contract and data terms veto before any of that starts?

**Answer:** Training on final answers only is ordinary supervised imitation: you move format and conclusions, not the teacher’s uncertainty or its near-miss alternatives. If you can get token distributions, a temperature-softened KL or CE moves probability mass rather than the argmax, which is stabler for short answers and classification. Training on step-by-step reasoning moves the intermediate path, which helps solving and also amplifies the teacher’s wrong derivations. On contracts and data terms, veto three uses before any technical choice: terms that forbid training other models on the outputs; prompts or outputs that contain protected material you have no right to train on; logs that contain personal data without a processing basis.

**Deep dive:** Technical path: the same prompts go to the teacher API → store answer text, and logits or logprobs when the API allows, plus optional reasoning → the student takes CE or KL at the matching positions. Many APIs return text only, so so-called distillation collapses to synthetic demonstration SFT with no soft labels. A temperature such as τ>1 raises the teacher’s near-miss tokens so the student learns “what else was sayable,” not one canonical sentence. Scale: teacher calls are billed per token; a hundred thousand long reasoning traces are often more expensive than the student’s GPU time, so drop traces that fail a checkable rule (wrong answer, broken format) before you amplify teacher errors. Compliance is general here (the governing contract and jurisdiction control the details): (1) whether outputs may be used for training, and whether training a model that substantially substitutes for the service is banned; (2) if the teacher recited protected text, the student will memorize it again; (3) names, accounts, and medical details in prompts and traces must be stripped or justified; (4) once student weights are distributed, the license chain must still be explainable. Keep prompt hashes, teacher model version, and permission records for audit. Boundary: swapping a layer of parameters does not change the rights in the outputs; distillation is not a wash. Do not confuse this with continued pre-training on your own corpus—that review is about your sources, not API outputs.

**Follow-ups:** If the teacher returns text and no logits, how does the evaluation protocol differ from true soft-label distillation; if the terms mark reasoning traces as non-storable, how do you change the training target without violating them; if the student scores higher than the teacher on problem types the teacher usually misses, is that successful distillation or filter bias.

**Extended questions:**
- Write a pre-start checklist: rights you must have, uses that are forbidden, and provenance fields that must land in the logs.
- On the same short-answer set, where do soft-label distillation and answer-only training usually differ in student overconfidence (calibration error)?
- If a teacher output is found to contain a protected code fragment, do you delete and retrain, try local unlearning, or retire the whole model, and on what basis?

**Reasoning:** The goal is to compress teacher capability into an offline smaller model; the constraints are what signal the API can provide and whether those outputs may be used for training. Veto illegal data paths by contract first, then pick the loss by whether you need conclusions, distributions, or processes. Held-out quality and a permission audit must both pass.

## TRAIN-026. Task accuracy rose 8 points after fine-tuning, but tickets say the model is “wrong with more confidence.” Which cuts was the eval suite missing?

**Answer:** You likely measured only in-distribution task accuracy and skipped calibration, refusal, checkable facts, and general regression. Fine-tuning pushes the model toward “always emit a complete answer,” so it invents a field when it should abstain—and offline accuracy still rises. A release-blocking suite needs at least: a held-out set isolated from the early-stop val set, format/schema compliance, answered-when-should-refuse, whether citations or tool results were rewritten, a general and safety pack frozen before training, and a human rubric stratified on live traffic. After launch, slice “confidently wrong” tickets on their own; do not watch the average alone.

**Deep dive:** An “+8 points” from a val set that overlaps training is watery: near-duplicates and the same template with two entities swapped get counted as generalization. The held-out set must split by conversation or time and report n-gram or embedding-neighbor overlap with train. Confident error is a calibration problem: mean confidence on wrong rows (model probabilities or self-reported confidence) and the rate of “should abstain but answered.” Fact items should be split into claims and checked for entailment against retrieved spans or tool returns, not string-matched to one gold sentence—after fine-tuning the wording moves, exact match false-kills, and hallucinations slip through. Safety and refusal often fall while domain accuracy rises, because domain data rarely contain “I cannot do this.” Cost and latency are regressions too: longer answers masquerade as more professional. Human review uses a fixed rubric (correct, partial, hallucinated, tone) drawn from the live prior, not from demos. The control is the pre-fine-tune model on the same base and decoding parameters, or some of the 8 points is sampling noise. Boundary: if open generation has no unique gold, do not ship on an uncalibrated judge model saying “better.”

**Follow-ups:** The held-out set has 80 items—how wide is an 8-point swing, and can you ship; how do you tell real task gain from a model that learned the eval template; when live thumbs-up fights claim-level faithfulness, which one blocks the release.

**Extended questions:**
- Write a ship gate: which metrics must not drop, and which may trade latency for accuracy.
- How do you build a “missing field ⇒ must abstain” slice aimed at confident errors?
- If the output-length distribution shifts about 40% to the right after fine-tuning, how do you keep that out of the quality score?

**Reasoning:** The goal is to show live risk went down, not to paint a score from the same distribution as training. The constraint is that fine-tuning rewards “always finish the answer.” Split eval into held-out task, calibration/refusal, fact checks, capability hold, and traffic-stratified human review. Missing any cut means +8 is not a ship reason.

## TRAIN-027. The hospital wants discharge summaries that absorb local abbreviations and never invent lab values. Which behaviors go into the weights, which stay in retrieval, and which must stay with a clinician?

**Answer:** Put stable behavior in the weights: section order used on this campus, how abbreviations expand, which field classes to cite, and writing “not seen” when a lab is missing. Lab numbers, same-day orders, and pathways that expire belong in retrieval or a structured-chart API; generation must point back at source fields and leave a blank on mismatch. Diagnosis, treatment advice, and whether discharge meds are appropriate require a clinician’s sign-off; the model may only draft. De-identify training data and use expert-edited summaries as gold—not unreviewed historical drafts that already hallucinated.

**Deep dive:** Fine-tuning in a high-stakes domain targets format and terminology, not “become the department’s knowledge base.” Data path: pull structured fields from clinical systems → retrieve or slot-fill a “usable fact pack” → the model writes sections in the hospital template → rules check (every number found in the pack, abbreviations on a controlled list) → a clinician edits and signs. SFT rows should be fact-pack + acceptable summary, with loss on the summary, including refuse-to-invent positives such as “if potassium is absent, write not seen.” Continued pre-training on an unfiltered guideline corpus plus three years of notes will memorize identifiable trajectories and import privacy risk with the hallucinations. Legal opinions and financial research memos are isomorphic: boilerplate, sectioning, and regulator phrasing may enter weights; current clauses, positions, and rates come from retrieval or systems; legal liability stays with a person. Evaluation is expert scoring on “is every number traceable, is the abbreviation campus-standard, did the draft add an order,” not general fluency. Shipping needs a disclaimer and an audit log (fact-pack hash, model version, clinician diff). Boundary: ambiguous abbreviations (the same token as a patient tag and a lab name) are resolved by a controlled vocabulary, not by hoping the weights disambiguate every clash.

**Follow-ups:** The fact pack is missing a field and the model fills a “typical normal”—which layer intercepts; with only 150 expert golds, do you expand format or expand case facts; if the same pipeline moves to equity research, which mapping changes.

**Extended questions:**
- List at least five discharge data classes that must never enter the weights and must come from system fields.
- If the checker is string match, how do you avoid false kills or misses on “K⁺ 3.8” vs “serum potassium 3.8 mmol/L”?
- If clinicians rewrite about 30% of sentences per note, did fine-tuning learn the template or is it still inventing content?

**Reasoning:** The goal is stable campus voice with traceable numbers. Constraints: facts change, and professional liability cannot live in the model. Split stable behavior / changeable facts / professional judgment into SFT, retrieval or APIs, and human sign-off. Accept on number-trace rate and clinician edit volume, not on whether the note reads smoothly.

## TRAIN-028. After fine-tuning, the model states a retired rate table as current policy, and the same number reappears under rephrased questions. How do you tell dirty samples written into the weights from base-model hallucination, and do you clean-and-retrain first or move facts out of the parameters first?

**Answer:** Run three controls on the same question: the pre-finetune base, the current model, and a retrieval version whose context contains only the current rate table. Correct before fine-tuning and a stable recitation of the expired number after means dirty supervision entered the weights. All three invent and the number jitters with sampling: generation hallucination. Retrieval changes the answer and no-retrieval does not: mutable facts should never have been trained into parameters. Online, route rate slots to retrieval or a rule table and block expired wording; offline, reverse-search and delete or rewrite conflicting samples, then continue-train in small steps. Do not add more epochs on the dirty set.

**Deep dive:** Fact errors from dirty data have a fingerprint: the same amount, date, or clause id survives paraphrases, and you can often recover an almost identical wrong sentence from the training set by string or near-neighbor search. Base hallucination looks like sampling noise: change temperature or wording and the number moves. Debug path: wrong number → reverse-search training rows → check annotation time against the authoritative source → measure that source’s share of the loss. A few dozen expired rows can overwrite a correct prior if the set is small, over-epoch’d, or oversampled. Mutable facts (rates, inventory, legal effective dates) belong in retrieval or tools; fine-tuning should teach citing, stating an effective date, and refusing stale information. Retraining may take hours to days; a retrieval patch can cut live errors first. Boundary: when correct and incorrect rows coexist for one entity, deleting the bad ones is not enough—you must add a correct demonstration with an effective date, or the hole is filled by the base model. The eval set must include expired-versus-current pairs, or reciting a dead table will look like domain accuracy. Do not “cover” the error with a new batch of synthetic rates unless that source is already aligned to the authoritative table.

**Follow-ups:** If reverse-search finds no literal dirty sentence, only paraphrases, do you still call it a data problem; after the retrieval patch ships, the no-retrieval fallback still states the old number—is that fallback allowed; when a small continue-train fixes one entity, how do you keep neighboring entities from drifting.

**Extended questions:**
- Design a minimal reverse-search: from a number the model uttered, recover hit count and timestamps in the training set, and say at what hit count you stop training.
- If facts change every week and fine-tuning cannot keep up, which fields must never become SFT target tokens?
- How would “accuracy with retrieval / accuracy without retrieval / conflict rate against the training set” show that the fix came from cleaning data, not from a more fluent hallucinating checkpoint?

**Reasoning:** The goal is current, traceable facts. Use the three-way control to split dirty weights, hallucination, and missing retrieval, then repair in order: block production, clean data, keep mutable facts out of weights. Accept on conflict pairs and reverse-search hits, not on a domain-total score.

## TRAIN-029. A barely paraphrased training ticket appears in eval, and the model recites the ticket id and the internal note. How do you tell memorization from learning the same script, and which leak layer do you cut first without taking the service down?

**Answer:** Paraphrase and blank-out: replace the ticket id, amounts, and unique verbal tics with same-structure new values. If the model still emits the old training id, that is verbatim memory; if it reuses the script and fills the new slots, that is generalization. Without downtime, first intercept near-duplicates and identifiers at decode, refuse or rewrite outputs that are highly similar to training text, and drop cached prompts that trigger this span; then unload the adapter or roll back the checkpoint. Do not add epochs “to see if it forgets”—that usually stamps the memory in harder.

**Deep dive:** Small, repetitive fine-tune sets absorb unique n-grams easily: a few hundred to a few thousand rows, many epochs, near-duplicates left in, learning rate a bit high. Train/validation loss gap is not enough. (1) Probe with rare entities that exist only in training (membership exposure). (2) Score longest common substring or similarity quantiles against the training set; near full-sentence overlap is a leak. (3) Build unseen same-structure items; correct slots must track the input. Fix in two layers: the serving layer immediately cuts output (identifier filters, refuse high-similarity training text); the training layer deduplicates, cuts epochs and learning rate, adds dropout or weight decay and early stopping, and retrains after deleting sensitive rows. Boundary: a standard greeting or an intentional disclaimer matching the set is not a leak; reciting an internal note is a security incident and must not be filed as “the tone is a bit like the training set.” Fewer LoRA parameters do not guarantee no memorization—a unique identifier seen a handful of times can still stick. Do not “fix generalization” by feeding more copies of the same tickets. Done means unique training entities no longer appear online and the weight side has deleted or retrained, not that an output filter was added.

**Follow-ups:** Validation loss is still falling but membership entities already extract—which signal do you early-stop on; if you only block output and the ticket id is still in the weights, is that closed for the security team; how would you experimentally compare verbatim recitation rates of LoRA versus full-parameter on the same small set, instead of guessing from tone.

**Extended questions:**
- Write a minimal leak test: ten training items with unique entities, ten unseen same-structure items, and the pass bar for each.
- Dedup by literal string or by semantic neighbors—if you miss near-duplicates that only changed the greeting, what happens after launch?
- How do you show that the online intercept works and also give a retrain-after-deletion schedule, rather than narrating the event as ordinary overfitting?

**Reasoning:** The goal is to stop leaking training-unique content while keeping the script. Paraphrase and blank-out separate memorization from generalization; cut serving output first, then change data and training strength. Membership recitation must fall and hold-out task quality must hold before you call it fixed.

## TRAIN-030. Domain loss is still falling, but general probes (refusal, simple arithmetic, open QA) are already sliding—is this catastrophic forgetting or ordinary overfitting, and which knobs do you turn mid-run?

**Answer:** Split two curves. If train and val loss on the new task both fall and only old skills drop, that is catastrophic forgetting. If new-task val loss is already rising and old skills are messy too, it is closer to overfitting or a blown run. Forgetting is sequential training rewriting features that still served old inputs; the model has no constraint to keep those maps. Mid-run, first cut the learning rate, early-stop at a step where general probes have not collapsed, and mix a slice of general instruction and safety rows into every batch as replay. If full-parameter updates are still crushing the general score, freeze the base and train LoRA instead of adding epochs.

**Deep dive:** Overfitting is diagnosed on the same task: train loss far below val, or near-duplicate val rows recited whole. Forgetting is diagnosed off-task: domain classification still rises while a frozen general pack (short math, commonsense QA, safety refusals, following unrelated instructions) slides monotonically. Mechanically, full-parameter updates let ΔW overwrite old feature directions; if the domain set is narrow (all clinical tone or contract boilerplate), the gradient pushes general directions away. LoRA confines the update to a low-rank bypass with W frozen, so the forgetting surface is usually smaller—but a very large rank plus a large learning rate still changes the effective compute through ΔW = BA. Knobs in order of invasiveness: (1) halve the learning rate (domain SFT often moves from, for example, 2e-4 down to about 5e-5, depending on the implementation); (2) cut steps/epochs and early-stop on the general probes, not only domain val; (3) mix about 10%–30% general instruction and safety refusals into each batch as replay; (4) add a KL or logit constraint to a reference model; (5) fall back from full-parameter to PEFT. Evaluation must be dual-track: domain slices plus a general/safety pack frozen before training, run every N steps—do not wait until the run ends. This is a mid-training brake, not a post-hoc repair. Do not leak the probe set into training to “paint the dashboard.”

**Follow-ups:** If the general probe has only 50 items and 4 drop, is that forgetting or noise; after replay, domain score gives back points—how do you retune the mix; refusals drop but math holds—which feature class was rewritten.

**Extended questions:**
- Design a forgetting dashboard: at least four domain-irrelevant slices and the early-stop rule you would set.
- Why can cutting epochs without cutting the learning rate still wipe safety behavior in the first few steps?
- When LoRA rank goes from 8 to 64, by what mechanism does forgetting risk rise?

**Reasoning:** The goal is domain gain without covering old maps. The constraint is that SGD only optimizes the current batch loss. Separate forgetting from overfitting with dual-track curves, then shrink the update via lower step size → replay → fewer trainable parameters. Accept when domain gain and the frozen general/safety pack are jointly tolerable, not when domain loss alone looks good.

## TRAIN-031. A 7B student nearly matches a 70B teacher on short QA but lags on multi-step reasoning and tool recovery. How do you decide to add traces, add a verifier, or route?

**Answer:** Split failures into “right format, wrong step,” “right steps, no recovery,” and “no plan at all.” Near-parity on short QA means style and shallow knowledge already transferred; the reasoning gap usually means the student cannot hold long dependencies, or the teacher data is final answers only. Prefer process supervision on traces that an external checker has filtered. If the gap stays systematic after that, route by difficulty—student on easy items, teacher on multi-hop or tool loops—instead of forcing a small model to be a full stand-in.

**Deep dive:** Distilling final answers only teaches a surface distribution; unseen numbers or a tool error leave the student unable to correct itself. Better data: the teacher writes steps, a calculator, unit test, or rule drops bad traces, then the student is trained with step-level loss. Mine hard prompts where the teacher is right and the student is wrong; do not restack easy items. At similar FLOPs the student is shallower and narrower, and a very long chain may already exceed the context it can use. A routing threshold can be self-consistency across samples or a small verifier reject; escalate on disagreement. Bucket the eval—single-hop facts, multi-hop calculation, tool recovery—so short-QA averages cannot hide the hole.

**Follow-ups:** The teacher is wrong sometimes; how do you keep bad traces out of the student? How does the gradient differ between process supervision and loss on the final answer only? If routing leaves hard items on the student, how do you catch that online with accuracy and escalate rate together?

**Extended questions:**
- Sketch a minimal “teacher trace → verifier filter → student SFT” pipeline. What does the verifier look at for math vs code?
- If the student shines on seen templates and collapses when only the numbers change, is it memorizing traces or missing the algorithm?
- When is growing the student cheaper than routing to the teacher forever?

**Reasoning:** The goal is teacher-like hard-item quality under a latency and cost cap. Bucketed eval must show the gap is multi-step reasoning; then compare better traces versus a larger model. If process data does not close a systematic gap, you are out of capacity or test-time compute and should route, not distill harder. Accept with hard-item accuracy, escalate rate, and cost per request.

## TRAIN-032. Domain full-parameter weights are already on disk and general skill has dropped; retraining is forbidden. How do you linearly interpolate or add/subtract task vectors between base and fine-tuned weights, which two validation curves pick α, and why is that line useless after a tokenizer change or a total style collapse?

**Answer:** Write domain fine-tuning as a displacement from the base, τ = W_ft − W_0. Post-hoc repair walks the segment W(α) = W_0 + α τ, i.e. (1−α)W_0 + α W_ft; other task vectors from the same base can be added or subtracted instead of rerunning the optimizer. Do not default α to 0.5: sweep a held-out domain axis against a general axis and take the knee that clears the general floor while keeping most of the domain gain. The line is only meaningful when the two checkpoints share structure, a one-to-one vocabulary, and a fine-tune step that still sits in a linearly connected basin. If the vocab does not line up, or the output has collapsed into one register and walked far away, the midpoint is a model that can do neither side.

**Deep dive:** This is surgery in weight space after training: no replay corpus, no learning-rate edit, no new run. It rests on a repeatedly observed geometry—along the path from the base to the domain optimum, the W_0 end is stabler and more general, the W_ft end scores the task higher, and the mid-segment often keeps a large share of both, which is just shrinking an oversized ΔW. Align the two state dicts (same keys, same shapes, same precision recipe) and mix per parameter. A LoRA checkpoint collapses to W_0 + α·(α_lora/r)BA: you are only scaling an existing update, not materializing a dense W_ft.

```python
W_a = {k: (1 - a) * W0[k] + a * Wft[k] for k in W0}
```

Task vectors are the same linear arithmetic: τ_domain = W_ft − W_0. If you also have a general-instruction vector τ_sft trained from the same W_0, try W_0 + α τ_domain + β τ_sft. If you have a small increment τ_style that is almost only register, try τ_domain − γ τ_style, aiming to subtract tone and keep entities. α must be chosen on two axes, not a single average: x = domain hold-out (entities still right, order still right); y = a general pack isolated from the domain set (short QA, following unrelated instructions, safety refusals). Sweep α from 0 to 1 in steps of, for example, 0.1, then refine near the knee. A common shape (illustrative—read your curves): α=1 is domain-max and general-min; dropping α to about 0.4–0.7 buys back a chunk of general skill while giving back only a little domain. A nearly kneeless diagonal is a convex compromise, not a free lunch. The line is undefined or useless when: (1) the tokenizer or vocab changed—embedding and lm_head rows do not correspond, new tokens have no row in W_0, and zero-pad only injects noise on the lexical face; (2) style has fully collapsed—a high LR, many epochs, and a razor-thin domain pushed W_ft out of a linearly connected basin with W_0, so the midpoint has high loss and either garbles two registers or answers ordinary arithmetic in a clinical-chief-complaint voice, and no α clears both gates; (3) the base never had the skill (no instruction following to recover)—interpolating toward W_0 only returns continuation, it does not invent a general assistant; (4) depth, width, or positional-base differ—there is no per-parameter correspondence. Facts or refusal policies present in neither checkpoint cannot be created by α either.

**Follow-ups:** At α=0.4 the general score clears, but the product still wants domain tone—do you raise α, or keep the knee and put tone in decoding constraints; when you only have one LoRA, what “return to the true W_0” ability does sweeping α lose relative to dense interpolation; if the data used to build τ_style also carries terminology, which table tells you necessary entities were subtracted with the register.

**Extended questions:**
- Draw the two-axis plot for α∈[0,1] and mark a shippable knee, a kneeless must-compromise, and a midpoint that collapses both axes (abandon interpolation).
- Why does interpolating a domain run on a base that never saw instruction tuning fail to restore general following, and which extra task vector would you need to add?
- Averaging several domain checkpoints (a soup) versus interpolating base↔one domain: which damps training noise and which damps domain displacement, and when do you chain them?

**Reasoning:** The goal is to shrink an oversized domain step without retraining, so general skill stays above a floor and most domain gain remains. The constraint is that only existing checkpoints can move, and a linear mix needs per-parameter alignment plus basin connectivity. So write W_0 + α τ and pick α on the domain×general sweep; if the vocab is misaligned or the register has collapsed and walked off, declare failure instead of treating α=0.5 as a compromise. Accept on the two scores at the knee, not on whether the weights “look half-and-half.”

## TRAIN-033. SFT runs on 8×A100 with instruction pairs whose median length is about 180 tokens, max length 2048, and a naive one-sample row that is about 70% pad. When you pack several (prompt, response) pairs into one row, how do you isolate causal attention per sample, why must position ids restart at 0, which tokens does the loss mask cover, what spurious conditional does naive concatenation teach, how do tokens/sec and steps/sec move, and what breaks when a single sample is already near 2048?

**Answer:** Several samples may sit end to end in one row and still compute as independent short sequences. Attention is block-diagonal causal (a variable-length interface such as cu_seqlens): tokens in A may see only A, never B, and pad is not content. Position ids restart at 0 on every sample so the second sample does not enter RoPE at position 900. Vanilla RoPE inner products depend on position deltas, so a constant shift inside one sample preserves relatives; a live request still starts at 0, and YaRN, NTK, or a cos/sin table indexed by the absolute id all read that absolute index, so the training phase has to match inference. Loss sits only on response tokens, including the response's own end-of-turn id; prompt and pad labels are ignored. The first position of the next sample must be ignored too, or the usual "logits[i] versus labels[i+1]" shift trains A's last position to predict B's first token. Concatenate without isolation and the model fits P(response_B | sample_A + prompt_B). At inference sample_A is absent, so that conditional is false. About 70% pad means roughly 0.3×2048≈614 real tokens per row — that is the mean. A median row of 180 is actually 1−180/2048≈91% pad. After packing replaces pad with other real samples, fleet-average useful tokens can rise by about 3×. If the FFN already ran at width 2048, steps/sec stay about the same and the gain is useful tokens per step. A sample already near 2048 has almost no tail to fill, and packing does not extend a sample that is over 2048.

**Deep dive:** Pin the boundary with two 180-token samples. A is prompt 100 + response 80. B is prompt 120 + response 60. The pack is 360; there is no need to pad the picture out to 2048.

```text
idx    0........99  100.....179  180.......299  300.....359
piece  A prompt     A response   B prompt       B response
pos    0........99  100.....179  0.........119  120.....179
attn   |------- A causal -------|  |-------- B causal --------|
label  ignore       A tokens     ignore         B tokens
```

```python
ids = list(range(360))            # stand-in ids; only alignment matters
labels = [-100] * 360
labels[100:180] = ids[100:180]    # A response, including its end-of-turn id
labels[300:360] = ids[300:360]    # B response
pos = list(range(180)) + list(range(180))
cu_seqlens = [0, 180, 360]        # block-diagonal causal, not one 360-triangle
# logits[i] trains against labels[i + 1]
assert labels[180] == -100        # position 179 does not predict B
assert labels[100] == ids[100]    # position 99 predicts A's first response token
assert pos[180] == 0 and pos[179] == 179
```

Three switches block three different bugs. A block-diagonal mask (or a document id: attend only if the doc ids match and the column is at or before the row) stops B's hidden state from reading A. Resetting position ids stops the RoPE phase from disagreeing with inference; it does not stop cross-sample attention, and neither does an EOS separator. The label stops the boundary cross-entropy: even with attention cut, if labels[180] is still B's first token, position 179 is trained to predict another sample. The opposite is also true: mask the loss and leave one lower triangle over the whole row, and B's response is predicted from a state that saw A, so the live conditional does not match. Instruction SFT leaves prompt tokens out of the loss by default. A few completion corpora intentionally supervise the prefix; that is a different data contract and needs its own mask, not this instruction mix.

The spurious conditional is cheap to learn on short instructions. A's response mentions ticket 88421 and B asks for the refund window. Under one causal mask, B's answer positions can attend to 88421, and the model writes a neighbor-row entity into B's conditional. At inference B arrives alone, the entity is gone, and the generator may still invent an id it only ever saw next door. At a median of 180, a row holds many documents, the boundary count is close to the sample count, and most tokens sit near some boundary. Isolation is a correctness condition of packing, not an optional speedup. Long documents that occasionally touch during continued pretraining are a different scale; do not reuse that mask design for this SFT mix.

Separate real tokens from optimizer steps. If the naive path pads each row to 2048 and still runs the FFN on pad positions, the step shape is already a full 2048 and about 70% of those FLOPs land on pad. Packing replaces those positions with real tokens. A fleet mean of about 614 real tokens against a packed fill near 95% (0.95×2048≈1946) is about 1946/614≈3.2× useful tokens. The median row is steeper: 180 tokens are 91% pad, 2048//180=11, 11×180=1980, fill 1980/2048≈96.7%, and that row's real tokens become 11×. Eleven is the short-row ceiling, not the fleet multiplier implied by 70% pad. The long tail raises the mean length, so the two multipliers are reported separately. On steps/sec: if FFN width is unchanged, step time is about the same, steps/sec barely move, and useful tokens/sec rise. If the old path already used a variable-length kernel and paid FFN only on real tokens, packing merges many short sequences into one 2048, the step gets heavier, steps/sec fall, and each step buys more response tokens. On 8×A100 the gradient all-reduce is paid per step and its bytes do not depend on pad, so the figure to watch is non-ignored response tokens per step, not steps/sec. The sample count per step rises by about the same factor. If the learning rate was tuned for the old sample count, do not also multiply gradient accumulation by a "packing factor" or the effective batch is scaled twice. The loss must be a mean over non-ignored response tokens. Treating ignores as zeros and averaging over the full 2048 changes the ignore rate when you pack, the loss scale jumps, and the same learning rate is suddenly large.

The quadratic term needs a mask that actually cuts. Eleven length-180 samples cost 11×180²=356,400 under a block-diagonal mask. One lower triangle of 2048 is 2048²=4,194,304, about 12×, and the cross terms are exactly the spurious conditional. A variable-length interface keeps the square inside each sample. A dense mask of shape [batch, heads, 2048, 2048] can be correct and is a poor default on memory.

Near 2048, packing degenerates to the original row. A 2000-token sample leaves 48 free positions, the next median-180 sample does not fit, and the only saving versus padding to 2048 is those 48 pad positions — fill is already 2000/2048≈97.7%. A sample over 2048 needs a written truncation rule (keep the labeled tail of the response; do not silently shave the end of the answer) or it is dropped. Concatenation does not grow the window. A packer that refuses to emit until 2048 is full will stall the batch on long samples; emit them as their own row. Greedy "append while it fits" leaves a hole smaller than the next sample, and the hole is pad again. Sort by length and first-fit, and monitor fill per row. One long sample sharing a row with shorts, without a cut mask, pays both 2048² attention and a polluted conditional on the shorts.

Accept on two numbers: non-pad, non-ignored response tokens per second, and a leakage probe — an entity unique to A must not appear in greedy output when B is sent alone. Steps/sec falling while response tokens/sec rise can be a correct pack. Steps/sec rising with a failed probe is throughput bought with a false conditional.

**Follow-ups:** If you reset position ids and do not cut attention, is the spurious conditional still there? If ignored labels count as zero and you average over the whole row, why does the learning rate look suddenly large after packing? With a 2000-token sample and a following 180-token sample, do you force them into one row, drop the 180, or leave the 180 for the next row?

**Extended questions:**
- For two toy samples of 4 tokens each, write labels and position_ids and mark the index that most easily trains A to predict B.
- How many median-180 samples fit in one row, and why is the useful-token multiplier at a fleet pad rate of about 70% a different number?
- When a single sample exceeds 2048, which constraint does packing, truncation, or raising max length hit first?

**Reasoning:** The goal is a width-2048 GEMM spent on real response tokens, a conditional that is still "this prompt, this response," and a position phase that matches a live request starting at 0. Block-diagonal causal attention, position ids restarted per sample, and loss only on response tokens (including the end-of-turn id) are three separate switches. Fill rate sets useful tokens/sec. Whether steps/sec fall depends on whether pad used to participate in the FFN. A sample that already fills 2048 gets nothing from packing. Accept on response tokens per second and a cross-sample leakage probe, not on optimizer steps per second.

## TRAIN-034. The same SFT config moves from "batch 16 on one GPU" to "micro-batch 4 × gradient accumulation 4". Samples are variable-length conversations with loss only on response tokens, and now neither the loss curve nor downstream scores match. Why is "take a token mean inside each micro-batch, then average over the 4 accumulation steps" not the token mean of the big batch? How large is the error, which way does it push the model, and what should the denominator be under 8-GPU DDP?

**Answer:** The intended objective is the average loss over all non-ignored tokens in the accumulation window: L = Σ_j ℓ_j / N, where N is the number of response tokens in the window. The common code computes Σ_{j∈i} ℓ_j / n_i per micro-batch, divides by the number of accumulation steps G, and adds up; that gives each token in micro-batch i a weight of 1/(G·n_i), while the correct weight is 1/N. The two agree only when every n_i is equal. Example: four micro-batches with 1200, 300, 80, and 420 response tokens, N = 2000, G = 4. The correct weight is 1/2000; under the naive code the four groups get 0.417, 1.667, 6.25, and 1.19 times the correct weight, so one token in the 80 group counts as much as 15 tokens in the 1200 group. The error is not only a scale: the gradient direction changes too. Tokens from short-response micro-batches are over-weighted and those from long responses under-weighted, so the model fits the short-response samples harder, and the loss curve jitters with each step's length mix. The fix is to count the total non-ignored tokens N in the window (and across all GPUs) first, have each micro-batch backpropagate Σ ℓ_j / N, and then the gradient after G steps is identical to eating the whole window at once. DDP averages over W GPUs in the all-reduce by default, so if every GPU divides by the global N you must also multiply by W (or divide by N/W on each GPU), or the gradient is W times too small.

**Deep dive:** Run the equivalence instead of arguing it. The code below uses a linear model with one squared loss per token and compares three versions:

```python
import numpy as np
rng = np.random.default_rng(1)
counts = [1200, 300, 80, 420]              # non-ignored tokens per micro-batch
X = [rng.standard_normal((n, 4)) for n in counts]
Y = [rng.standard_normal(n) for n in counts]
w = np.zeros(4)
def grad_sum(x, y):                         # d/dw of sum over tokens of 0.5*(x@w - y)^2
    return x.T @ (x @ w - y)
N = sum(counts)
full = grad_sum(np.vstack(X), np.concatenate(Y)) / N        # one big batch, token mean
naive = sum(grad_sum(x, y) / len(y) for x, y in zip(X, Y)) / len(counts)
fixed = sum(grad_sum(x, y) / N for x, y in zip(X, Y))       # divide by window total
assert np.allclose(fixed, full)
assert not np.allclose(naive, full)
cos = naive @ full / np.linalg.norm(naive) / np.linalg.norm(full)
print("naive vs full cosine", round(float(cos), 4))
```

In this fixed-seed toy, the cosine between the naive gradient and the full-batch gradient is only about 0.59: it is not "the learning rate is off by a factor"; it is walking in another direction. In real SFT a micro-batch's n_i depends on how long those conversations' responses are, and a several-fold spread is common. Packing into full rows only makes total tokens similar; the share of ignored prompt tokens still varies, so n_i still differ.

When the naive code happens to be right: fixed-length pretraining rows with loss at every position give every micro-batch the same n_i. That is why the same code looks fine in pretraining and only breaks on SFT or preference data with loss on responses only. In 2024 an open-source training library shipped a widely discussed fix for exactly this, and the symptom was "loss is higher with gradient accumulation than without, and more so with longer accumulation."

Three engineering changes. First, the denominator must be known in advance: before the forward pass of the window's first micro-batch, pull the labels of all G micro-batches and count non-ignored tokens; on multiple GPUs, all-reduce that integer (one scalar, negligible cost). Second, accumulate loss sums in fp32 so long sums do not lose precision in bf16. Third, log loss as Σ(loss sums) / Σ(token counts), not a mean of micro-batch means, or the curve itself lies.

One separate choice must also be explicit: per-token or per-sample averaging. Per-sample averaging takes a mean inside each conversation and then averages across samples, so every conversation weighs the same and a single token in a long response weighs less. Either can be a reasonable objective, but it must be the same objective with and without accumulation and multi-GPU. Acceptance is direct: same data, same initial weights, run one step as batch 16 and one step as 4×4 accumulation, and compare the gradients (or updated weights); the difference should be at numerical-noise level.

Gradient clipping happens once, after accumulation and the all-reduce, on the full gradient. After you change normalization the gradient-norm scale may differ from before, so revisit the clipping threshold instead of copying the old config.

**Follow-ups:** The window's token count has to be known in advance; what do you do when the data loader is streaming and cannot see the later micro-batches? How must per-sample averaging be written to stay equivalent under accumulation and multi-GPU? Do sequence-pair objectives such as DPO have the same class of problem?

**Extended questions:**
- With groups of 1200, 300, 80, and 420, write each token's weight under the naive code, window-total normalization, and per-sample averaging.
- With 8-GPU DDP and 4 accumulation steps per GPU, write the number each GPU's loss should be divided by, and explain how DDP's gradient averaging changes it.
- With only logs and no code access, how would two short experiments tell you whether a training framework has this bug?

**Reasoning:** The objective comes before the implementation: first write down that you want the average loss over all response tokens in the window, then check the actual weight each code path gives every token. The naive weight varies with the token count inside each micro-batch and matches the objective only when all n_i are equal, so the problem shows up only on variable-length data with ignored labels. The fix replaces the denominator with the token total across the whole window and all GPUs, plus the factor W from DDP averaging. Accept on "one accumulated step equals one non-accumulated step," not on whether the loss curve looks nice.

## TRAIN-035. The same pretraining script runs stably on GPUs that support bf16. Moved to older GPUs suited only to fp16 mixed precision, without loss scaling many gradients become 0 and the loss barely drops. How many bits do fp16 and bf16 use for the exponent and for the mantissa? Why does fp16 training usually need loss scaling while bf16 usually does not? What does a gradient of 1×10⁻⁸ become in fp16? Also, a weight of 1.0 is decreased by 0.001 per step for 1000 steps; what do you get if the updates accumulate directly on the bf16 weight, and why does mixed precision keep an fp32 master copy of the weights?

**Answer:** fp16 has 1 sign bit, 5 exponent bits, and 10 mantissa bits; bf16 has 1 sign bit, 8 exponent bits, and 7 mantissa bits. bf16 has as many exponent bits as fp32, so its range is close to fp32 (smallest normal about 1.18×10⁻³⁸), and the small gradients common in training do not underflow; the cost is a 7-bit mantissa, so the gap between neighboring representable numbers is larger. fp16 has a 10-bit mantissa and higher precision, but only 5 exponent bits: the smallest normal is about 6.10×10⁻⁵ and the smallest subnormal about 5.96×10⁻⁸, so many small gradients become exactly 0. Loss scaling multiplies the loss by a scale factor S before backpropagation, which multiplies all gradients by S and moves them into the range fp16 can represent; the gradients are divided by S again before the optimizer update. A gradient of 1×10⁻⁸ is below the smallest fp16 subnormal and becomes 0 when cast to fp16; bf16 stores it as about 1.001×10⁻⁸. For the second question: in bf16, neighboring numbers near 1.0 are 2⁻⁷ = 0.0078125 apart, and 0.001 is less than half that gap, 0.00390625, so 1.0 − 0.001 rounds back to 1.0. Over 1000 steps every update is rounded away and the result is still 1.0, while the true value should be 0.0. Mixed precision therefore keeps fp32 master weights: small updates accumulate in fp32, and the weights are cast to bf16 or fp16 only for the forward and backward passes.

**Deep dive:** Verify with numpy's fp16 and a small function that rounds fp32 to bf16 precision:

```python
import numpy as np

def to_bf16(x):
    """Round float32 to bfloat16 precision, round-to-nearest-even; returns float32."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    rounded = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)

for g in (1e-8, 3e-8):
    print(g, "fp16:", float(np.float16(g)), "bf16:", float(to_bf16(g)))
with np.errstate(over="ignore"):
    print("70000 -> fp16:", float(np.float16(70000.0)), "bf16:", float(to_bf16(70000.0)))

w16, w32 = np.float32(1.0), np.float32(1.0)
for _ in range(1000):
    w16 = to_bf16(w16 - np.float32(0.001))
    w32 = np.float32(w32 - np.float32(0.001))
master = np.float32(1.0)
for _ in range(1000):
    master = np.float32(master - np.float32(0.001))
print("bf16 weight:", float(w16), "fp32:", float(w32), "fp32 master then cast:", float(to_bf16(master)))
assert float(np.float16(1e-8)) == 0.0 and float(w16) == 1.0
```

Output: 1e-8 is 0.0 in fp16 and about 1.0012×10⁻⁸ in bf16; 3e-8 is rounded in fp16 to the smallest subnormal, about 5.96×10⁻⁸, so it is no longer the original value, while bf16 keeps about 3.0035×10⁻⁸. 70000 exceeds the fp16 maximum of 65504 and becomes inf, while bf16 gives about 70144. After 1000 steps the bf16 weight is still 1.0, and the fp32 accumulation is about 9.32×10⁻⁶ (0.001 itself is not exactly representable, so it is not exactly 0); accumulating in an fp32 master and then casting to bf16 gives about 9.30×10⁻⁶, so the updates are not lost.

Two ways to do loss scaling. Static scaling picks one S and skips the step if inf or NaN appears. Dynamic scaling doubles S after a number of consecutive steps without overflow, and skips the update and halves S whenever gradients contain inf or NaN. If S is too large, the scaled gradients overflow; if S is too small, small gradients still underflow, which is why it is adjusted dynamically. In either case, gradient clipping and optimizer-state updates happen after dividing by S, in fp32.

Keep range and precision separate. bf16 fixes range: more exponent bits mean less overflow and underflow, so loss scaling is usually unnecessary. bf16 does not fix precision: it has 3 fewer mantissa bits, and near 1 its gap is 8 times that of fp16, one reason fp32 master weights are needed. fp16 has better precision but a narrow range, so the older GPUs above need loss scaling. Both formats take 2 bytes per number, so memory use is the same.

A few easy mix-ups: the optimizer's first and second moments are usually stored in fp32 too, for the same reason of accumulating small quantities; reductions (such as LayerNorm mean and variance, or softmax) are often computed in fp32; TF32 is a compute format for matrix multiplies with a 10-bit mantissa and an 8-bit exponent, not a storage format. To tell whether a run has a precision problem, compare the first few steps of loss and gradient norm on the same batch in fp32, rather than only looking at the final curve.

**Follow-ups:** If dynamic loss scaling keeps halving, what does that say about the gradient distribution, and where would you look first? Is a gradient norm that suddenly becomes inf in bf16 training the same kind of problem as fp16 gradients underflowing to 0? If the fp32 master weights are removed and bf16 weights and bf16 optimizer states are used directly, what usually breaks first?

**Extended questions:**
- Write the sign, exponent, and mantissa bit counts of fp16 and bf16, and give the order of magnitude of each smallest normal.
- For a gradient of 3×10⁻⁸, how large must the scale S be at minimum for it to exceed the smallest fp16 normal, 6.10×10⁻⁵?
- A bf16 weight is 1.0 and is instead increased by 0.001 per step for 1000 steps. What is the result, and why?

**Reasoning:** The goal is to explain why the same script behaves differently in the two 16-bit formats. The constraint is that 16 bits must be split between exponent and mantissa: fp16 favors precision with a narrow range, bf16 favors range with coarse precision. First use the bit widths to decide whether small gradients underflow, which shows fp16 needs loss scaling and bf16 usually does not; then use the gap near 1.0 to show that bf16 swallows small updates, which is why fp32 master weights are kept. Verify with concrete numbers: 1×10⁻⁸ is 0 in fp16, and 1000 bf16 updates of 0.001 leave the weight at 1.0.

## TRAIN-036. With the same LoRA recipe, rank is raised from 8 to 64 while α stays 16, and the domain validation set almost stops moving; someone concludes that raising rank further is useless. Common implementations use the side path (α/r)·BA. rsLoRA (Kalajdzievski, 2023) changes this to (α/√r)·BA. With α = 16, what are the two scales at r = 8 and r = 64? After the rank grows 8×, what fraction of the original scale remains under each rule? If the entries of A and B do not change magnitude with rank, how does ordinary scaling shrink the effective update as rank grows? Given r = 2, α = 16, a 2×6 matrix A, a 4×2 matrix B, and one vector x, what are the two scaled side-path outputs? When comparing ranks, how do you avoid reading “scaling pinched the update” as “capacity is not enough”?

**Answer:** Ordinary LoRA uses the side path (α/r)·BA; rsLoRA uses (α/√r)·BA. With α = 16, the ordinary scale at r = 8 is 16/8 = 2 and the rsLoRA scale is 16/√8 ≈ 5.6569; at r = 64 the ordinary scale is 16/64 = 0.25 and the rsLoRA scale is 16/√64 = 2. Rank grows from 8 to 64, an 8× increase: the ordinary scale falls from 2 to 0.25, one eighth of the original; rsLoRA falls from about 5.6569 to 2, about 1/√8 ≈ 0.3536 of the original. If the entries of A and B do not change magnitude with rank, the magnitude of BA usually grows with rank, but ordinary scaling pushes back with 1/r, so the effective update can still shrink, and a flat validation curve cannot be read directly as “capacity is not enough.” rsLoRA scales by 1/√r so that the effective update stays more stable as rank grows, and a rank comparison then mainly reflects capacity rather than a silently changed step size. Small example: at r = 2 and α = 16 the ordinary scale is 8 and the rsLoRA scale is 16/√2 ≈ 11.3137. Given
A = [[0.2, −0.1, 0.0, 0.3, −0.2, 0.1], [0.0, 0.4, −0.3, 0.1, 0.2, −0.1]],
B = [[0.5, −0.2], [0.1, 0.3], [−0.4, 0.2], [0.0, 0.6]],
x = [1.0, 0.5, −0.5, 0.0, 0.25, −0.25],
first BA x = [−0.0475, 0.1350, 0.0550, 0.2550]; the ordinary side path is about [−0.3800, 1.0800, 0.4400, 2.0400], and the rsLoRA side path is about [−0.5374, 1.5274, 0.6223, 2.8850]. A rank comparison must change one thing at a time: either keep α and switch to √r scaling, or keep ordinary 1/r scaling and resweep the learning rate by rank, and report trainable parameter count together with the validation curve. Do not look only at “rank went up and the score did not move.”

**Deep dive:** The relation between scale and rank can be printed directly:

```python
import math
import numpy as np

alpha = 16.0
for r in (8, 16, 32, 64):
    std = alpha / r
    rs = alpha / math.sqrt(r)
    print(r, std, round(rs, 4), round(rs / std, 4))
assert alpha / 8 == 2.0 and alpha / 64 == 0.25
assert abs(alpha / math.sqrt(8) - 5.6568542494923806) < 1e-12
assert abs((alpha / 8) / (alpha / 64) - 8.0) < 1e-12
assert abs((alpha / math.sqrt(8)) / (alpha / math.sqrt(64)) - math.sqrt(8)) < 1e-12

A = np.array([[0.2, -0.1, 0.0, 0.3, -0.2, 0.1],
              [0.0, 0.4, -0.3, 0.1, 0.2, -0.1]])
B = np.array([[0.5, -0.2],
              [0.1, 0.3],
              [-0.4, 0.2],
              [0.0, 0.6]])
x = np.array([1.0, 0.5, -0.5, 0.0, 0.25, -0.25])
delta = B @ (A @ x)
r = 2
print(np.round(delta, 4), np.round((alpha / r) * delta, 4), np.round((alpha / math.sqrt(r)) * delta, 4))
assert np.allclose(delta, [-0.0475, 0.135, 0.055, 0.255])
```

The first four lines are rank, ordinary scale, rsLoRA scale, and their ratio; the last line is BA x, the ordinary side path, and the rsLoRA side path.

Why √r rather than r. LoRA writes the update as BA, with A shaped (r, d_in) and B shaped (d_out, r). If the entries of A and B stay O(1) under a common initialization, or follow a 1/√r-style rule, the typical magnitude of the product BA changes with r. Ordinary implementations treat α/r as a coefficient that decouples scale from rank, intending that raising rank should not also enlarge the effective step. The rsLoRA analysis argues that 1/r shrinks too hard, so the adapter becomes quieter after the rank increase, and replaces it with 1/√r. In an interview, make clear that this is a scaling convention, not a new pair of matrices. For the same A and B, changing only the coefficient scales the output by the coefficient ratio; at r = 2 that ratio is (α/√2) / (α/2) = √2 ≈ 1.4142.

How to make a rank experiment fair. Keep data, step count, inserted layers, and learning rate fixed, and only change r from 8 to 64: under α/r the side-path coefficient falls from 2 to 0.25, so capacity grows while the update shrinks to one eighth, and a flat validation set may only mean the step is too small. Run at least two of three controls: (1) ordinary scaling, but resweep the learning rate by rank; (2) switch to rsLoRA’s α/√r and keep the learning rate; (3) raise α with r so that α/r stays 2 (α = 128 at r = 64). If the score moves only after the learning rate or the scaling changes, the original plateau cannot be written up as a capacity conclusion. Also report trainable parameters: on the same inserted layers the count is proportional to r, so r from 8 to 64 is 8×, not “almost no extra capacity.”

Limits: rsLoRA does not change the structure of the merge formula; at inference the scaled BA can still be added into W. It also does not automatically teach reasoning steps that the data never showed. If rank still does nothing after the three fair controls, then look at data, inserted layers, or full fine-tuning. Do not mix rsLoRA with DoRA’s magnitude–direction split: the former only changes the scalar scale of the low-rank side path, the latter splits the weight into magnitude and direction.

**Follow-ups:** If a framework exposes rsLoRA as a switch, but the saved adapter does not record whether α/r or α/√r was used, what happens at load time? If an ordinary adapter with r = 8 and α = 16 is merged by mistake with α/√r, by what factor is the side path enlarged? If the gradient norm drops clearly after the rank increase, do you first check scaling, learning rate, or data?

**Extended questions:**
- Write both scales for α = 32 and r = 16, and show that their ratio equals √r.
- When r rises from 8 to 32, what fraction of the original scale remains under ordinary scaling and under rsLoRA?
- Design a rank-comparison table with at least five columns: scaling convention, learning rate, trainable parameter count, domain validation, and a general probe.

**Reasoning:** The goal is to decide whether “raising rank no longer lifts the score” is a capacity problem or a scaling rule that pinched the update. The constraint is that common implementations multiply the side path by α/r, and that coefficient falls as 1/r when rank grows. First compute both scales at α = 16 for r = 8 and r = 64, and see that ordinary scaling shrinks 8× while rsLoRA shrinks only √8×; then compute both side-path outputs on the small matrices. A rank comparison must freeze or resweep the learning rate, and either switch to √r scaling or raise α with r, so that capacity and step size can be separated. Accept the answer if the four scale values, the two outputs in the small example, and a comparison table that records the scaling convention are all present.

## TRAIN-037. A 405B dense pretrain turns on data, tensor, pipeline, and context parallelism together; the same cluster later trains an MoE and adds expert parallelism. What does each of the five dimensions split, and what does each step synchronize? Which dimension must stay on intra-node high-speed interconnect, and which can cross nodes? Which training cost does context parallelism mainly save, as opposed to inference KV paging?

**Answer:** Data parallelism splits samples: each group holds a full or already sharded model, consumes a different microbatch, and at the end of the step AllReduces or ReduceScatters gradients. Tensor parallelism splits matrices inside a layer: QKV, the attention output, and the FFN of the same layer are spread across GPUs, and every layer needs AllReduce or AllGather/ReduceScatter, so it must ride intra-node high-speed interconnect. Pipeline parallelism splits layers: different stages hold different layers and pass activations and gradients point to point, with bubbles filled by microbatches. Context parallelism splits the sequence: each GPU holds activations and KV for only a span of tokens, and attention must exchange K/V across GPUs or pass them around a ring, which spreads the activation memory and attention compute of very long context. Expert parallelism splits MoE experts: tokens are sent to the GPUs that hold the chosen experts and brought back with All-to-All. As a rule of thumb, tensor and expert parallelism move the most bytes per step and are the most latency-sensitive, so they stay on-node first; data and pipeline parallelism cross nodes more easily. Context parallelism saves training-time activation memory and attention compute on long sequences. It is not the inference engine’s KV paging.

**Deep dive:** The five dimensions are a product, not a menu: total GPUs = DP × TP × PP × CP × EP (EP = 1 for a dense model). Here DP means non-EP data parallelism; some recipes fold EP into DP, and then the product must not multiply by EP a second time. First satisfy “it fits”: above roughly 70B, one GPU cannot hold weights and optimizer state, so you need TP or ZeRO/FSDP sharding; if a pipeline stage is still too large, add PP. Then satisfy “it can compute”: when sequence length goes from 8K to 128K, activations grow with length and attention grows with length squared, so CP is more direct than more TP, because TP splits the hidden dimension and does not remove sequence-dimension activations. MoE expert weights are often most of the parameter count; EP starts when one GPU cannot hold every expert. EP All-to-All volume scales with token count, hidden size, and top-k, and a small decode batch is especially easy to stall on that communication. Illustrative placement: TP = 8 usually stays inside one 8-GPU NVLink node; PP across nodes sends only boundary activations each microbatch, which is less traffic than per-layer TP AllReduce. Boundary: CP does not replace long-context position extrapolation or the data recipe; inference KV paging solves memory fragmentation across concurrent sessions, which is a different problem from splitting the training sequence across GPUs. Accept a parallel layout only if it reports per-GPU peak memory, bytes communicated per step, pipeline bubble fraction, and tokens/s at the target sequence length, not only how many dimensions were turned on.

**Follow-ups:** When sequence length goes from 8K to 128K, do you add CP or TP first, and is the reason activations or matrix shape; when EP and TP contend for the same node’s NVLink, how do you decide whether experts stay on-node or cross nodes; how do FSDP ReduceScatter and DP AllReduce differ in who holds the full gradient.

**Extended questions:**
- Given 512 GPUs, a dense 405B model, and sequence length 32K, write one illustrative DP/TP/PP/CP split and name the dimension that hits the interconnect limit first.
- The same layout becomes 8-expert top-2 with the GPU count unchanged. From which dimension do you borrow GPUs for EP?
- Why does “inference already pages KV” not prove that training can skip context parallelism?

**Reasoning:** The goal is to state what each of the five parallel dimensions splits and synchronizes, and to place them under interconnect constraints. The constraint is that tensor and expert parallelism communicate every layer and should take intra-node high-speed links first. Use fit to choose TP/PP/EP, use long-sequence activations to choose CP, and use remaining GPUs for DP. Accept on per-GPU memory, communication bytes, bubbles, and throughput at the target length.

## TRAIN-038. One training step uses AllReduce, AllGather, ReduceScatter, and MoE All-to-All. What does each collective move, and who holds the result? Why does FSDP usually ReduceScatter plus AllGather, rather than AllReduce the full gradient every step? How do you overlap communication with the backward pass, instead of waiting until the whole network’s gradients are done?

**Answer:** AllReduce gives every GPU the same reduced result; the usual uses are data-parallel gradient sync, or summing partial results inside tensor parallelism. AllGather collects different shards into a full tensor; the usual use is FSDP gathering sharded parameters before the forward pass. ReduceScatter reduces first and then slices the result, so each GPU keeps only its shard; the usual use is FSDP turning full gradients into sharded gradients after the backward pass. All-to-All sends a different block from every GPU to every other GPU; the usual use is MoE dispatching tokens to the GPUs that hold the experts, then returning expert outputs. FSDP does not AllReduce the full gradient every step because parameters and gradients are already split by GPU: the forward AllGathers full parameters, the backward ReduceScatters sharded gradients, and the optimizer updates only the local shard. On an N-GPU ring, AllGather and ReduceScatter each move about `((N-1)/N)·P ≈ P` bytes per GPU, not `P/N`. ZeRO-2’s AllGather plus ReduceScatter is about `2P` in total, the same order as DDP AllReduce; ZeRO-3 also AllGathers parameters in the forward pass, for about `3P` total, or 1.5× DDP. ReduceScatter avoids the extra gradient AllGather that a naive “AllReduce, then slice locally” would do. FSDP’s core gain is sharding parameters, gradients, and optimizer state to cut peak memory, not reducing total communication by `1/N`. Overlap means: as soon as one layer’s backward produces a gradient, launch that layer’s communication and keep computing the backward of earlier layers, rather than waiting for every layer to finish.

**Deep dive:** Traffic, order of magnitude only: call the full tensor P bytes. Ring AllReduce sends about 2P bytes per GPU; AllGather and ReduceScatter each send about `((N-1)/N)·P ≈ P` bytes per GPU, not only `P/N`. `P/N` is the shard each GPU finally holds, not the ring traffic. In one FSDP step the forward AllGathers parameters per layer and the backward ReduceScatters gradients per layer. That looks like more collective calls, but each call is only around the current layer, peak memory is lower, and the call can overlap that layer’s compute. MoE All-to-All payload is token count × top-k × hidden size × bytes, and under uneven routing the hottest GPU sets the step time. Overlap requires a separate communication stream and a gradient that is already ready; if the implementation still waits for the full backward and then calls AllReduce once, the overlap window is zero. Illustrative scale: if one layer’s backward takes 8 ms and that layer’s gradient communication takes 5 ms, overlap brings the layer close to 8 ms rather than 13 ms; if communication takes 20 ms, overlap cannot save it, and you reduce parallel width or move to a faster link. Boundary: tensor-parallel AllReduce happens inside a layer and must finish before that layer’s later compute, so the overlap window is smaller than FSDP’s inter-layer communication; pipeline point-to-point activation transfer also has to be staggered with stage compute, but it is not one of these four collectives. Accept on a communication timeline: whether compute and communication overlap on the time axis, and whether the non-overlapped bubble matches NCCL time, not on average GPU utilization alone.

**Follow-ups:** After ReduceScatter no GPU holds the full gradient, so how does the optimizer still AllGather a consistent parameter on the next step; should tokens be packed by expert before All-to-All, and what happens if they are not; if one layer’s AllGather arrives late, does the forward wait, or can it compute work that does not depend on that parameter.

**Extended questions:**
- Write a table of the four collectives: input, output, and what one GPU finally holds.
- If FSDP is mistakenly written as “AllReduce the full gradient after backward, then slice locally,” how do memory and traffic change?
- Draw a timeline of three backward layers overlapped with three ReduceScatters, and mark which communication is covered by compute.

**Reasoning:** The goal is to choose a collective by whether the caller needs the full result or only its own shard, and to hide communication inside the backward pass. The constraint is that FSDP parameters and gradients are already sharded; ReduceScatter avoids the extra gradient AllGather of AllReduce-then-slice, but per-GPU ring traffic is still about P, not P/N. FSDP’s first saving is peak memory. Separate the four collectives by input and output, then launch communication per layer so it overlaps backward. Accept on overlap in the timeline, and on traffic estimated as `((N-1)/N)·P` rather than as `P/N`.

## TRAIN-039. A pretrain recipe raises the global batch from 2M tokens to 8M tokens, but the learning rate stays at the old peak. Loss falls more slowly for the first few hundred steps, then gradient-norm spikes appear. How should global batch, learning rate, warmup steps, and gradient clipping change together? Which signals show that you only bought noisier or less efficient updates with a larger batch, rather than a real throughput win?

**Answer:** After the global batch grows, each step sees more tokens and the gradient is less noisy, but each update also covers more data, so the learning rate cannot be copied unchanged. A common mistake is scaling up LR while proportionally shortening warmup steps, which brings the peak too early; when LR is scaled up, warmup should stay aligned to tokens seen, and the change must be judged by gradient norm and validation loss together, not by training throughput alone. Warmup lets Adam’s moment estimates and the residual-stream scale settle before the peak learning rate; jumping the batch while leaving warmup at the old step count means taking a large step while the moments are still wrong, and scaling up LR while proportionally shortening warmup steps is worse. Gradient clipping is a safety net, not a learning-rate schedule: it stops an occasional huge update, and it cannot turn an oversized peak learning rate into stable training. If tokens/s rise but the token count needed to reach the same validation loss clearly grows, you bought a larger step, not better sample efficiency.

**Deep dive:** Define global batch as the tokens that actually enter the loss in one step: microbatch × sequence length × data-parallel degree × gradient accumulation. From 2M to 8M, the step count becomes one quarter to see the same number of tokens. If the learning rate is left alone, each update is small relative to the data and the early curve falls slowly; if a linear rule multiplies it by 4, insufficient warmup can blow up activations and logits. In practice, freeze the target token budget and compare “old batch + old learning rate” with “new batch + a reswept learning rate” on wall-clock and tokens to the same validation loss. Align warmup by tokens seen: after the batch grows 4×, keeping the same warmup steps means warmup also sees 4× tokens, which is not automatically wrong; the real danger is scaling up LR while proportionally shortening warmup steps, so the peak arrives too early. Illustrative scale: large-model pretrain peak learning rates often sit around 1e-4 to 3e-4, and the actual value must be reswept rather than copied from a small model. Boundary: for MoE, effective batch also depends on the tokens each expert actually receives. Hot experts overload and drop tokens, while cold experts starve; a larger global batch with a still-starved cold expert will lie on the loss curve. Accept only if you report tokens to the target validation loss, wall-clock, gradient-norm spike count, and downstream probes, not only the new tokens/s.

**Follow-ups:** If gradient accumulation goes from 1 to 4 and the microbatch stays the same, is that a larger global batch, and should the learning rate move; when the batch changes, is aligning warmup by steps or by tokens less likely to bring the peak forward; if the clip-threshold hit rate suddenly rises, do you lower the learning rate first or inspect the data first.

**Extended questions:**
- Write the global-batch formula, and use 2M→8M to show how the step count changes under a fixed token budget.
- Design a comparison table with three columns — old recipe, batch only, batch and learning rate together — each with a validation-loss versus tokens curve.
- If tokens/s rise 1.6× but tokens to the same validation loss rise 1.8×, how do you explain this “speedup” to the team?

**Reasoning:** The goal is to reach the same validation loss stably after the global batch grows, not merely to raise instantaneous tokens/s. The constraint is that learning rate, warmup, and clipping must be re-estimated with the tokens per step. Define global batch first, resweep the learning rate, check warmup in tokens, and use validation loss versus tokens to judge sample efficiency. Reject a conclusion that reports throughput alone.

## TRAIN-040. A 70B fine-tune already uses fully sharded FSDP, but the team wants to move the implementation to an FSDP2 / DTensor style: parameters live as sharded tensors rather than being flattened and then sliced. Which behaviors must stay the same across the move, and which old patterns silently compute the wrong result on the new interface? How do you prove that the new sharding and the old checkpoint give the same loss curve on the same batch of data?

**Answer:** What must stay the same is the math and the sharding semantics: under the same global batch, the same parameter initialization, and the same optimizer hyperparameters, loss and gradients should match the old FSDP; each GPU still holds only its own parameter shard, gradient shard, and optimizer shard. Old patterns that silently compute the wrong result include slicing a 2D weight by a flattened 1D offset, assuming the parameter-name-to-storage map is unchanged, running a custom kernel that needs a full matrix before the parameters have been AllGathered, and loading an old flat checkpoint straight into the new shard layout. To prove alignment: take the same checkpoint, the same frozen batch, and the same random seed, run the old implementation for several steps, then the new one, and compare per-step loss, gradient norm, and sampled parameter shards. The error should sit inside what mixed precision allows, not merely “look close.”

**Deep dive:** The core of FSDP is unchanged: the forward gathers the current layer’s parameters on demand, the backward ReduceScatters gradients into per-GPU shards, and the optimizer updates only the local shard. FSDP2 / DTensor writes “this is a sliced global tensor” into the tensor itself; shard dimension, mesh, and placement become explicit metadata, so custom parallelism and checkpoints are easier to express by axis. Migration risk concentrates in that metadata: if a 2D weight is sliced on the wrong axis, shape checks may still pass, but after AllGather the contracting dimension of the matmul is wrong. Illustrative scale: 70B bf16 full parameters are about 140 GB; fully sharded across 8 GPUs, each GPU holds about 17.5 GB of parameters, plus gradients and Adam state. The migration does not change that bill; it changes how slicing and gathering are expressed. Boundary: moving from an old flat checkpoint to axis-wise shards needs an explicit reshard conversion; matching filenames is not enough to load. Accept in at least three steps: one-step loss match, short-run loss-curve match, and resume-after-save-and-load match. Do not accept only “the new code starts.”

**Follow-ups:** If a custom attention kernel assumes the weight is a full matrix, at which layer should the migration insert an AllGather; if the old checkpoint is flat 1D storage and the new layout slices by row, which metadata must the conversion script save; if loss matches but gradient norm does not, do you inspect the shard axis first or mixed precision first.

**Extended questions:**
- List five items that must be frozen when moving from old FSDP to sharded tensors: global batch, initialization, optimizer, shard axis, and checkpoint conversion.
- If a 2D weight is sliced by column instead of by row, why can shape checks still pass, and which matmul computes the wrong result first?
- Design a “save → change shard degree → load again” drill that proves the checkpoint is not tied to the old GPU count.

**Reasoning:** The goal is to change how sharding is expressed without changing the training math. The constraint is that old code still has patterns that depend on flat storage and implicit full parameters. Freeze data, seed, and hyperparameters first, then match one-step loss, the short-run curve, and resume. Reject a check that only asks whether the job starts; compare loss, gradient norm, and the checkpoint after a reshard.

## TRAIN-041. A pretrain is moving from bf16 to FP8 mixed precision: matmuls run in FP8, while normalization, residuals, and the optimizer stay in higher precision. Which tensors may enter FP8, and which must not? Should scale factors be stored per tensor, per channel, or per block? When loss suddenly jitters mid-run, how do you separate a stale scale from an outlier in one layer’s activations?

**Answer:** The tensors that may enter FP8 are mainly the inputs and weights of large matmuls: QKV projections, the attention output projection, and the FFN up and down projections. The tensors that must not casually enter FP8 are residual adds, LayerNorm/RMSNorm, softmax, optimizer state, and the loss computation. Those steps are more sensitive to dynamic range and precision, and low precision can wipe out small gradients or normalization statistics. Scale factors must at least track the activation distribution: one scale per tensor is cheapest, but an outlier channel squeezes every other value onto few bins; per-channel or per-block scales are more stable, at the cost of more scale storage and more complex kernels. When loss suddenly jitters, first check whether this step’s scale is still sitting on the previous distribution, and whether that layer’s maximum absolute activation jumped. If the max exploded and the scale did not follow, the cause is an outlier or a stale scale, not a learning-rate change.

**Deep dive:** Two FP8 formats are common: E4M3 has more precision and a narrower range, and fits forward weights and activations; E5M2 has a wider range and less precision, and is sometimes used for gradients. The training path is usually: high-precision master weights → quantize to FP8 with the current scale → FP8 matmul → return to bf16/fp32 for residual and normalization. Delayed scaling uses the previous step’s statistics for this step’s scale; it is simple, but it lags by one step when the distribution jumps. Illustrative scale: E4M3’s finite maximum is on the order of hundreds; an activation outlier in the thousands saturates without scaling. Boundary: inference-side FP8 weight quantization and training-side FP8 matmuls are not the same job; training also has to handle gradients, the optimizer, and scale drift over a long run. Accept on the loss-curve gap between bf16 and FP8 on the same data, gradient norm, overflow/saturation counts, and downstream probes, not only on whether tokens/s rose.

**Follow-ups:** Why must the residual add stay in high precision even when both addends come from FP8 matmuls; how do delayed scaling and current-step scaling each fail when the activation distribution jumps; which scales must an FP8 training checkpoint save, or resume will not line up.

**Extended questions:**
- Write a “may be FP8 / must stay high precision” tensor table covering at least weights, activations, gradients, residuals, normalization, and the optimizer.
- If one layer’s activation max jumps from 20 to 800 while the scale is still set near 20, what happens to most values after quantization?
- Design a control that moves only FFN matmuls to FP8 and leaves attention in bf16, then report both the loss gap and the throughput change.

**Reasoning:** The goal is to raise training throughput with FP8 matmuls without letting normalization, residuals, and the optimizer be damaged by low precision. The constraint is that FP8 has a narrow range, so scales must track the activation distribution. Mark the quantizable tensors first, then choose scale granularity, and use saturation counts and the loss curve to separate a stale scale from a real optimization problem.

## TRAIN-042. The same 70B pretrain is moving from a GPU cluster to a TPU Pod. XLA compilation wants static shapes, but your current data pipeline changes sequence length every step. Which training patterns must first become a compilable fixed graph? How do you bucket variable-length batches so the job does not recompile every step? When the compile cache misses, how do you separate “the graph changed” from “the input shape is not in an existing bucket”?

**Answer:** What must change first is dynamic shape, data-dependent control flow, and any path tied to a handwritten GPU kernel. XLA compiles the graph into a static executable: if sequence length, batch, or expert routing changes every step, the job recompiles again and again, and a cold start can take minutes. Variable-length samples should be padded or truncated into a set of precompiled length buckets, for example 2K, 4K, and 8K, rather than letting every actual length become a new graph. When the compile cache misses, compare the graph hash and the input shape first: if graph structure, parallel split, or precision changed, the graph changed; if the graph is unchanged but the length is not in a bucket, the input shape missed the existing buckets. The second case goes back to bucketing, not to a model change.

**Deep dive:** Large matmuls on TPU fit static, dense, fixed-shape steps. Host-side shape checks every step, per-sample branches in Python, and implementations that depend on dynamic sparse indices all break compilation. The data pipeline should bucket before tensors enter the device: pad to one length inside a bucket, and use a mask so pad positions do not enter the loss. Illustrative scale: if live lengths are spread continuously from 512 to 8192, no bucketing can create thousands of shapes; four to eight buckets turn the compile count into a constant. Boundary: buckets that are too coarse waste a lot of pad compute; buckets that are too fine make compilation and cache management heavy. If the active expert set changes every step, routing also has to pad to a fixed capacity, or the graph still changes. Accept on compile count, cache hit rate, pad fraction, and tokens/s on the target bucket. Do not accept only “one step now runs on TPU.”

**Follow-ups:** After padding to the bucket ceiling, what does the model learn if the loss mask is missing; how do you estimate wasted compute when a sample near a bucket edge is placed in the longer bucket; on multi-host TPU, how does a collective that was not written into the compiled graph fail at runtime.

**Extended questions:**
- Give one set of length buckets from 512 to 8192, and explain why you do not compile every actual length.
- When the compile cache misses, list the three items you compare: graph hash, input shape, and parallel config.
- If 30% of tokens are pad, how do you decide to add a finer bucket rather than simply train longer?

**Reasoning:** The goal is a training graph that stays statically compilable on TPU/XLA, without variable-length data triggering a recompile every step. The constraint is that the compiler wants fixed shapes. Remove dynamic control flow and handwritten kernels first, then place variable-length samples into length buckets, and use graph hash versus input shape to separate the two kinds of cache miss.

## TRAIN-043. A pretrain across thousands of GPUs sees a straggler or silent data corruption every few hours: loss does not immediately become NaN, but one rank’s local gradient shows NaN/Inf or an abnormal grad-norm, or the post-AllReduce reduced gradient and replicated weights disagree across ranks. How should checkpoints, redundant compute, and automatic restart work together so a bad gradient is never written into the global parameters, and so the whole run does not start from scratch?

**Answer:** Separate “straggler” from “silent corruption” first. A straggler is a GPU that became slow or unreachable, so the other GPUs wait on the collective. Silent corruption is a GPU that is still running, but whose gradient or activation is already wrong, while loss may not show it yet. In data parallelism, different DP ranks process different micro-batches before AllReduce, so their local gradients are naturally unequal and cannot be equality-checksummed across ranks. Pre-AllReduce protection is a per-rank NaN/Inf/grad-norm check, or sampled redundant verification of the same micro-batch. Cross-rank equality checksums apply to the post-AllReduce reduced gradient, replicated weights, or shadow copies of the same micro-batch. On a mismatch, discard and roll back that step before the parameter update and checkpoint write, isolate the suspect GPU, and resume from the latest healthy checkpoint, rather than letting the bad gradient enter the global parameters. A checkpoint must include parameters, optimizer state, the data cursor, and RNG state, and it must be integrity-checked after the write. Automatic restart resumes from the healthy point, not from zero; if the same place corrupts again, replace hardware or the data shard before continuing.

**Deep dive:** In large-scale training, a single-GPU fault is normal, not exceptional. A health check cannot look only at “the process is still alive”: it has to watch whether step time drifted, whether a rank’s NaN/Inf or grad-norm check failed, whether post-AllReduce reduced values agree, and whether loss jumped in a way the data cannot explain. Checkpoint frequency is a trade: too rare, and one fault recomputes many steps; too frequent, and storage plus writes slow the run. Illustrative scale: across thousands of GPUs, one slow GPU or restart per hour is not unusual, so recovery has to be designed in minutes to tens of minutes, not days. Boundary: redundant compute — running the same micro-batch on two GPU groups and comparing — can catch silent corruption, but it is expensive and is usually turned on only for critical phases or sampled steps. If the data cursor is missing from the checkpoint, restart repeats or skips samples and the loss curve gets a kink that cannot be reproduced. Accept on: a bad step is refused, loss returns to the old curve after recovery, and the data cursor stays continuous.

**Follow-ups:** How often should the per-rank NaN/Inf check and the post-AllReduce equality check run so they do not slow training, yet still stop a bad gradient before it is written; if the machine dies halfway through a checkpoint write, how do you avoid loading a half file; if the same rank keeps silently corrupting, how do you separate a hardware fault from a data problem on that rank’s shard.

**Extended questions:**
- Write the minimum recovery steps for one fault: detect, discard the bad step, isolate, load the healthy checkpoint, check the data cursor, resume.
- Why does “loss has not become NaN yet” not prove that this step’s gradient may be committed?
- Design checkpoint integrity checks: which files, which hashes, and how a failed write falls back to the previous checkpoint.

**Reasoning:** The goal is to keep a single-GPU fault or silent corruption out of the global parameters in a thousands-of-GPU run, and to resume from a healthy checkpoint. The constraint is that local gradients on different DP ranks are naturally unequal before AllReduce, so they cannot be equality-checksummed across ranks; only after AllReduce does a bad gradient reach every GPU. Run per-rank NaN/Inf/grad-norm checks or sampled redundant verification first, then discard the bad step before the update, isolate, and recover; the checkpoint must carry the data cursor and an integrity check. Accept if the bad step was not committed and the curve is continuous after recovery.

## TRAIN-044. Multilingual and coding post-training will mix Chinese, English, and Japanese instructions with Python/TypeScript/Go repository traces in the same round. How do you set the language mix, the code mix, and the general-chat mix so English chat does not crowd out smaller languages, and so code completion does not wash out the dialogue format? How do you accept by language and by programming language, rather than reporting only one mixed average?

**Answer:** Set the mix from product traffic and failing slices, not from an even split of whatever corpus happens to be largest. Smaller languages and rarer programming languages need a minimum share, or the large languages crowd them out; code traces need a language tag and a build command, and dialogue data must keep the role template and refusals. Acceptance must be bucketed: each natural language reports instruction following and refusals, and each programming language reports test pass rate and wrong-build-command count. A rise in the mixed average with a drop on one language slice cannot ship.

**Deep dive:** A common post-training mix failure is “the language with the most inventory wins”: English and Python have the most samples, the model gets stronger on those two, and Japanese honorifics plus Go module paths get worse. The mix should be written as executable sampling weights, and each epoch should log the token share actually seen, so the pipeline cannot silently lean toward large files. Illustrative scale: if Japanese is only 2% of tokens, Japanese refusals and format errors often break first within a week; raising Japanese to a minimum floor is more stable than adding a separate round later. On the code side, write repository language, test command, and package manager into the sample condition, so the model does not apply one ecosystem’s commands to another repository. Boundary: multilingual does not mean translating every language into English and then training; translation drops local format, address terms, and regulatory wording. Accept on a per-language and per-programming-language regression table, plus the template-format error rate.

**Follow-ups:** If a smaller language does not have enough data, do you raise its sampling weight first, do high-quality back-translation first, or limit the product promise for that language first; when code traces and dialogue traces share a batch, how does the loss mask keep them from contaminating each other; if one language’s safety refusals worsen while its capability score improves, do you stop training or only roll back the data for that slice.

**Extended questions:**
- Write a mix table: Chinese/English/Japanese, Python/TypeScript/Go, and general chat, each with a minimum token share.
- If the mixed average rises 3 points and the Go slice falls 6 points, how do you decide whether to ship?
- Why can “translate every smaller language into English and then train” not replace post-training acceptance in that language itself?

**Reasoning:** The goal is for multilingual and multi-programming-language post-training to improve together, rather than letting the large languages swallow the smaller slices. The constraint is that languages with more inventory dominate the gradient. Set minimum mix shares and log the token share actually seen, then accept by language and by programming language.

## TRAIN-045. Hidden two-dimensional weights still use AdamW, the first and second moments fill memory, and the momentum matrices of those layers have a high condition number, so the update is dominated by a few directions. What does Muon (Keller Jordan, 2024) do to such a matrix? Why do the token embedding, the output head, and the biases stay on AdamW? For momentum G = [[0.40, 1.20], [−0.80, 0.30]], what are its Frobenius norm, two singular values, condition number, and polar factor UVᵀ? What singular values should UVᵀ have? For one 4096×4096 matrix, how many GiB do Adam’s fp32 first and second moments occupy, and how many GiB does Muon’s single fp32 momentum occupy? Why does a production implementation use about 5 Newton-Schulz steps rather than an SVD on every step?

**Answer:** Muon is an optimizer for two-dimensional hidden weights. It first forms the momentum update G, then replaces G with the nearest semi-orthogonal matrix, whose ideal target is UVᵀ from the singular value decomposition G = U Σ Vᵀ. Every singular direction is then brought to the same scale, so a few large singular values no longer dominate the step. The token embedding, the output head, biases, and gains stay on AdamW, because those parameters are not the dense two-dimensional maps inside hidden layers, and the public recipe leaves them on AdamW explicitly. For this G, the Frobenius norm is about 1.526434, the singular values are about 1.265636 and 0.853326, and the condition number is about 1.483181. The polar factor UVᵀ is about [[0.330350, 0.943858], [−0.943858, 0.330350]]; both of its singular values are 1, and the condition number becomes 1. A 4096×4096 matrix has 16,777,216 entries. Adam’s fp32 first and second moments occupy 2 × 16,777,216 × 4 = 134,217,728 bytes, which is 0.125 GiB. Muon keeps one fp32 momentum, 67,108,864 bytes, which is 0.0625 GiB. A full SVD on every large matrix is too slow, so production code approximates UVᵀ with a Newton-Schulz iteration. Keller Jordan’s public 2024 form uses 5 steps of a quintic with coefficients 3.4445, −4.7750, and 2.0315. That is approximate orthogonalization, not the exact UVᵀ. This toy uses classical Newton-Schulz: after normalizing by the largest singular value, 5 steps return the UVᵀ above, which is enough to check that orthogonalization should make every singular value 1.

**Deep dive:** The polar factor, the classical iteration, and the memory bill can be run directly:

```python
import math

def polar_2x2(G):
    a, b = G[0]
    c, d = G[1]
    ata00, ata01, ata11 = a * a + c * c, a * b + c * d, b * b + d * d
    tr = ata00 + ata11
    det = ata00 * ata11 - ata01 * ata01
    disc = math.sqrt(max(tr * tr - 4.0 * det, 0.0))
    l1 = (tr + disc) / 2.0
    l2 = (tr - disc) / 2.0
    s1, s2 = math.sqrt(max(l1, 0.0)), math.sqrt(max(l2, 0.0))
    v1 = [ata01, l1 - ata00] if abs(ata01) > 1e-15 else [1.0, 0.0]
    n = math.hypot(v1[0], v1[1])
    v1 = [v1[0] / n, v1[1] / n]
    v2 = [-v1[1], v1[0]]
    def apply(v):
        return [G[0][0] * v[0] + G[0][1] * v[1], G[1][0] * v[0] + G[1][1] * v[1]]
    u1 = apply(v1)
    u2 = apply(v2)
    u1 = [u1[0] / s1, u1[1] / s1]
    u2 = [u2[0] / s2, u2[1] / s2]
    polar = [
        [u1[0] * v1[0] + u2[0] * v2[0], u1[0] * v1[1] + u2[0] * v2[1]],
        [u1[1] * v1[0] + u2[1] * v2[0], u1[1] * v1[1] + u2[1] * v2[1]],
    ]
    return polar, (s1, s2)

G = [[0.40, 1.20], [-0.80, 0.30]]
polar, (s1, s2) = polar_2x2(G)
frob = math.sqrt(sum(x * x for row in G for x in row))
print(round(frob, 6), round(s1, 6), round(s2, 6), round(s1 / s2, 6))
print([[round(x, 6) for x in row] for row in polar])
X = [[G[i][j] / s1 for j in range(2)] for i in range(2)]
for _ in range(5):
    xtx = [[X[0][i] * X[0][j] + X[1][i] * X[1][j] for j in range(2)] for i in range(2)]
    mid = [[3.0 - xtx[0][0], -xtx[0][1]], [-xtx[1][0], 3.0 - xtx[1][1]]]
    X = [[0.5 * (X[i][0] * mid[0][j] + X[i][1] * mid[1][j]) for j in range(2)] for i in range(2)]
err = max(abs(X[i][j] - polar[i][j]) for i in range(2) for j in range(2))
print([[round(x, 6) for x in row] for row in X], err)
n = 4096 * 4096
print(2 * n * 4 / 2**30, n * 4 / 2**30)
assert abs(frob - 1.5264337522473748) < 1e-12
assert abs(s1 - 1.2656362863017376) < 1e-9 and abs(s2 - 0.8533257237399715) < 1e-9
assert err < 1e-9
assert 2 * n * 4 / 2**30 == 0.125 and n * 4 / 2**30 == 0.0625
```

The first line is the Frobenius norm, the two singular values, and the condition number. The second line is UVᵀ. The third line is the matrix after 5 classical Newton-Schulz steps and its maximum absolute error against UVᵀ. The last line is 0.125 and 0.0625.

Why orthogonalize. If a hidden-layer update has a high condition number, the step moves almost only along a few directions, and other directions stay small even when their gradient is useful. Replacing the update with UVᵀ drops the singular values and keeps the directions, so weaker directions step at the same scale. This is not the same as Adam dividing each coordinate by a second moment: Adam rescales elements, while Muon rescales the singular directions of the whole matrix.

Implementation boundaries. Muon takes only two-dimensional hidden weights; a convolution kernel is flattened to two dimensions first. Its learning rate cannot share AdamW’s number; public examples usually use a larger learning rate for the Muon group. Moonshot’s February 2025 report says that scaling Muon to larger language models needs weight decay and a careful match of the per-parameter update scale. Kimi K2 (Moonshot, 2025) further uses MuonClip: attention scores rise more easily under Muon, so after the update the Q and K projections are shrunk per head. That is a stabilizer, not the orthogonalization itself. Accept the change only after checking that hidden updates have nearly equal singular scales, that the embedding and output head still use AdamW, and that validation loss and step time are compared with an AdamW baseline.

**Follow-ups:** If the output head is also handed to Muon, where does the public recipe expect the first failure? What range must the largest singular value enter before classical Newton-Schulz, and what happens otherwise? Muon saves optimizer state — do activation and weight memory fall with it?

**Extended questions:**
- Change G to [[2.0, 0.0], [0.0, 0.5]], write its singular values and UVᵀ, and say what the condition number changes from and to.
- If the momentum is stored in bf16, how many GiB does one 4096×4096 momentum occupy?
- Design a comparison table with parameter group, optimizer, learning rate, state bytes, and validation loss.

**Reasoning:** The goal is to stop a hidden-layer step from being monopolized by a few singular directions, and to account for state memory. The constraint is that a full SVD is too slow, and the embedding and output head still belong on AdamW. First compute the singular values, condition number, and UVᵀ of the given G, then check that orthogonalization makes every singular value 1, and finally separate 0.125 GiB from 0.0625 GiB on a 4096×4096 matrix. Accept the answer if those numbers are right and the embedding and output head remain on AdamW.
