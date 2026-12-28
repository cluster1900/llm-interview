# Model Internals: Transformers and Language Models

[← Back to contents](../README.md)

## ARCH-001. A 7B vocab must grow from about 32k to about 128k to cut Chinese fertility. d_model=4096. If the embedding and LM head stay tied, how much parameter and VRAM do you save? When chat-template special tokens almost only appear on the output side, which tokens does tying injure first?

**Answer:** Untied, you store two `V×d` matrices: 128k × 4096 ≈ 5.24×10⁸ parameters each, about 1.05B total, roughly 0.98GiB apiece in bf16 (~1.95GiB; GiB = 2³⁰ bytes throughout). Tying stores one copy: you save about 0.52B parameters and ~0.98GiB resident, which is not a rounding error on a 7B. If a special token is almost only predicted as the next id and almost never read as input, tying forces one vector to be both embedding and output row. The compromise hits **stop tokens, role separators, and tool marks** first: missing stops or role strings leaking into the body.

**Deep dive:** Autoregressive input embeddings and the output projection share a vocabulary, so tying (same matrix or its transpose) is reasonable when the input and output distributions match, as in plain language modeling: seeing a piece and predicting it share geometry. You enlarge the vocab so Chinese splits less (lower fertility). New rows initialized at random and then tied can still converge, but chat specials break the symmetry—ids such as `<|assistant|>` appear in the loss mainly as targets and almost never in user text, so the embedding row gets little input gradient while the output row must be sharp; one tied vector is then “rarely read, must write well.” Untying lets the head learn prediction while the embedding stays small or frozen; special-token exact match usually steadies immediately, at the cost of another ~0.98GiB and a second overfitting surface. Scale: a tied 32k vocab is ~0.24GiB of embedding; 128k is ~0.98GiB, so the vocab jump itself moves more memory than the tie bit—do not treat “a few tens of thousands of rows” as cheap. Boundary: byte-fallback or very fragmented Chinese pieces still favor tying because they are frequent on both sides; only the thin slice that is output-heavy and input-near-zero is worth untying or giving private untied rows. Eval together: Chinese fertility and window use, special/stop exact rate, and whether English short context regressed after the vocab jump. Do not report only “7% fewer parameters.”

**Follow-ups:** If you untie only specials and keep the rest tied, which two index ranges do you maintain; after a vocab grow the old ids must stay stable—or what silent misalignment do cached tokenizers cause; when the untied LM head uses a larger learning rate, do you freeze the embedding or train both.

**Extended questions:**
- Recompute parameters and GiB tied vs untied at V=128000, d=4096, bf16, as a fraction of 7B.
- How do you use synthetic sequences where specials appear only as targets to show tying is hurting stop behavior rather than Chinese splits?
- If you keep tying after the vocab grow and add a per-special scale or bias, which gradient path still differs from a fully untied head?

**Reasoning:** Cut Chinese fertility without blowing a 7B fit. V×d at 128k is already GiB-scale, and chat specials are statistically asymmetric. Count the saved matrix, then spend untying on output-heavy, input-rare ids. Accept on fertility, stop/role exactness, and short English regression—not on total parameter count alone.

## ARCH-002. When you stop training one small model per product line and share a single foundation model, what disappears from the engineering ledger and what shows up instead?

**Answer:** What disappears is the main path of collecting labels, training weights, and babysitting a training cluster for every classification or extraction task. What shows up is a product system around one general model: prompt and context assembly, retrieval and tools, eval sets, safety filters, routing, and token billing. A foundation model moves the capability ceiling from “what classifier this labeled set can support” to “what generation this context can constrain,” but the model is not the product—authorization, refusal, and fallback still belong to the business. Typical signals that a line should not be forced onto the shared model: calibrated probabilities, hard on-device latency, or outputs that must be auditably deterministic.

**Deep dive:** A foundation model is pretrained with a self-supervised objective on a huge mixed corpus (commonly next-token prediction), yielding transferable representations and a generation prior, then adapted with prompts, RAG, tools, or light fine-tuning. The engineering center of gravity shifts from “feature work + one checkpoint per task” to “context budget + version drift + hallucination or injection incidents.” The cost structure flips with it: the main bill is often inference tokens × unit price, not GPU-hours from retraining twenty small models each month. Eval headcount does not vanish; it expands from offline accuracy to traces (prompt, retrieved spans, tool I/O, output). Failure modes differ too: a small classifier emits a wrong closed-set label out of distribution; a foundation model fluently invents a paragraph that looks like policy. Observability therefore has to replay a full request, not just a task-score dashboard.

**Follow-ups:** Under what data volume and latency constraints are prompting, retrieval, and SFT each worth it; how do you regress after a vendor model revision so quality does not silently drop; which business metrics show that total cost of ownership fell, rather than GPU utilization alone.

**Extended questions:**
- For a closed-label QA task with only a few thousand stable labels, why might you keep a small classifier?
- After the foundation model is wired in, should the permission boundary sit in the prompt layer, the retrieval layer, or the tool sandbox?
- How would you compare the old small model vs the foundation model + RAG on shadow traffic so you are not judging from one pretty reply?

**Reasoning:** Start from the goal “reuse one general prior, stop training many weight sets” and the constraints of correctness, authorization, and rollback. List the training pipelines that go away and the inference-time control plane that appears, then keep a specialist model where the new failure shape is unacceptable. Validate three things: task scores do not drop, a request is replayable, and token cost can be attributed per product line.

## ARCH-003. Records must stay on the intranet and you serve 20 million tokens a week. When should you refuse an external closed API?

**Answer:** Start with residency: if notes, prompts, or logs cannot leave the campus, an external closed API is out, no matter how strong the model is. If compliance would allow it, run the numbers—20 million tokens a week rarely pays for a dedicated-GPU self-host (power, idle time, on-call), so a closed API is often cheaper. Refusing the API takes three things at once: a hard compliance line, an acceptable quality gap, and a team that can evaluate, patch, and page outages. The usual landing spot is routing: requests that carry records stay on an on-prem open-weight model; only a few de-identified hard cases may go to a controlled external model.

**Deep dive:** “Open weights” means you can obtain parameters and the tokenizer. It does not mean the license allows commercial use, and it does not mean you can audit alignment data or safety policy. A closed API buys ongoing upgrades, tooling, and a contractual SLA; you pay with non-reproducible outputs, rate limits and prices you do not control, and contract language about whether prompts may be used to improve the service. Order-of-magnitude: 2×10⁷ tokens/week is about 10⁹ tokens/year; at publicly quoted “a few dollars per million tokens,” yearly model spend often lands in the hundreds to low thousands of dollars, below depreciation on a datacenter GPU. If you need first token <200 ms on campus, offline fine-tuning, or turn-by-turn audit replay, control is worth more than the sticker price. Edge cases: being able to download weights is not permission to ship; commercial clauses, output watermarking, and a missing ops bench can all kill an “open” plan. Score quality evals, p95 latency, cost per token, residency, fine-tune rights, and exit lock-in side by side—not a public chat leaderboard alone.

**Follow-ups:** Which legal risk sits on open weights versus open training data? If a vendor offers a dedicated private cloud, is that still the closed API you wanted to refuse, and do you still self-host? If quality is a few eval points worse, can retrieval and tools close the gap?

**Extended questions:**
- At 2 billion tokens a week, how do you estimate the cost crossover between self-hosting 7B / 70B and staying on an API?
- How would you build a notes eval set that shows an on-prem 14B can replace an external large model on this task?
- If a router sends a field that was not de-identified off-campus, which request metadata should monitoring capture?

**Reasoning:** Order constraints as residency/compliance → minimum task quality → latency and fine-tune needs → cost. Use the red line to drop APIs that cannot stay on campus, then estimate TCO from token volume so you do not self-host “for autonomy” while volume is still too small. Accept with sliced evals, refusal rate, latency, and audit logs—not brand reputation.

## ARCH-004. A 4k-token training example can compute loss in one parallel pass, yet producing 200 tokens still takes 200 sequential steps. Why does the same autoregressive factorization yield two completely different degrees of parallelism?

**Answer:** Autoregression factors the joint as ∏_t P(x_t | x_<t). At train time the true prefix is already in the example; a causal mask only blocks looking ahead, so every position can predict the next token in one forward pass and one cross-entropy. At generation time the next input is the token just sampled. That is a real data dependence a mask cannot remove, so decode steps grow linearly with output length.

**Deep dive:** Training is dominated by a [batch, T, d] multiply laid out across T. Decode effectively has sequence length 1, so utilization drops. A KV cache keeps already computed K and V so step t does not reproject the first t−1 tokens: compute falls from O(t) to “new position only,” but cache reads still grow with t and long outputs often become bandwidth-bound. Time-to-first-token is the prompt prefill; later token latency is one decode step plus cache traffic. A bad sample at step k enters every later condition and errors accumulate down the chain. Speculative decoding and multi-token prediction cut serial steps without changing the chain rule; parallel denoising models replace the factorization itself.

**Follow-ups:** Why does a causal mask unlock training parallelism but not generation? Which part of the data path is teacher forcing, and which is exposure bias? Does the KV cache save compute, memory, or swap one for the other? If the training target predicts the next 4 tokens at once, how do serial step count and calibration error change?

**Extended questions:**
- With a 2k prefill and 512-token decode, roughly what share of end-to-end latency is serial steps, and how does latency jump if the cache is evicted?
- Does the same serial bottleneck appear when you autoregress over image patches or audio frames? What tricks advance several steps at once?
- If training computes loss on prefixes the model itself just produced (no teacher forcing), how do throughput and early collapse risk change?

**Reasoning:** In the chain rule, x_<t is a dataset constant during training and a random output of the previous step during generation. Constants can be batched across T; random outputs draw sequential edges in the graph and drop parallelism from T to 1. Speedups either cache intermediates, predict several future positions, or abandon the factorization.

## ARCH-005. A support reply reads like a human agent but cites the wrong policy — is that corrupted weights, or is that how generation works?

**Answer:** It is the mechanism. A large language model tokenizes the input, a Transformer produces a next-token distribution over the vocabulary, and greedy or sampled decoding writes a continuation. The training objective makes the continuation sound like support-desk text in the mixture, not look up a guaranteed-correct policy table. Fluent but wrong policy means a high-likelihood “support voice” was sampled; factuality was never in the loss. Corrupted weights more often show up as NaNs, garbage, or a crash, not polished mix-ups. Put constraints on retrieval (inject the current policy), decoding (refuse or force a citation when unsupported), and post-processing (rules or a tool check)—do not start by reloading the checkpoint.

**Deep dive:** The data path is tokenize → embedding → L layers of causal self-attention and FFN → LM head logits of shape about `[vocab]` → temperature / top-k / top-p sampling. Vocabularies commonly sit from tens of thousands to a few hundred thousand; there is no separate “truth head.” Temperature only sharpens or flattens the distribution; it does not turn a wrong clause into the right one. When the context lacks the policy, or retrieval returns a stale or competitor snippet, the model fills the hole with similar phrasing from pretraining—and fluency can even go up. Unlike a classifier, there is no closed label set, so a string that merely looks like an answer is a legal sample. Online, log “did we cite a policy span, and does that ID hit the knowledge base,” not just BLEU or a human impression of polish.

**Follow-ups:** For the same hallucination, how do raising temperature vs turning RAG off each change the rate; if policy updates weekly, which path has shorter lag—weight fine-tuning or retrieval refresh; how a gold set of “refuse unless grounded” items separates model skill from assembly bugs.

**Extended questions:**
- If decoding may only copy spans from the policy text, which conversational abilities do you give up?
- In a multi-turn thread, stale policy left in history—does the model trust history or the new retrieval?
- How would you replace “the model recites policy from memory” with a tool call to a policy API?

**Reasoning:** Align the training objective (next-token likelihood) with the inference interface (a conditional language model), then classify the incident as “fluent and ungrounded” vs “numerics blew up.” Fix the first as missing system constraints; only the second is a checkpoint issue. Accept on policy-check pass rate and refusal rate, not on fluency.

## ARCH-006. The same mixed Chinese–English code snippet is ~800 tokens on one model and ~1400 on another. How do you tell product this is not “creative billing”?

**Answer:** Token count is defined by that model’s vocabulary and segmentation rules, not by characters or words. Mixed language, identifiers, whitespace, and punctuation merge very differently across vocabs: an English-heavy table often falls back to shorter pieces or bytes on CJK and symbols, so the same ~100 lines can move from about 800 to about 1400 (always measure with the real tokenizer). B is not necessarily overcharging, but the same user-visible string consumes more of B’s context window. Truncation and invoices must use the serving tokenizer, not a character budget. What you align with product is “the token bill of this request under this model,” together with unit price and quality.

**Deep dive:** A rough English rule of thumb is sometimes “about 4 characters per token”; Chinese on an English-heavy vocab often lands near one character per token or worse. CamelCase, indentation, and operators fragment further. Role separators and BOS/EOS add a fixed per-turn overhead. The window simultaneously holds system prompt, history, retrieval, and reserved output; 800 vs 1400 means ~600 fewer tokens for retrieval and multi-turn history—the window hits the wall before anyone’s intuitive “word count.” Billing is typically (input tokens + output tokens) × price; if you audit B’s invoice with A’s counts, it will never match. Boundary: byte fallback can turn one Unicode character into several tokens; a domain word that made the vocab collapses to one. Before launch, histogram p50/p95 tokens on production samples, not an English-prose coefficient.

**Follow-ups:** How you explain to finance that the same feature on two models can honestly differ by 2× tokens; what breaks if you truncate on characters vs tokens in each language; which part of the input bill usually contains special tokens and the tool schema.

**Extended questions:**
- Why can you not feed model A’s token-id sequence straight into model B?
- If Chinese token efficiency is an acceptance gate, which real tickets should you sample instead of news text?
- How does squeezing the prompt (stripping spaces, abbreviating code) save tokens while hurting the model’s ability to read the code?

**Reasoning:** Start from “the billing unit is the length of this model’s tokenizer output,” drop the character-alignment illusion, and explain the price and truncation gap with actual encode counts and remaining window on the same string. Accept with a reproducible encode script and a p95 histogram, not a verbal conversion.

## ARCH-007. For a Chinese–Japanese–English support desk, do you whitespace-split then WordPiece, or feed raw strings to SentencePiece? Decide with two examples that break.

**Answer:** Prefer SentencePiece on the raw unsegmented string (BPE or Unigram). Chinese and Japanese usually have no spaces between words, so a whitespace pre-tokenizer treats a whole Chinese sentence as one “superword,” and WordPiece can only smash it or blow the length. WordPiece-after-whitespace typically breaks on `退货政策如下：` as one block, or on English `don't` / `SKU-123` if punctuation rules disagree with training. SentencePiece typically breaks when the corpus is Chinese-heavy: English code and URLs shatter and p95 tokens spike. I would pick SentencePiece and roll back if p95 tokens and junk splits on English/code tickets exceed budget—then retrain or add a code-aware pre-split.

**Deep dive:** WordPiece also learns subwords, but merges lean toward improving LM likelihood; encoder stacks in the BERT family often use it, mark continuations with `##`, and historically assume a whitespace/punctuation word pre-tokenizer. SentencePiece treats space as a normal character (often shown as `▁`) and does not need a language-specific segmenter, which fits CJK. Unigram pruning starts from a large vocab and drops pieces to maximize likelihood instead of greedy merges. Either way, serving must use the exact same vocab and preprocessor as training—swapping the tokenizer is swapping the model. Two gold failures are enough: a space-less Japanese address (scheme A tends to swallow or shred the block) and an underscored English order id (scheme B on a Chinese-majority vocab may byte-split). Lock those two encode sequences and the detokenized strings; do not argue from “friendlier to Chinese.”

**Follow-ups:** If traffic is 90% Chinese and 10% code, do you route two tokenizers; what boundary does WordPiece’s `##` vs SentencePiece’s `▁` store in the embedding; after you retrain a tokenizer, how must old SFT corpora be re-encoded.

**Extended questions:**
- With zero-width characters or full-width spaces, which pipeline is bypassed first by a safety keyword check?
- If keys inside tool JSON are over-split, how does that raise malformed tool-call rates?
- Why does “generic segmenter, then map into the model vocab” almost always lose quality?

**Reasoning:** Constraints are CJK without spaces plus stable English/order-id splits, so drop anything that requires whitespace pre-tokenization, then hold SentencePiece’s English regression with p95 tokens and gold round-trips. Accept on fixed-sample encode/decode and per-locale percentiles, not language intuition.

## ARCH-008. After pretraining switches from next-token to 15% random masking, why is the model better as a sentence encoder and almost unable to stream chat?

**Answer:** Random masking lets each hidden position see left and right context, so the model learns bidirectional fill-in-the-blank; pooled sentence vectors fit symmetric similarity. Chat needs the causal factorization p(x_t | x_<t) and the ability to emit one token at a time. A masked objective has no such chain; forced generation is “pick a site, fill the mask, remask,” which cannot stream. Changing the pretraining target changes the attention mask and the output head. It is not a coat of paint.

**Deep dive:** Autoregressive: input [t₀ … t_{n−1}], target [t₁ … t_n], causal mask, loss at every position, dense supervision per forward. Masked language modeling: typically about 15% of tokens become mask / random / original, loss only there, each prediction uses full bidirectional context. The inference loop is different: AR uses a KV cache with O(1) projection and O(t) attention per step. A masked model that generates must pick a length and iteratively rewrite undecided sites; step count is tied to quality, and you cannot push the first token to the user as it appears. Magnitudes: the same 8B model on a 4K sequence has 4096 supervised positions under AR and about 614 under 15% masking—sparser gradients, but each signal carries full bidirectional context. Edge cases: span corruption and prefix LMs (bidirectional prefix, causal suffix) sit in between. A common production split is a masked/bidirectional model for retrieval and an AR model for generation. “Can fill a hole in a sentence” is not “can chat.”

**Follow-ups:** Why can’t you casually raise 15% to 50%? For AR sentence vectors, which is weaker—last-token or mean pooling—and how do you fix it? Where does latency differ between non-AR iterative decoding and a real decode loop?

**Extended questions:**
- If you use a 15% masked model for translation, what extra structure do you need before it can decode autoregressively?
- On the same corpus, which objective usually burns more tokens to reach the same validation loss?
- What happens in the forward pass if a chat prompt has a mask token inserted in the middle?

**Reasoning:** Back out the probability factorization the product needs: streaming chat wants causal conditionals; sentence vectors want bidirectional interaction. Align those with each objective’s mask, loss sites, and inference loop, and “better vectors, no chat” follows. Accept with retrieval metrics and a yes/no on streaming tokens.

## ARCH-010. You want a vocab of about 30k. Why does BPE’s merge order pack a frequent English word into a couple of pieces while a formula that appears three times is shredded?

**Answer:** BPE starts from characters or bytes and repeatedly merges the most frequent adjacent pair in the current corpus into the vocab until you hit about 30k (or whatever cap you set). A word that appears a hundred thousand times has internal pairs that merge early and often ends as 1–2 subwords. A formula that appears three times never outranks mass pairs like “th” or “ing,” so it stays shredded. After a domain shift, inspect term fertility (tokens per word) first: a smashed term wastes window and never becomes a stable unit.

**Deep dive:** Train: count pair frequencies → merge the winner → refresh adjacency → repeat. Encode by greedily applying the learned merges left to right (library details vary; the merge table is the contract). For example, if `unhappiness` is globally frequent you may first get `ness` and `happy`, then longer chunks; `C6H12O6` is a rare digit/letter interleave with single-digit pair counts, so the vocab often keeps only character-level shards. Byte-level BPE avoids UNKs, but rare Unicode and formulas can still split on bytes—one visible character, several tokens. A larger vocab can “remember” mid-frequency domain terms, at the cost of a bigger embedding matrix (about `vocab × d`). Boundary: BPE does not owe you morphology; `un-happiness` and `unhappi-ness` are both legal and depend on corpus counts, not a grammar book.

**Follow-ups:** If the merge rule maximizes language-model likelihood (WordPiece-style), do rare terms fare better; growing the vocab toward 100k, what do you trade in embedding memory vs Chinese/code fertility; how domain-term coverage tells you whether to retrain the tokenizer on vertical text.

**Extended questions:**
- Why can a finished BPE table not keep merging online on new traffic at inference?
- When numbers are split to single digits, what error pattern shows up in addition and subtraction?
- If fertility on English prose vs JSON logs differs by an order of magnitude on the same vocab, whose budget should set the context cap?

**Reasoning:** The goal is a fixed vocab that compresses frequent pieces and avoids UNK, so merges reward frequency and rare formulas must fragment. Accept with fertility and unknown-byte rates on a domain term list, not whether a few common English words encoded as whole tokens.

## ARCH-011. Drug names shatter into six or seven subwords, a batch of terms fills half the window, and classification scores drop. Can a finished model take new vocab rows as-is, or do you quantify fertility first and then choose a fix?

**Answer:** First measure term fertility (mean subwords per term), the share of input tokens they consume, and whether the task recovers if you artificially merge the same terms into a shorter sequence — confirm it is a segmentation problem, not label noise. A finished model cannot only swap the tokenizer file: new tokens have no aligned embedding or LM head. You initialize them (for example the mean of their subword vectors) and continue pretraining, or at least train the embeddings. A from-scratch domain vocabulary segments cleanest and costs most; byte-level has no OOV but sequences can still be long. Without touching weights, normalize standard names to an already-short token sequence at inference, or put a glossary in retrieval.

**Deep dive:** Chinese drug names, formulas, and product SKUs often have no whole-word piece in a general BPE/Unigram. At fertility 6–8, 128 terms can consume nearly a thousand tokens; an 8k window loses real sentences and the classifier sees fragment co-occurrence instead of entities. Growing the vocab without training leaves new rows as random or zero vectors, out of distribution, and generation treats those ids as noise. Mean-of-pieces init makes the first step look like “one word,” but you still need enough steps for attention to use it as an atom. Vocab growth costs softmax and embedding memory linearly; doubling the table for a few hundred drug names is usually a bad deal — add a small domain block and continue training. Lightweight normalization (alias → generic name, strip spaces, unify trade names) often precedes any vocab change. Accept on term fertility, window occupancy, and entity-level F1 together, not on whole-sentence accuracy alone.

**Follow-ups:** For a new token’s embedding, is mean-of-pieces, zeros, or a copy of a near synonym more stable in the first continued-training steps? If you grow the table but leave the segmentation rule unchanged, can old text be cut in a form that coexists with the new id? Should Chinese, Latin, and trade names of one drug become one token or three?

**Extended questions:**
- Write a stats script: term list plus tokenizer in, mean fertility and share of all tokens out.
- If you may only continue-train embeddings and freeze the rest, which tasks recover, and which (e.g. generating a drug name) stay shattered?
- When mixing a domain vocab with a general vocab, how do you avoid merging ordinary Chinese words into ambiguous pieces?

**Reasoning:** The goal is less term occupancy and recoverable entities; the constraint is that existing embedding alignment cannot be casually broken. Use fertility and occupancy to prove segmentation is the root cause, then “changing segmentation implies changing and aligning weights” rules out “edit the tokenizer file only.” Pick among normalize / add a small vocab and continue-train / retrain the tokenizer by budget. Validate that term token count and entity score move together, not that the vocab got larger.

## ARCH-012. Vector search ranks “returns allowed” next to “returns not allowed.” Is the similarity formula wrong, or was the embedding never asked to separate negation?

**Answer:** Usually the training objective, not a broken cosine. Contrastive sentence embeddings pull paraphrases and topically related text together; the two refund sentences share almost every word and scene and differ by one negation, so they can sit close in geometry. Cosine only measures an angle in that space; it does not implement entailment. Switching to dot product or L2 rarely splits negation pairs. Hybrid retrieval, a negation-aware reranker, and hard filters on product or policy version work better. Also do not treat the RAG sentence vector and the LLM’s input token-embedding table as the same object.

**Deep dive:** The LLM’s token embedding is a `[vocab, D]` lookup that seeds the first layer. RAG sentence vectors usually come from a dual-encoder or instruction-tuned encoder with pooling. That encoder is trained so queries sit near positive docs and away from negatives; negatives are rarely mined as logical opposites, so antonyms become false neighbors. If chunking drops “not” into the next chunk, the vector mostly sees “refund.” Dimensionality is often a few hundred to a bit over a thousand; similarity is not a calibrated probability. Suggested order: filter on policy id and effective date, use a sparse scorer (for example BM25) to catch surface cues like “not / do not / forbidden,” then rerank with a cross-encoder for actual answerhood. If you inject negation pairs into the dual encoder, you can push every sentence containing “not” away and collapse recall. Near in embedding space ≠ true; treat it as a candidate generator only.

**Follow-ups:** Do instruction embeddings (different prefixes on query vs document) mitigate negation, or do you still need a reranker; if chunks grow from ~200 to ~800 characters, how does the chance of cutting off the negation change; when should you drop vectors and do symbolic lookup on the policy store.

**Extended questions:**
- Why can you almost never use the LLM’s token embeddings—or the mean of its last layer—as a retrieval index?
- In multilingual refund policies, negation morphemes differ—do bilingual neighbors get worse than monolingual ones?
- How would you regress with a set of “negation-only” adversarial queries so an embedding upgrade cannot look better on recall while getting logically worse?

**Reasoning:** Read off what pairing objective the embedding actually optimized; negation pairs are then out-of-objective, not a cosine bug, so fix filtering and reranking first. Accept with precision@k and false-neighbor rate on those adversarial queries.

## ARCH-013. Context grows from 2k to 8k. For one self-attention layer, by about what factor do prefill compute and decode KV reads grow, and do you trim the prompt or change attention first?

**Answer:** Length ×4. The quadratic attention terms (QKᵀ and the weighted sum over V) follow n², so prefill is about ×16; QKV projections and the FFN follow n, about ×4. Each decode step still has one new query, so compute is roughly linear in n, but the KV volume you read is also ×4 and bandwidth often breaks first. The full n² hit appears in prefill (and in a loop that wrongly recomputes the whole sequence); correct decode folds history into the cache. Trim or summarize the prompt first, because n feeds both the quadratic term and KV; only if the prompt is already the minimum necessary set do you add GQA/quantization or windowed attention—do not start by swapping the backbone.

**Deep dive:** Let head dim be Dh, heads H, `D=H·Dh`. Prefill attention FLOPs are on the order of `~ 2n²D` (plus projections `~ 4nD²`; constants vary by whether you count the output proj). For n: 2k→8k the quadratic term is ×16 and projections ×4; at long context the quadratic term can go from secondary to dominant. KV bytes are about `2 × L × n × H_kv × Dh × sizeof`; if `H_kv=H` that is about `4D` bytes per token per layer before the dtype multiplier. Illustrative: width 4096, 32 layers, fp16, full-head cache is on the order of 0.5MB per token, so 8k is a few GB—check actual `H_kv` and precision. GQA that drops `H_kv` from 32 heads to 8 cuts KV about ÷4 and decode read bandwidth with it. A sliding window caps effective k_len and gives up one-shot long-range visibility: fine for local logs, bad for “policy at the start, question at the end.”

**Follow-ups:** If average history is 1k vs 8k, where is the inflection between “trim prompt first” and “GQA first”; when windowed attention would drop the system prompt, do you pin it as an always-visible anchor or re-insert it; can block-sparse or linear attention replace prefill’s quadratic term without also dropping decode bandwidth.

**Extended questions:**
- As batch size goes from 1 to 32, does decode become compute-bound or KV-bandwidth-bound first?
- “Lost in the middle” at 8k—is that an n² compute problem or an attention-allocation problem?
- For a given n and D, where do the FFN’s O(n) and attention’s O(n²) cross inside one layer?

**Reasoning:** Write the goal as “keep the quality of n×4 without paying ×16 latency/memory,” split the quadratic compute curve from the linear bandwidth curve, and reduce n (prompt) before reducing bytes per token (GQA/quant). Verify with prefill ms, decode tok/s, and KV occupancy—not the advertised window size.

## ARCH-014. About 800k daily zh→en clause translations (source and target both ~2k tokens) plus “8k source → ~200-token summary”: when do you pick an encoder-decoder instead of the decoder-only you already serve? How do you trade input/output length ratio, cross-attention, and serving cost?

**Answer:** When the source must be **fully bidirectional** and the target is not aligned with it, an encoder-decoder is the cleaner graph: one bidirectional encode, then decode with cross-attention onto source memory whose K/V freeze when encode ends. Translation 2k→2k is long on both sides; each cross-attention step is still O(S_src), but you do not concatenate source and target into one causal string and pay (S_src+S_tgt)² self-attention plus KV on the sum. Summarization 8k→200 leans even more encoder-decoder: decode is short; the expensive part is one bidirectional encode, not an 8k causal prefill. If a good multilingual decoder-only is already in production and translation is side traffic, prefix-concat on that model is usually cheaper to operate.

**Deep dive:** Length ratio decides who pays wall-clock. A decoder-only prefills “translate:\nsource” causally; the source occupies every layer’s self-attention KV until the target finishes, and every decode step rereads that source KV. In an encoder-decoder the source never enters the decoder self-attention cache—only the frozen cross-attention memory—so target self-attention KV grows only with generated length. Illustrative: 2k+2k translation, decoder-only self-attention and KV track ~4k; encoder-decoder encodes 2k once and decodes 2k steps against a fixed 2k memory. For 8k→200, decoder-only prefill follows 8k (quadratic attention possible); encoder-decoder decode is ~200 steps. Cross-attention’s quality claim is structural, not a promise about a particular checkpoint: source tokens already mixed bidirectionally in the encoder, so a negation in the second half can bind to the first half more stably than a left-to-right causal read of the source. The other cost: two stacks are about 2× a same-depth single stack (or each stack is shallower), with a second serving graph and kernel set. 800k/day is about 9 per second on average, a few tens per second at a several-fold peak, which can amortize a dedicated translation stack; if those 800k are a trickle inside a large chat pool, a second model’s on-call and HBM often exceed the extra prefill on decoder-only. Decision order: (1) must the source be bidirectional (translation and aligned summarization: yes; chat continuation: no); (2) S_src/S_tgt ≫ 1 favors encoder-decoder on the decode side; (3) is decoder-only multilingual quality already enough. Both ends here are generation; the question is whether conditional generation should open a cross-attention path for the source, not whether a causal model should also encode retrieval vectors.

**Follow-ups:** For 8k→8k full rewrite, do you still want encoder-decoder, or does per-step O(S_src) cross-attention become the roof; if decoder-only prefix-caches a contract shared by many translations, how does that rewrite the cost; for streaming translation, must encoder-decoder TTFT wait for the whole source encode.

**Extended questions:**
- For 2k→2k versus 8k→200, estimate resident “decoder-only self-attn KV” versus “encoder memory + decoder self-attn KV.”
- If you also put a causal mask on the source, which omissions show up in translation, and how is that different from skipping cross-attention and concatenating a causal string?
- When you would still insist on decoder-only: rank quality-already-enough, traffic share, and refusing a second stack as vetoes.

**Reasoning:** Translate clauses correctly and summarize long sources cheaply. The source must align and is often much longer than the target, and a second stack may be unaffordable. Use length ratio and “does the source need bidirectional context” to price cross-attention, then compare prefill/KV against the decoder-only you already run. Accept on alignment-type error rate and GPU time per request, not on which graph is fashionable.

## ARCH-015. When you sketch a decoder-only inference graph, which of causal mask, RoPE, KV cache, and GQA break correctness if removed, and which only change speed?

**Answer:** Removing these breaks autoregressive correctness: token embeddings, a causal mask (or an equivalent “see only the past” constraint), the stacked attention + FFN + residual + norm, and the LM head. If the weights were trained with RoPE, dropping it at inference puts Q/K off the trained distribution and outputs break—a correctness error, not a quality tweak. Only a model trained from scratch without explicit position encoding (NoPE, relying on the causal mask) can still run, with weaker sentence order, copying, and length extrapolation. KV cache and FlashAttention are inference implementations: they should match recomputation numerically; removing them should only slow you down. GQA/MQA is a head-sharing choice fixed at training time—you cannot flip it at serve time or load one as the other (shape mismatch or a silent mis-slice), but an MHA checkpoint can be converted to GQA by mean-pooling K/V heads within each group into one head, then a brief uptraining (a small fraction of the original pretraining compute, as in the GQA paper, Ainslie et al. 2023). Calling all four “architecturally mandatory” misleads debugging: a wrong mask is a right/wrong bug; a wrong cache is first a speed and numerical-equivalence bug.

**Deep dive:** Shape contract: hidden state `[B, S, D]`, Q after the head split `[B, H, S, Dh]`, and under GQA K/V may be `[B, H_kv, S, Dh]` with `H_kv < H`. Prefill needs a lower-triangular mask so position i cannot read past i; if decode dots one current query against cached K, the mask is implied by what lives in the cache. Residuals make depth trainable. Modern stacks often use Pre-Norm + RMSNorm and a gated SwiGLU FFN—expressivity and stability choices, not “next-token is undefined without them.” Weight tying of the LM head and embedding is optional. MoE replaces the FFN and is also not skeleton. Failure map: missing causal mask → train loss looks too good, decode disagrees with train; missing KV cache → answers should be nearly unchanged but every step recomputes the prompt; RoPE-trained weights served without RoPE → wrong outputs; trained NoPE (no RoPE/ALiBi/relative bias) → swapped sentences and “k-th item” tasks degrade; loading GQA weights as MHA → hard error or a silent mis-slice.

**Follow-ups:** Does Pre-Norm → Post-Norm hurt training stability first or inference numerics; how far a no-explicit-PE (sometimes called NoPE) causal model can go; how you prove cache equivalence by comparing per-token logits with the cache toggled on the same input.

**Extended questions:**
- Is multi-head an expressivity knob or a correctness requirement? What can a single-head decoder still do, and where does it fall over?
- Why does mean-pooling MHA KV heads into GQA without uptraining lose quality, and what does the short uptraining recover?
- How does putting norm before vs after attention change gradient scale and how deep you can stack?

**Reasoning:** Label each piece as “without it, is the next-token conditional still well-defined / still trainable / only a throughput change,” then back the label with one concrete failure. Accept with a mask unit test, logits alignment with cache on/off, and an ablation on position-sensitive tasks.

## ARCH-016. If you keep hidden size fixed and replace 32 heads with one wide head, where do expressiveness and KV bandwidth each take the hit?

**Answer:** One head shares a single attention map across the sequence and can learn only one “who attends to whom” pattern. Multi-head splits the same hidden size into subspaces, e.g. 32×128, so heads can simultaneously track syntax, coreference, proximity, then concatenate back. QKV parameter count barely moves under that reshape. KV-cache bytes scale with KV heads × head_dim: if every query head still owns a KV pair, 32→1 cuts bandwidth about 32× and usually hurts expressiveness a lot. That is why GQA/MQA keep many Q heads and fewer KV heads.

**Deep dive:** Head h computes softmax(QₕKₕᵀ/√dₖ)Vₕ, then concat and Wᴼ. dₖ = d_model / n_heads, e.g. 4096/32=128. Heads do not share the attention matrix, which is the point. More heads are not free: head_dim below about 32 weakens the dot product; too many heads go redundant. GQA shares K/V across a group of query heads, so cache grows with KV heads, not query heads: 32 query / 8 KV is about one quarter of full MHA. Swapping a 32-head MHA checkpoint to 8-head GQA without training it that way is an architecture mismatch; if coreference drops, check the training layout before blaming “not enough heads.”

**Follow-ups:** Why head_dim is usually 64 or 128 rather than 16; how much bandwidth MQA saves on long context and which alignment tasks it tends to hurt; how you would visualize whether heads actually specialized.

**Extended questions:**
- Write per-token KV bytes for MHA, GQA, and MQA, and plug in 32 query heads, 8 KV heads, dₖ=128, FP16.
- If one head dies or explodes, how can Wᴼ absorb that into the residual stream?
- If inference bandwidth is the hard cap, which tasks must you score before choosing a head layout?

**Reasoning:** Hidden size is fixed; the knobs are “how many independent alignments” versus “how many KV tensors.” Expressiveness tracks the former, bandwidth the latter times precision. Split those two, then choose MHA versus GQA, and accept only if coreference, long-range lookup, and throughput all hold.

## ARCH-017. At generated position t, how many rows do Q, K, and V have? If the score is wrongly Q·Qᵀ, which projections become dead weights?

**Answer:** On a correct decode step, Q has one row (the current token); K and V have t rows (past plus current). They are linear maps of that layer’s normalized hidden state through `W_Q, W_K, W_V`, then split into heads. Scores should be `QKᵀ / √Dh` with shape `[B, H, 1, t]`, then a weighted sum of V. If the training graph uses `QQᵀ` for scores and V still comes from `W_V`, `W_K` never enters the graph and its gradient should be ~0—a dead weight. `W_Q` then plays both query and “fake key,” and the retrieval split is gone. Note: swapping the names of K and V when training from scratch is often just a reparameterization and loss can still fall—define the bug as “who never entered the dot product,” not “the variable names are crossed.”

**Deep dive:** Shape contract:

```
Q: [B, H, q_len, Dh]   # decode: q_len=1; prefill/train: q_len=S
K: [B, H_kv, k_len, Dh]
V: [B, H_kv, k_len, Dh]
scores: [B, H, q_len, k_len]
```

Q is “what this position is looking for,” K is “the index each past position offers,” V is “the content being aggregated.” `1/√Dh` rescales the dot product so softmax does not saturate. A mistaken `QQᵀ` at train time still has scores `[B, H, S, S]`, so a shape unit test can pass—you have to watch `W_K`’s grad norm or whether the parameter updates. Under GQA, `H_kv < H`; K/V still have `k_len` rows, just fewer heads, and query heads share groups. Boundary: prefill’s Q also has S rows, but that is one parallel shot, not decode rebuilding Q with t rows every step. Computing full-sequence Q at decode and slicing the wrong score row shows up as mis-aimed attention plus wasted FLOPs.

**Follow-ups:** Why swapping V and K during training can still converge; what you lose if there are no separate `W_Q/W_K/W_V` and attention uses the same x (an older variant); how one attention map tells you whether the model is copying context or retrieving with the current query.

**Extended questions:**
- If Dh grows from 64 to 256 and you forget to scale the dots, what numerical symptom appears in softmax first?
- In cross-attention, whose length sets Q’s rows and whose length sets K/V’s rows?
- If you apply RoPE only to K and forget Q, does relative position still hold?

**Reasoning:** From “this step adds one position,” write the row contract, then substitute the bad formula into the graph and see whose gradient vanishes. Accept with shape asserts plus a `W_K` gradient probe, not with “loss still went down.”

## ARCH-018. After widening head_dim from 64 to 256 the attention collapses to one-hot. How do you use the variance of the dot product to decide whether to scale by √dₖ?

**Answer:** Start by estimating the scale of Q·K. If coordinates are roughly zero-mean, variance about 1, and weakly dependent, the unscaled dot product has variance about dₖ: going from 64 to 256 grows the standard deviation from about 8 to about 16. Huge positive and negative scores push softmax into saturation, weights go nearly one-hot, and gradients on the logits vanish. Dividing by √dₖ brings that variance back to order 1 so attention stays on a trainable slope.

**Deep dive:** With q,k ∈ ℝ^{dₖ} and q·k = Σᵢ qᵢkᵢ, independence plus unit variance gives Var(q·k)=dₖ, so √dₖ is a constant-scale reset of the scores that enter softmax. Real Q and K after a linear map need not have variance 1; some stacks also multiply by a learned scale or RMSNorm Q/K, so “must divide by √dₖ” is not the only stabilizer. Still, growing dₖ with no scaling is the usual way to saturate. The softmax Jacobian carries pᵢ(1−pᵢ), which dies as p→0 or 1. Entropy of a layer’s attention near 0 flags collapse; the gradient norm on QK is the cross-check. Typical head_dim is 64 or 128; 64→256 with the old scale is roughly halving the temperature and makes training brittle.

**Follow-ups:** If Q and K are already RMSNormed per head, do you still divide by √dₖ; when a learned scale and √dₖ coexist, which one dominates; how do attention entropy and gradient histograms separate “under-scaled” from “learning rate too high.”

**Extended questions:**
- Under the i.i.d. unit-variance assumption, write Var(q·k) and the variance after dividing by √dₖ.
- If the true activation variance is σ² rather than 1, what should the scale factor become?
- How would you dump percentiles of one layer’s attention logits from a single forward pass to confirm saturation?

**Reasoning:** The goal is a stable softmax input. The constraint is that a wider head sums dₖ products, so variance grows linearly. Write the variance, then the saturated gradient, then match entropy and grad logs. If Q/K are already normalized, re-estimate variance before keeping or dropping the scale; do not memorize the coefficient.

## ARCH-019. A back-of-the-envelope count shows most 70B dense parameters sit in the MLPs. What does that imply for widening the FFN, adding layers, or replacing the FFN with MoE?

**Answer:** Attention QKV plus the output projection is about 4d² per layer. A two-matrix MLP with expansion ~4 is about 8d²; SwiGLU uses three projections with an inner width often around (8/3)d to 4d, and the FFN still usually holds most of the layer. Widening the FFN is the most direct capacity knob. Adding layers copies both attention and FFN and also lengthens the KV cache. MoE copies that heavy FFN into many experts and runs a few per token, trading almost-constant compute for a much larger parameter pool.

**Deep dive:** After attention has mixed context into each position, the FFN is applied independently: a common SwiGLU is SiLU(xW_gate) ⊙ (xW_up), then W_down. It does not look at neighbors; it recombines channels and stores mapping-like capacity. Illustrative scale: d=8192 and inner 28672 gives about 3×8192×28672 ≈ 7.0×10⁸ FFN weights per layer; 80 layers is about 56B, already the bulk of a 70B-class dense stack. Quantization, sparsity, and expert parallelism therefore hit the FFN first. Limits: a very wide FFN blows training activation memory; MoE adds routing imbalance, idle experts, and cross-device traffic. The FFN is not a small tail after attention—it is the main capacity bin.

**Follow-ups:** Why expansion often sits near 4 rather than 16; how to convert parameters and activations when SwiGLU adds a third matrix versus a two-layer GELU MLP; under a fixed inference FLOP budget, whether a wider dense FFN or more experts is the better buy.

**Extended questions:**
- For d=4096, 32 layers, SwiGLU inner width 11008, roughly what fraction of parameters is FFN?
- If a single FFN step cannot see neighbors, how does distant information arrive after many layers?
- After switching the FFN to MoE, which routing stats do you watch to catch expert collapse?

**Reasoning:** Split a layer: ~4d² attention versus ~8d² or three-projection FFN, so capacity lives in the FFN. If you want more knowledge under a tight decode budget, MoE-ize the FFN. If you want richer mixing, deepen the attention stack. Bound width with both the parameter formula and activation memory, not the headline parameter count alone.

## ARCH-020. Replace LayerNorm with “divide by RMS, skip mean subtraction, skip bias.” Which forward steps disappear, and why can the deep residual stream still stay on scale?

**Answer:** RMSNorm computes x̂ = x / √(mean(x²)+ε) and multiplies by a learned γ; common implementations omit β. Versus LayerNorm you drop one mean, one vector subtract, and one add-bias; the reduction is still over D, so the kernel is shorter and touches less memory. It does not pin per-dimension mean to 0 — only the Euclidean scale of the vector — so the residual stream does not inflate linearly with depth. A shared additive offset has to be absorbed by the next linear layer. Many modern decoders pair it with Pre-Norm because those skipped ops cost almost no stability.

**Deep dive:** For x∈R^D, LayerNorm stores μ, broadcasts a subtract, then a variance; RMSNorm does one mean-of-squares. At D=4096 that is several full-width reads/writes fewer per token per layer, which is visible in bandwidth over tens of layers and long sequences. The scale target differs: LayerNorm pins a near-standard-normal shape; RMSNorm pins only the second moment, so the first moment may be nonzero. If every channel shares a large additive bias, RMSNorm will not clear it, but the next W can learn to cancel. Keep the reduction in FP32 and init γ at 1 so the first layer does not immediately amplify activations. This is not “LayerNorm for free”: if a unit test assumes per-dimension mean ≈ 0, RMSNorm output will fail it — do not copy the assertion.

**Follow-ups:** Why do so many implementations delete β but keep γ? Once the residual path is already Pre-Norm, does mean subtraction still earn its keep? Stacked with a gated FFN (e.g. SwiGLU), which op owns scale and which owns sparsity?

**Extended questions:**
- Write a three-line RMSNorm and line it up against LayerNorm to mark the dropped operators.
- Under mixed precision, lifting only the RMS reduction to FP32 and leaving linears in BF16 usually kills which class of NaNs?
- If γ is frozen at 1, is deep training more likely to blow up in gradients or in activation amplitude?

**Reasoning:** The goal is a stable deep scale; the constraint is fewer ops and less memory per layer. Split LayerNorm into center / divide / affine, drop the mean-center and β that the residual path does not need, and keep divide-by-RMS plus γ. “Control the second moment; let the next linear eat bias” explains why training still works. Check that activation RMS does not explode with depth and that the loss curve stays smooth after the swap — not that the mean is zero.

## ARCH-021. When decoding the t-th target token in translation, which sequence do Q, K, and V each read? Why can the source side be cached in full, and what breaks if you also put a causal mask on the source?

**Answer:** At step t, Q comes from the decoder’s current-layer hidden state of length 1 (the current target position); K and V come from the encoder’s output over the whole source sentence, with S_src rows, independent of t. The formula is still `softmax(QKᵀ/√Dh)V`, but scores are `[1, S_src]` (or `[S_tgt, S_src]` at train time). The source side usually has no causal mask: translating token t is allowed to see the entire source. The source does not change after one encode, so source K/V are computed once and reused every decode step—unlike self-attention KV, which grows with t. If you wrongly apply a causal mask to the source, later source tokens become invisible to earlier target positions: the second half of the sentence is blocked, alignments bias toward the front, and the tail is dropped. A text-only decoder-only chat model has no second heterogeneous sequence; prompts and retrieved text are the same kind of token and belong in causal self-attention, so a dedicated cross-attention layer is unnecessary.

**Deep dive:** Self-attention takes Q, K, V from one sequence; cross-attention takes Q from the target and K/V from the source. An encoder-decoder layer typically runs causal self-attention on the target (already generated translations only), then crosses into encoder memory. Source-cache lifetime: frozen when encode finishes, not appended as new target tokens arrive; target-side self-attention KV appends one row per step. Incremental cost per step is about O(S_src · D), so a very long source bottlenecks on S_src and wants chunked encoding or compressed memory—not blame on target length. The same pattern appears whenever a fixed condition modulates another sequence, for example text features as K/V and another modality as Q; if the condition is fixed it is encoded once. Boundary: concatenating source and target into one self-attention stream can also do conditional generation, but the quadratic term follows (S_src+S_tgt)² and the source prefix occupies every layer’s self-attention cache. That is a different implementation; you cannot “turn on” cross-attention at inference on decoder-only weights—the graph must match training.

**Follow-ups:** How train loss and omission patterns differ for “future leak on the target side” vs “source wrongly causal-masked”; with source 4k and target 128, which is larger, cross-attention FLOPs or self-attention; if the user edits the source mid-dialogue, which caches must be dropped.

**Extended questions:**
- Which cache grows with generate steps, and which freezes after encode—source K/V or target self-attention KV?
- When the source is long, is the bottleneck n_q or n_kv, and how do you compress source memory?
- If the decoder must revise the source over several passes (not just look it up one way), is a single unidirectional cross-attention layer still enough?

**Reasoning:** Fix “what is being generated vs what is a read-only condition,” so Q follows the target step and K/V follow source length and can freeze; then reject a source causal mask because every source token should stay visible. Pure text has no second source, so do not add a layer for a prettier diagram. Accept on score shape `[S_tgt, S_src]`, source cache not growing with t, and whether omissions cluster in the source tail.

## ARCH-022. Training loss is already low, but autoregressive generation is incoherent. How do you use a mask A/B test to tell whether future tokens leaked?

**Answer:** The cleanest check is the same batch under a strict lower-triangular causal mask versus a fully visible mask, comparing next-token loss at every position. If the bidirectional run is much cheaper and generation still falls apart, training was copying future tokens and the loss no longer stands in for left-to-right decoding. A causal decoder must let position i see only ≤i, with labels shifted by one from the inputs.

**Deep dive:** Implementations usually add −∞ to the upper triangle of QKᵀ so those softmax weights are 0. Training is parallel: [t₀…t_{n−1}] predicts [t₁…tₙ]. If hidden state i can read t_{i+1}, the model takes a shortcut, eval loss can look great, and generation—where the future is absent—breaks. Typical leaks: flipped mask, wrong shift, unmasked padding, or cross-document visibility after packing. An attention heatmap should show a hard-zero upper triangle; the gradient of position-i loss w.r.t. a future embedding should be 0 if nothing leaked.

**Follow-ups:** Why a bidirectional encoder wants both sides; in which order padding and causal masks are written into the score matrix; when packing many documents, what a block-diagonal mask blocks that a purely causal mask does not.

**Extended questions:**
- Draw a length-5 causal mask and mark which keys position 2 may see.
- If you add the causal mask only at inference and forget it in training, what loss-versus-generation pattern shows up online?
- How would you turn “gradient to future embeddings is zero” into an automated regression?

**Reasoning:** Autoregression’s hard constraint is “no future at generation time.” Training loss transfers only when the visible range matches that constraint. Flip the mask for an A/B, then inspect shift and padding. Low loss plus bad generation is a leak until proven otherwise—not a temperature bug.

## ARCH-023. If you replace residuals in a 32-layer Transformer with overwrite updates, where does training break first, and how do gradients travel?

**Answer:** A residual writes each sublayer as y = x + F(x), so the backward pass is ∂L/∂x = ∂L/∂y · (I + ∂F/∂x); the identity term is a gradient path that skips attention and the FFN. If you switch to y = F(x), 32 Jacobians multiply, gradient norms decay or explode exponentially with depth, and loss spikes or NaNs usually show up first in the deeper blocks. Residuals are not a decorative extra edge: they keep deep layers receiving a gain near 1 and stop lower-layer features from being fully rewritten at every block.

**Deep dive:** In the usual Pre-Norm block the data flow is x ← x + Attn(Norm(x)), then x ← x + FFN(Norm(x)); the skip is identity and the shape stays [B, S, d_model]. Even if a sublayer Jacobian has singular values σ < 1, the identity still forwards the gradient unchanged. At σ = 0.9, σ³² ≈ 0.03; at σ = 0.7, σ³² ≈ 1×10⁻⁵, so a pure overwrite path is already almost disconnected at 32 layers. Post-Norm puts normalization after the add and scales that identity path away, which is why stacks deeper than about 20 layers are hard to train that way and modern LLMs put LayerNorm or RMSNorm before the sublayer. Edge cases: if F(x) and x differ by several orders of magnitude the residual itself drifts, so people zero-init the residual branch or use layer scale. At inference a residual is one elementwise add, not a latency bottleneck. Do not confuse it with concatenating two streams and projecting; that cuts the free unit-gain path.

**Follow-ups:** Why does Pre-Norm preserve the residual identity better than Post-Norm? What problem does a learnable residual scale solve? Can a longer LR warmup stabilize 32 layers if you drop residuals entirely?

**Extended questions:**
- If the residual becomes y = W[x; F(x)], how do parameter count and the backward path differ from an identity skip?
- In an 80-layer model, do embeddings mainly ride the residual upward, or does each layer rewrite them?
- If F(x) stays near 0 late in training, what did that sublayer learn, and can you prune it?

**Reasoning:** The goal is trainable depth and reusable representations; the constraint is that backprop multiplies Jacobians. Compare y = F(x) with y = x + F(x), estimate gain after 32 multiplies via σ³², and you get both “breaks in the deep layers” and why Pre-Norm keeps a clean identity. Confirm with per-layer gradient-norm curves and the layer index of the first NaN.

## ARCH-024. BatchNorm on a variable-length decoder batch makes loss jitter as soon as padding changes; normalizing each position’s hidden vector steadies it. Along which axis are mean and variance computed, and why does decode not need a running mean?

**Answer:** LayerNorm computes mean and variance on the d_model vector of one sample at one position, then (x−μ)/(σ+ε), then γ and β. On a [B, T, D] tensor the reduction is the last axis D — not other sentences in the batch, not other tokens in the same sentence. BatchNorm reduces over the batch (or batch×time), so pad fraction, sentence length, and decode at B=1 all desynchronize statistics from training. LayerNorm’s statistics come from the vector itself, so training and step-by-step decode stay in the same distribution. That is why variable-length language models use it instead of the running-mean BatchNorm common in vision.

**Deep dive:** γ and β have shape [D] so the layer can restore per-channel scale and shift after the normalize; without them every sublayer is pinned at mean 0, variance 1. The mean/variance reduction is often kept in FP32 under mixed precision: D is typically thousands, and summing many small half-precision values then subtracting a mean underflows or NaNs. With no norm at all, the residual stream accumulates and activation/gradient scale drifts with depth. Versus RMSNorm, LayerNorm subtracts the mean then divides by the standard deviation; RMSNorm only divides by RMS. Versus BatchNorm, the axis is the difference. Mask pads before the loss, but LayerNorm should not mix pad values into other tokens — and it does not, which is exactly why it fits ragged sequences.

**Follow-ups:** If someone normalizes along T (one μ, σ shared by all positions in a sentence), what happens to those statistics during autoregressive decode? After γ=1, β=0 init, what is early training actually constraining? Why must the LN reduction run at higher precision while neighboring linear layers can stay BF16?

**Extended questions:**
- Write LayerNorm on [B, T, D] and mark whether pad positions should enter μ and σ.
- Train a tens-of-layers decoder with every norm removed: where do loss and grad-norm usually blow first?
- Can LayerNorm and RMSNorm weights on the same checkpoint be swapped? Which parameters are the mismatch?

**Reasoning:** The symptom is “loss jitters when batch composition changes,” so ask which examples the statistics depend on. BatchNorm depends on other sequences in the batch, so variable length and B=1 must drift. Reducing over D makes each position self-contained; decode needs no running mean. Then use FP32 reductions and γ/β for numerics and capacity. Acceptance is train/decode statistic agreement, not only that training loss still falls.

## ARCH-025. A near-hundred-layer Post-Norm run explodes in grad-norm halfway through; switching to “normalize, then sublayer, add the residual as-is” shortens warmup. Which Jacobian did the gradient stop multiplying through?

**Answer:** Post-Norm is x←Norm(x+Sublayer(x)): both the residual and the sublayer output go through another normalize, so shallow gradients are a product of many Norm Jacobians and tens-to-hundreds of layers blow up unless learning rate crawls for a long warmup. Pre-Norm is x←x+Sublayer(Norm(x)): the residual branch is identity, so gradients can reach the embedding without passing through Norm. What you stop multiplying is the derivative of the Norm that used to sit after each residual add. Deep decoders typically use Pre-Norm plus one final norm after the last block, because the residual stream itself is no longer rescaled.

**Deep dive:** In backward, Post-Norm’s main path is ∂Norm/∂z · (I + ∂Sublayer/∂x); Norm under a mean–variance constraint shrinks gradients, and with depth the embedding updates for early tokens become unstable. Pre-Norm adds a pure +1 path and superposes the sublayer gradient, so warmup can be much shorter. The cost is that the residual only accumulates: later layers’ increments look small relative to the stream, and at the same depth a well-tuned Post-Norm sometimes wins, which is why DeepNorm (up-weight residual, down-scale sublayer init) and sandwich norms exist. Diagnose two things: whether grad-norm spikes in the first few thousand steps, and whether last-layer output RMS inflates monotonically with depth. Skip final norm on Pre-Norm and logit scale drifts, so softmax becomes peaky or flat. “It trains” is not “best at this depth.”

**Follow-ups:** Why does Post-Norm specifically need a long warmup rather than only a smaller global learning rate? If you drop the final norm on Pre-Norm, which metric breaks first — loss, grad-norm, or sampled repetition? Do DeepNorm and sandwich buy stability or capacity?

**Extended questions:**
- Draw both blocks and mark which backward path is identity and which goes through Norm.
- If you must train ~100 layers Post-Norm, besides a longer warmup, which init coefficients move?
- How do you use per-layer grad-norm curves to blame Norm placement rather than data noise?

**Reasoning:** The failure is “depth plus exploding grads”; the constraint is that the residual must still connect the bottom to the output. Write both formulas and look only at whether backward crosses Norm: Post-Norm multiplies an extra Jacobian per layer, Pre-Norm’s residual is I. That predicts a shorter warmup and an unbounded residual scale, so you add final norm. Validate with grad-norm and output RMS, not only final perplexity.

## ARCH-026. After you drop learned absolute position embeddings and keep only the causal mask, can the model still reliably notice that two instruction sentences were swapped?

**Answer:** It can notice in part, but that is not a stable position system. Bidirectional self-attention is permutation-equivariant; a causal mask lets the later sentence see the earlier one and not vice versa, so a swap changes who can read whom and theoretically still carries order. The signal is weaker than explicit positions: intra-sentence word order, absolute k-th items, and two parallel instructions of similar length smear easily. In production, relative schemes such as RoPE beat stretching an absolute embedding table because rotations do not grow a `max_len` table and usually extrapolate past the training length more controllably (still measure it—this is not infinite extrapolation).

**Deep dive:** Position can enter along at least: an absolute or sinusoidal table added to embeddings; RoPE rotating Q/K so scores depend on relative offset; biases such as ALiBi subtracted from scores; and the causal triangle itself. With only the mask, swapping two sentences (content changes index) flips visibility, so “it cannot see order at all” is false. Shuffle three numbers inside one sentence, or ask for “the second ID from the end,” and the mask does not give a global coordinate. Absolute embeddings hard-stop at `pos < max_len`; beyond that you interpolate or error. RoPE writes position into angles, so a model trained to 4k can sometimes reach a bit further, but extreme jumps (for example ×8) still collapse and any extra scaling trick needs its own eval. Ablate with a task “swap two instructions, the output must follow,” not language-modeling loss alone.

**Follow-ups:** If the causal mask already breaks permutation equivariance, why most LLMs still want RoPE; on “copy the 17th number in context,” who is stabler, relative or absolute; when length extrapolation fails, do you look at attention-distance histograms first or at perplexity.

**Extended questions:**
- Train 4k, infer 32k: which failure shows up first under absolute-table interpolation vs RoPE extrapolation?
- If you raise or lower RoPE base frequencies, who flinches first—short-sentence syntax or long-document retrieval?
- How does dropping position encodings differ for a bidirectional encoder vs a decoder-only stack?

**Reasoning:** Ask what asymmetry remains without explicit positions, credit the causal mask’s directionality, then show it is not enough on tasks that need absolute indices—that is the engineering case for RoPE (relative offset, no table growth). Accept with swap / k-th item / long extrapolation cases.

## ARCH-027. A model trained at 4k is fed 16k and the absolute position table goes out of range. After rotating Q and K by position, what position relation is left in the dot product, and how far can you extrapolate before it becomes unstable?

**Answer:** A learned absolute table has L_max rows; an index past 4k has no row. RoPE never looks that table up: it rotates each head’s Q and K in 2-D planes by angle m·θ_i (m is the position), so Q_m·K_n depends on the relative offset m−n and on content — there is no “row 16000.” Relative phase is reliable inside the trained span; a raw 2–4× stretch sometimes still computes. Farther out, high-frequency planes spin too fast and distant scores flatten, so you usually interpolate or retune the base frequency and run some long-context training. The rotation formula alone is not an extrapolation license.

**Deep dive:** On paired dimensions the rotations satisfy R_m⊤R_n = R_{n−m}, hence q⊤R_m⊤R_n k = q⊤R_{n−m}k and the absolute index cancels. Frequencies are often θ_i = 10000^{−2i/d} (a common base, illustrative): low-frequency planes turn slowly and carry long range; high-frequency planes turn quickly and carry adjacency. Absolute tables fail by out-of-range indexing or by reusing the last row on longer positions — both leave the training distribution. RoPE fails differently: beyond the trained offset, distances that should be distinct wrap in the fast planes and attention looks almost uniform. Position interpolation, a larger effective base, or piecewise scaling pull 16k phases back into a 4k-seen range, then you continue training on long documents. Judge the radius by whether long-context retrieval or continuation still aligns, not by whether the formula still returns a number.

**Follow-ups:** If you instead add an absolute vector onto the embedding, which step breaks first under length extrapolation? ALiBi encodes distance with a linear bias — compared with RoPE, which is calmer at extreme length, and which is more sensitive to exact offsets? When applying YaRN/NTK-style scaling, which end of the spectrum do you move for low versus high frequencies?

**Extended questions:**
- Write the 2-D case of Q_m·K_n so that only m−n remains, and say why d_head must come in pairs.
- Without changing weights, only RoPE frequencies, you attach a 4k model to 16k. Which probes (copy nearby, copy far, needle retrieval) do you run first to see if it collapsed?
- After inserting a span, must later tokens’ phases be recomputed as a block, and what happens to the KV cache?

**Reasoning:** The goal is to still score attention at 16k; the constraint is no unseen absolute index. Compare table lookup with rotating phase, use R_m⊤R_n=R_{n−m} to show the dot product keeps only the relative offset, then use fast versus slow frequencies to estimate the risk of a raw 4× stretch. Separate “the formula runs” from “phase is still in-distribution,” and only then decide on scaling plus continued training.

## ARCH-028. An edge device must stream a 32k-context transcript and almost cannot afford memory that grows linearly with length. Why would you seriously consider a linear recurrent layer instead of standard self-attention? What do you give up at training time?

**Answer:** Standard self-attention lets each new position meet every past position in one hop, but K/V cache memory and stepwise attention read bandwidth both grow with n; a 32k stream often hits memory first. A linear recurrent layer (including state-space forms) updates a fixed-size hidden state each step, so inference memory is roughly O(1), which matches “emit while listening, do not store a full KV.” The cost is stronger sequential dependence during training and long-range signals that must squeeze through a fixed-width state instead of jumping in one hop.

**Deep dive:** RNN-style units unroll as h_t = f(h_{t−1}, x_t); information walks one step at a time, early gradients vanish, and gates in LSTM/GRU help but still block full time-parallel training. Transformers train the whole span in parallel—that, not a theoretical monopoly on sequence modeling, is why they absorbed large corpora. Linear recurrence / state space makes f a linear scan over the input, so a prefix scan can restore training parallelism while inference keeps a constant state. Hybrid blocks (some attention, some linear) are common: local or sparse attention restores precise short-range alignment, linear layers carry the long-context memory bill. For offline, batched training with spare memory, full attention is still simpler and the tooling is more mature.

**Follow-ups:** Why does a recurrent state not need a separate position encoding, while self-attention usually does? At 32k, what kind of information does a fixed-width state drop first? How do you keep a training-time prefix scan aligned with step-by-step state updates at inference? If you must keep a few attention layers on the device, do you put them shallow or deep?

**Extended questions:**
- For a 32k input, sketch how memory grows for a full KV cache versus a constant-size state, and name the constants still hiding in the O(1) (layers, heads, state width).
- Autoregressive generation is serial even inside a Transformer. Is that the same serial story as RNN training?
- Which product constraints (battery, max session length, permission to drop early audio) would send you back to sliding-window attention instead of linear recurrence?

**Reasoning:** The goal is streaming 32k; the constraint is memory that almost does not grow with n. KV growth under standard attention hits that constraint directly. A fixed-state recurrent layer meets the memory budget and turns long-range interaction into “can it fit in the state.” Training parallelism is the second constraint: only a linear scan that can be re-parallelized at train time is a serious choice in a modern stack.

## ARCH-029. Your decode loop reruns the entire prompt every step — which tensors should be cached, and by roughly what factor does fixing it cut attention compute?

**Answer:** Prefill consumes the full prompt once at shape `[B, S, D]`, writes each layer’s K and V for all positions into cache at about `[B, H_kv, S, Dh]`. Each later decode step feeds only the new token, builds Q with `q_len=1`, attends to cached K/V, and appends this step’s k,v; the FFN also runs at that single position. If every step instead runs full-sequence self-attention at length `S+t`, score compute degrades from “one query × current length” to “current length².” For an illustrative ~2k prompt plus 128 new tokens, the score term alone drops by about two to three orders of magnitude after the fix (roughly 2000×, linear in current length). The FFN also falls from O(S) per step to O(1).

**Deep dive:** Inside a layer, Q/K/V are typically split to `[B, H, q_len, Dh]`. Correct decode has `q_len=1`, `k_len=S+t`, scores `[B, H, 1, S+t]`. The buggy loop is `q_len=k_len=S+t` every step. Magnitudes: S=2048, T=128; the bug costs ~(2048+i)² per step, ~10⁸ index-pairs over 128 steps; the fix costs ~(2048+i) per step, ~10⁵ total; the ratio is about the average sequence length (around two thousand). Projections are wasted the same way: the bug QKV-projects S tokens per step, the fix projects one. A training forward looks like prefill: every position emits logits `[B, S, V]` and a one-token-shifted cross-entropy—do not draw the training graph and the decode graph as the same picture. A common modern block is RMSNorm → causal attention → residual → RMSNorm → SwiGLU FFN → residual, then a final norm and LM head, sampling only the last position.

**Follow-ups:** Under GQA, do you store cache at `H_kv` or `H`, and how are K/V broadcast to query heads; when stretching 2k→8k, does prefill’s quadratic term or decode’s read bandwidth blow up first; how a minimal implementation checks that every layer’s in/out stays `[B, seq, D]`.

**Extended questions:**
- If you swap Pre-Norm for Post-Norm, where do the forward dataflow and deep training stability diverge?
- Why cache K and V but not the attention output—which step still needs the current Q?
- When the prompt is unchanged and the user only appends one sentence, which layers’ caches can grow incrementally, and which must be invalidated?

**Reasoning:** Write down that each step’s new information is one token, so you only append K/V and must not rebuild Q over the full sequence; then sum O(n²) vs O(n) over 2k+128 to get a factor of about n. Accept by comparing per-token logits with the cache on and off.

## ARCH-030. A user message triggers a tool call: from the gateway to the streamed final answer, which steps cannot be skipped, and which two waits usually explode latency?

**Answer:** You generally cannot skip: auth and quota, assembling system instructions / history / tool schema into one request, input safety, routing to a concrete model, tokenizing with that model’s tokenizer, prefill, decoding with streamed tokens, parsing the tool call, executing it in a sandbox, appending the result and inferring again, then output filtering plus audit and billing. Time-to-first-token (TTFT) usually dies in the queue or in prefill of a huge history. The tool round-trip usually dies on the external API wait, or on a second prefill of the now-longer context. The loop is “model selects a tool → platform runs it → model reads the result → continues writing,” not a single forward pass.

**Deep dive:** Prefill runs attention over the whole prompt in parallel and writes KV; cost grows roughly quadratically with prompt length and is often compute-bound. Decode admits one new token per step and rereads KV, so it is often memory-bandwidth-bound. Streaming can push tokens after the first decode step, so TTFT ≈ queue + tokenize + prefill + first decode—do not confuse it with full generation time. Tool calls also need JSON/schema checks, timeouts, retries, and permissions; failures must be fed back to the model or degraded, not hung. In production, one user send may cross a gateway, a policy service, the inference engine, and a tool worker—about 1–4 extra hops. If history is concatenated raw every turn with no truncation or summary, prefill grows linearly in turns and attention gets quadratically more expensive.

**Follow-ups:** When a tool result is huge, how much do second-prefill and billing differ if you summarize vs stuffing the raw dump; should the output filter interrupt a stream mid-flight or wait for the full text, and what UX each choice hits; how to split TTFT in a trace into queue, prefill, first token, and tool RTT.

**Extended questions:**
- When the same user sends two messages in a row, under what conditions can the KV cache be reused, and when must it be dropped?
- How much context does the tool schema eat in the system prompt, and how do you hide tools the caller is not allowed to see?
- If the model emits a malformed tool call, do you retry, attempt a repair, or fail closed—and why?

**Reasoning:** Draw one user-visible turn as a state machine with a tool loop and mark the synchronous waits. Spend latency work only on the longest waits (queue / prefill / external RTT), not on micro-optimizing the sampling loop. Verify with span traces and timeout budgets, not an end-to-end average alone.

## ARCH-031. You only have a 32-query-head MHA checkpoint and need 8 shared KV groups. After mean-pooling K/V inside each group, can you serve it as GQA immediately? How much continued training restores quality, versus collapsing all the way to a single KV head — which tasks drop first, and where does tensor-parallel head sharding get stuck?

**Answer:** Mean-pooling the 32 KV heads in groups of 4 (or a single 1×1 mix) yields a legal 8-head K/V shape, but the query and output projections were trained against 32 independent key spaces. q_h·k_h becomes q_h·k_{group(h)} at once; softmax and the weighted V no longer match. The model runs, but it is not numerically equivalent. You need a continued-training stage (often freeze most layers, use a smaller learning rate on Q/O and the new KV) so queries re-align to the shared keys. Shipping the converted weights with zero extra training jumps short-text next-token loss and breaks long-range copy first. Eight groups usually keep coreference and needle-style retrieval better than one group (MQA). MQA saves more bandwidth, but a single KV head does not divide evenly across 8-way head-parallel tensor parallel — you have to replicate or reshard the hidden dim, and the communication pattern changes.

**Deep dive:** Shape-wise W_K and W_V shrink from `[D, 32·d_h]` to `[D, 8·d_h]`: view as `[D, 8, 4, d_h]` and average the size-4 axis. At inference the KV index is `h_q // 4`; the kernel broadcasts or gathers by group and does not change query-head width. Continued training has to restore the query–shared-key pairing, not relearn a language-modeling prior. Keep the original context length at first, mix the original pretrain/instruction data, and use a few thousand to a few tens of thousands of steps as an order-of-magnitude range, stopping on validation loss — not by copying a release recipe. The quality ladder is roughly full MHA ≥ grouped ≫ single KV head: multiple heads exist to capture different alignments in parallel; eight key spaces keep some specialization, one key space makes every query compete, so rare-span copy, multi-entity coreference, and long retrieval drop first. Head-sharded tensor parallel divides 32 KV heads across many ranks; 8 KV heads still map one-per-rank at TP=8, but going higher or down to 1 head forces K/V replication plus all-gather, or a switch to sequence/hidden sharding. “The shapes load” is not “the behavior equals a model trained as GQA.”

**Follow-ups:** How do mean-pool, keep-the-first-head, and a learned 4→1 mix differ in how many continued-training steps you need; with zero continued training, what breaks first — short-text cross-entropy or needle retrieval; if serving already shards heads at TP=8, why you still may refuse MQA even when bandwidth is tempting.

**Extended questions:**
- Write the reshape+mean of W_K from `[D, 32·d_h]` to `[D, 8·d_h]`, and the map from query head h to a KV head.
- During continued training, is freezing KV and training only Q and W_O safer for the already-learned value space than taking small steps on all four?
- If the target parallel degree is 8, sketch whether K/V are sharded or replicated for GQA-8 versus MQA, and whether attention is preceded by an all-gather.

**Reasoning:** The goal is a smaller KV without training from scratch; the constraint is an MHA checkpoint and head-sharded tensor parallel at serve time. Mean-pooling only fixes shapes; the Q–K pairing is a trained correspondence and needs continued training. Then compare 8 groups versus 1 group by how many independent key spaces remain, which tells you which alignments break. Finally ask whether H_kv divides the parallel degree before you collapse all the way to MQA. Validate on needle retrieval and coreference before versus after the continued-training run, and on whether each rank owns an integer number of KV heads.

## ARCH-032. Streaming decode keeps only the last 4k KV; once the window slides past the first tokens, perplexity spikes. Why does permanently pinning those few positions stabilize it?

**Answer:** Softmax forces each query’s weights to sum to 1. During pretraining the model learns to dump leftover mass on the first few tokens, which the causal mask makes visible to every later position — they become an attention reservoir. If you keep only the recent window, the ring evicts that reservoir, mass has nowhere legal to go, the distribution collapses, and perplexity jumps. Permanently keeping a few sink KVs plus the last W restores numerical stability. Evicted middle spans are still gone; this does not lengthen usable context.

**Deep dive:** The start of the sequence becomes a sink because BOS / the first tokens are visible to every later position from the first training step, so the model uses them as default slots. A streaming cache therefore splits in two: a fixed prefix (for example 4 sinks — an illustrative count) plus a sliding segment of W, dropping the middle. Another design adds a learnable sink logit in the softmax denominator so weights may sum to less than 1, and you may not even store those tokens. The boundary is sharp: sinks fix “is the distribution well-defined,” not “are facts outside the window still there.” Attention heatmaps normally show dark early columns; after sink eviction the heat wanders and next-token entropy rises. Do not read “can generate forever” as “remembers the whole conversation.”

**Follow-ups:** Why is the sequence start a more natural sink than some position in the middle of the window? What do learnable sink logits versus pinned first tokens cost in KV size and implementation? If sinks and the recent window are not contiguous in position id, do RoPE phases need remapping?

**Extended questions:**
- If you keep only the recent window and drop BOS on purpose, which failure shows up first on the generation curve — loops, garbage, or a sudden topic break?
- As you grow sinks from 1 to a few dozen, how do you trade stability against wasted attention mass?
- How would you use per-layer attention maps to show that a head depends on the sink rather than on recent semantic tokens?

**Reasoning:** The constraint is softmax normalization: mass must land somewhere. Explain why training puts the default slot at the start, compare “slot evicted” versus “slot pinned” cache layouts, and keep “generation does not blow up” separate from “middle content is still there.” Validate on a length–perplexity curve that kinks when BOS is evicted, not merely on whether tokens keep coming.

## ARCH-033. After turning on FlashAttention, forward activations drop by about half but the backward step gets slower and the peak memory comes back — which matrix does the tiled kernel recompute in the backward pass, and at what lengths does that recompute lose?

**Answer:** Tiled attention deliberately does not keep the n×n score matrix S or the softmax weights P. The forward pass stores Q, K, V, the output O, and per-row max and sum-exp (or an equivalent logsumexp). The backward pass needs P for dV = PᵀdO and for the softmax Jacobian, so each SRAM tile must rebuild S_ij from Q and K, restore P_ij from the saved row statistics, and only then accumulate into dQ/dK/dV. You drop O(n²) activations and buy roughly another attention-sized GEMM. When the sequence is only a few hundred tokens and n×n already fits on-chip cache, tile launch plus recompute can be slower than materialize-then-backward, and the peak can rebound because dO, O, and the recompute buffers are live together.

**Deep dive:** A standard identity for attention backward is dP_ij = dO_i·V_j, and the row reduction D_i = Σ_j P_ij dP_ij equals dO_i·O_i, so dS_ij = P_ij((dO_i·V_j) − (dO_i·O_i)), then dQ = dS K, dK = dSᵀ Q, dV = Pᵀ dO. Without P those formulas cannot be written, so the fused kernel uses the same (B_r, B_c) tiles as the forward pass, replays S_ij = Q_i K_jᵀ on-chip, and sets P_ij = exp(S_ij − m_i)/ℓ_i. Causal masks, padding, and dropout must follow the same in-tile rules as the forward pass; dropout also has to save or replay the RNG, or P will not match. Numerically this differs from materialize-then-backward only by floating-point associativity (ulp-level), and the arithmetic remains Θ(n²d). The losing regime is concrete: for example n=256, head_dim=64, FP16, one head’s S is only about 128 KiB and fits in L2, so recompute and indirect addressing cost more than the HBM you save. Decode with q_len=1 never had a fat activation and wants a decode kernel, not the training tiled forward/backward. When head_dim is so large that one SRAM tile holds only one or two query rows, occupancy drops, recompute count rises, and wall time looks bad. If an outer activation-checkpoint already recomputes the whole attention block, letting the kernel recompute P as well is double recompute — keep only one layer.

**Follow-ups:** Why the backward pass must keep both O and the row statistics, not just Q, K, V; how a causal mask written in the tile loop versus on a materialized S silently misaligns if one tile is missed; if selective checkpointing already wraps the layer, should the attention kernel still recompute P itself.

**Extended questions:**
- Sketch the tensors live in SRAM for one backward tile: Q_i, K_j, V_j, O_i, dO_i, and the dQ/dK/dV accumulators, and mark which must be written back to HBM.
- For the same batch and head count, is n=512 or n=8192 more likely to lose to a naive “materialize S” path, and is the bottleneck launch overhead or n² activations?
- If dropout attention discarded the mask bitmap in the forward pass, how do you guarantee the same positions are zeroed during backward recompute, and is the cost paid in memory or in RNG replay?

**Reasoning:** The goal is to avoid materializing n×n activations in the forward pass while still getting dQ/dK/dV that match the softmax Jacobian. The constraint is that both dS and dV depend on P explicitly, so you keep only the row statistics and O that can restore P, and recompute S/P inside tiles. Then ask whether the n² tensor would have fit anyway: at short n or q_len=1 the traffic you save is near zero and only tiling overhead remains. Check that the backward peak no longer holds an [n,n] workspace, and where the short- versus long-sequence wall-time curves cross.

## ARCH-034. If you turn on FlashAttention, does dense attention's arithmetic cost become linear in sequence length?
**Answer:** No. It uses tiling and online softmax to avoid materializing the full attention matrix, reducing memory traffic and intermediate storage. The arithmetic work of standard dense attention still grows approximately quadratically with sequence length.
**Deep dive:** Distinguish peak memory, HBM traffic, arithmetic complexity, and measured runtime.
**Follow-ups:** Why do memory and time not necessarily scale in lockstep when length doubles? Intermediate storage, arithmetic work, and memory access are different resources, and a given implementation also has fixed overhead and changing hardware utilization.
**Extended questions:**
- When comparing ordinary attention with FlashAttention, how do you keep the mask, precision, and input shapes the same?
- Why does "not materializing the full attention matrix" not mean "not computing the relationships among all visible token pairs"?
**Reasoning:** First identify the bottleneck resource, then decide what I/O optimizations can and cannot solve.

## ARCH-035. When both activate about 50B parameters, why is decode latency for a 400B-total sparse model often worse than a 50B dense model?

**Answer:** A decode step is usually memory-bandwidth bound: kernels must read the weights and KV used this step. A 50B dense model reads about 50B contiguous parameters. A MoE with, for example, 400B total and ~50B active has similar paper FLOPs but still gathers chosen experts from scattered addresses and pays cross-device all-to-all. At small batch, communication dominates and devices holding idle experts wait on a sync, so wall-clock latency often exceeds a 50B dense model with mature kernels and no router.

**Deep dive:** Dense: two or three large GEMMs per layer, regular shapes, high utilization, latency that scales smoothly with batch. MoE: routing is discrete, different tokens in the same step take different experts, and one large kernel splits into several small ones. Holding 400B weights forces expert parallelism or offload—the first adds communication, the second adds host-bus round trips. Attention is still dense on both sides, so KV cache can be the same size; sparsity does not automatically shrink cache. When it wins: large-batch training or prefill is compute-bound, and sparsity can buy more capacity at similar FLOPs. When it loses: online decode, tiny batch, tight latency SLAs—dense is more predictable. If decode batch is large, expert locality is good, and the interconnect is fat, a MoE can match or beat same-active dense. That is a condition, not the default. “Sparse” does not mean “fewer weight reads, therefore faster.”

**Follow-ups:** How does MoE versus dense look in prefill compared with decode? After experts are offloaded to CPU, what does latency look like on a cold-expert hit? At matched quality, which metrics decide 50B dense versus a 400B-class MoE?

**Extended questions:**
- Sketch tokens/s versus decode batch from 1 to 64 and mark where MoE and dense cross.
- If sparsity comes from weight pruning rather than expert routing, do you still pay a communication tax at decode?
- Why does a multi-tenant mix of lengths and domains worsen MoE load imbalance?

**Reasoning:** The goal is low decode latency. The constraints are bandwidth, communication, and kernel efficiency—not paper FLOPs. Compare “read 50B contiguous weights” with “route + gather experts + sync.” Check with batch-1 time per token and a communication timeline.

## ARCH-036. With sliding-window attention at W=4096 on a ~20k-token contract, how far can layer 4 versus layer 32 still “reach,” and how much KV can you drop?

**Answer:** Sliding-window attention lets position i attend only to [i−W+1, i], so one layer is O(n·W) rather than O(n²) and the KV cache is a ring of the last W slots. Information can hop across layers: layer ℓ has a theoretical receptive field of about ℓ·W, so for example W=4096 gives ~16k tokens at layer 4 and ~131k at layer 32 — a 20k-token contract is “on paper” inside the deep field. That hop is a stack of weighted mixes, not a copy of the distant clause, so exact retrieval of a disclaimer still often fails. KV storage falls from n to W; at n=20k and W=4096 you keep roughly one fifth of a full cache.

**Deep dive:** Each layer keeps a K/V ring of length W: the new token writes at `head % W` and overwrites the expired slot, so you never shift the whole buffer. Attention FLOPs scale like n·W·d instead of n²·d. Memory is about 2 × layers × KV heads × head_dim × sequence × bytes — for example 32 layers, 32 heads, head_dim=128, FP16, a 20k full-attention cache is on the order of several GB and shrinks by about W/n under the window. The ℓ·W field only guarantees a dependency path; softmax in the middle layers smears a far signal, so needle-style facts (numbers, carve-outs) die outside the window. In practice people alternate window layers with a few global layers, or pin the first few sink tokens: global layers carry titles/tables of contents, window layers carry local wording. Do not treat theoretical field size as an effective retrieval radius.

**Follow-ups:** How do sliding windows differ from block-sparse and linear attention in visibility and KV layout? Why is stacking more window layers not enough, so you still insert global layers? If the window slides and you do not keep sinks, how does the attention distribution break? As W goes from 1k to 8k, how do quality, memory, and decode latency each move?

**Extended questions:**
- Given depth L, window W, and token distance Δ, how do you tell “theoretically reachable” from “retrieval will fail”?
- With a ring KV plus attention sinks, which cache spans are pinned and which are overwritten?
- If the job is to check two clauses for contradiction, how should the window share work with retrieval or global layers instead of only raising W?

**Reasoning:** The goal is KV memory; the constraint is that a distant clause must still be citable. From “each layer sees only W” you get the complexity drop and cache n→W; stacking gives field ℓ·W, which you compare to 20k versus 16k/131k. Then separate mix-from-copy so theoretical radius ≠ usable retrieval, and estimate savings as W/n. If acceptance is verbatim match, do not stop at the field-size number.

## ARCH-037. You need to send a product photo plus “what kind of sole is this?” into a decoder-only chat model. Do you concatenate patch tokens into the same self-attention stream or inject them with cross-attention, and how do the two paths differ for KV cache and localization?

**Answer:** Both work; cache and interaction differ. Concatenation: a vision encoder or linear map turns patches into visual tokens that share causal self-attention with text. Simple to implement, but every visual token occupies KV, so prefill and cache grow linearly with resolution. Cross-attention: language queries read image K/V; the image side is computed once and reused every decode step and does not consume the text sequence’s length quota. Alignment is heavier, and pointing at the sole depends on resolution and how dense that cross-attention is.

**Deep dive:** A vision Transformer tiles the image into regular patches (for example 16×16 pixels), adds position encodings, and treats them as a sequence; a chat model still needs a projection or compressor into the language hidden size. Early fusion lets text tokens see every patch, which helps “what material is this region,” but hundreds to thousands of visual tokens eat the context window. Cross-attention treats the image as a second source sequence; the score matrix is [text length, vision length] and source K/V can be cached. Either way the model learns patch–text co-occurrence, not human seeing; tiny OCR, fine materials, and unusual lighting still fail often. Evaluate with questions that point at a region, not “is there a shoe?”

**Follow-ups:** When you raise input resolution, how does KV growth compare for concat vs cross-attention? What spatial detail do you lose by compressing to a few dozen visual tokens? On text-only turns, do you still keep empty visual placeholders?

**Extended questions:**
- Estimate how many visual tokens you get at side length about 336 with patch size 14, and what fraction of a 4K window that is.
- When the user says “that bit at the bottom left,” how does each fusion path get spatial coordinates into the model?
- How should visual tokens share work with a tool that crops a higher-resolution patch?

**Reasoning:** Window and KV budget decide how many visual tokens you can afford; whether you need fine localization decides whether you raise resolution or crop again. Concat is simple and spends window; cross-attention saves sequence length and costs engineering. Choose with localization items plus time-to-first-token and KV occupancy, not with an abstract “which understands images better.”

## ARCH-038. Midway through training an 8-expert top-2 MoE, one expert eats about 60% of tokens and the rest starve. What do the auxiliary load-balancing loss, the capacity factor, and token dropping each do? What side effects hit if you crank the aux-loss coefficient or raise the capacity factor to 2?

**Answer:** The aux loss penalizes variance in expert use and pushes routing away from “whoever is already strong gets stronger.” Capacity factor C caps each expert at `C · (kN/E)` tokens this step; overflow is dropped or spilled. A drop means excess tokens **skip that expert FFN** and ride the residual—quality holes, not just slower steps. Too large a coefficient makes routing nearly uniform, experts stop specializing, LM loss rises, and you have a noisier dense FFN. C=2 cuts drops (though a hot expert taking 0.6N still overflows a 0.5N cap by about 0.1N) but fattens expert buffers, all-to-all volume, and kernels, and can **hide** collapse behind “everyone fits” instead of fixing the router.

**Deep dive:** Collapse is positive feedback: an expert is slightly better → more tokens pick it → more gradient → even more preferred. With 8 experts and top-2, a uniform share is about 25% per expert (2/8); 60% on one expert means the others barely learn. A common aux term is `E · Σ_i f_i P_i` (f_i = fraction of tokens sent to expert i this step, P_i = mean gate probability on i), scaled by λ_aux and added to the main loss—it does not replace cross-entropy; it only gives the router a uniformity prior. λ_aux too small: collapse continues; too large: f is flattened, expert gradients homogenize, and the “code specialist” stops specializing on the val set. Capacity: N tokens, E=8, k=2, C=1 → about `2N/8 = N/4` slots per expert; C=1.25 leaves 25% slack for jitter and is a usual starting point (illustrative, tune on your drop rate). Overflow either drops (hidden state skips that FFN; only attention and the residual remain) or hits a shared/backup expert. Dropped tokens are often the tail that still routed to the hot expert: code, lower-resource languages, rare entities—so mean loss can look fine while slices are already broken. C=2 doubles slots to `2·2N/8 = N/2` per expert; a hot expert receiving about 0.6N tokens still drops about 0.1N (at C=1 the cap is N/4 and it drops about 0.35N), so drops shrink but do not vanish, while expert-side activations and communication grow with the cap, steps slow, memory rises; if the router still prefers 60%, you only made the hot expert more comfortable monopolizing, and the histogram will not flatten by itself. Alternatives to an aux loss: a **learned bias** on routing logits, raised or lowered from recent load, so the LM objective is not dragged by λ_aux; or expert-choice routing (each expert picks its top tokens up to capacity), which is a hard cap by construction. Monitor per-expert token-share histograms, drop rate, and unused-expert count; alert on illustrative lines such as “max share > 40%” or “drop > 2%.” Do not fold this into “why decode is slower than a same-activation dense model”—that is communication and idle devices, not train-time collapse.

**Follow-ups:** After raising λ_aux, shares flatten but the code slice drops—specialization smeared, or capacity still dropping code tokens; under expert-choice, can a hot expert systematically omit one language; with bias-only balancing, what oscillation appears if that learning rate is too large.

**Extended questions:**
- Write per-expert slots at C=1 and C=2, and how a 60% share drops differently in each case.
- How does a share table by language and by code vs natural language prove drops are not random noise?
- If the aux loss hits only the router and does not flow into expert FFNs, how does collapse-repair speed compare with weighting the whole net?

**Reasoning:** All eight experts should learn; one expert should not eat ~60%. Discrete routing self-reinforces, and capacity/drop hide damage in tail slices. Aux changes the routing distribution, C changes slots, drop changes which tokens never enter an FFN. Accept on the histogram and slices, not on mean loss or drop hitting zero alone.

## ARCH-039. Moving a MoE serving window from 8K to the 100K class, does full attention blow compute or KV first? How does hybrid compression across layers help?

**Answer:** Prefill full-attention FLOPs grow with length squared: 8K → 100K is about (100/8)² ≈ 156× attention compute. KV cache grows linearly, about 12.5×. At a few thousand tokens you often feel KV crowding out concurrency first; at 100K, prefill wall time and KV blow together. MoE sparsifies FFN activation, not those two terms. Hybrid layers help: some layers use windowed or block-retrieved sparse attention (fewer KV entries and dots), some run compressed dense global mixing, and you keep a sink at the start plus a recent window so long-range precision is not deleted entirely.

**Deep dive:** Standard multi-head / grouped attention stores one K, V per token per layer and dots against all history. Using 40 layers, 8 KV heads, d_h = 128, BF16 as an illustration: ~160 KiB/token, ~16 GiB per 100K sequence—unrealistic once you multiply by concurrency. Prefill attention scales like L·n_q·n²·d_h; a 12.5× longer n multiplies the quadratic term by ~156×, while FFNs only grow 12.5×, so attention dominates again. Architecture knobs (usually trained in): (1) sliding window—keep W KV slots, compute O(nW); (2) block-sparse or compressed indexes—fold every m tokens into a retrievable entry, score cheaply, attend only to top-k blocks; (3) latent KV—cache a low-d vector and expand when used; (4) alternate layer types so not every layer pays full n². Edge cases: unselected tokens vanish, so “find the sentence at 80K” degrades; stacking layers only expands receptive field indirectly. MoE routing picks FFNs per token and is orthogonal to attention compression.

**Follow-ups:** Why can’t FFN expert sparsity save KV? After 40 sliding-window layers, what is the theoretical receptive field, and why is actual retrieval still weak? Do latent KV and grouped attention shrink the same dimension?

**Extended questions:**
- If even layers stay full attention and odd layers are windowed, how do you roughly trade KV against long-range accuracy?
- If a 100K prefill must finish in 10 seconds, do you cut the n² term or the expert FFN?
- How would you use a precise-lookup set and a global-summary set to check that sparse layers were not cut too far?

**Reasoning:** Apply the 8K → 100K scale factor separately to O(n²) attention and O(n) KV/FFN to see what blows first. MoE only sparsifies FFNs, so attention structure has to change. Assign layer types to “keep global / keep local / keep sink,” then accept with lookup tasks and summary tasks as a pair.

## ARCH-040. On a multi-step calculation, a reasoning model spends an order of magnitude more latency writing intermediate steps than an ordinary instruction model. Which tasks deserve that test-time compute, and how do you cap the thinking budget?

**Answer:** Spend it where intermediate steps are checkable and a single error is expensive: multi-step calculation, code that must pass tests, multi-constraint planning. Those models are post-trained with verifiable rewards to emit inspectable long reasoning, then spend more tokens at inference for accuracy—test-time compute. Chitchat, closed-set classification, and facts already sitting in retrieved text should not take this path: they get slower and costlier and may wander. Cap with a max thinking-token count, a timeout, or an effort tier, and route easy items to an ordinary instruction model.

**Deep dive:** “Think step by step” in a prompt only changes the output format. A reasoning model puts think-then-answer into the training objective and learns to self-check and switch approaches from signals such as answer correctness or tests passing. The cost is output growing from tens of tokens to hundreds or thousands, so wait time tracks thinking length. Easy items may overthink; the written chain is generated text, not a guaranteed trace of internal computation, and showing it to users can mislead or leak. Log thinking tokens against correctness and plot accuracy versus cost to find diminishing returns. Bucket eval by difficulty so easy-item averages cannot hide the curve.

**Follow-ups:** How do failure modes differ between prompted step-by-step thinking and a model trained to reason? If thinking tokens are billed separately, how do you explain the wait to a user? When the budget is exhausted, do you cut thinking and answer anyway, or fail and retry?

**Extended questions:**
- What routing rule sends a support ticket to a reasoning model without also sending “where is my tracking number”?
- Why might a reasoning trace be shown to a reviewer but not to the end user?
- How do you tell that adding more thinking tokens has entered diminishing returns?

**Reasoning:** Latency and unit cost are the constraints; hard-item accuracy is the goal. Ask whether correctness is automatically checkable and whether failure is expensive; only then buy test-time compute. Routing plus a hard budget stops every request from thinking deeply. Accept with bucketed accuracy and that class’s share of total cost.

## ARCH-041. A function is missing its middle, and both sides are already written. Why might iteratively unmasking tokens be less awkward than left-to-right continuation? What do you do if the length estimate is wrong?

**Answer:** Left-to-right generation appends at the end. Filling a hole usually means dropping the suffix and rewriting, or training a special prefix-suffix-middle format. Masked diffusion treats each output site as a slot that can be denoised in parallel: known tokens stay, unknown ones start as masks, each step predicts every remaining mask, keeps high-confidence tokens, and continues on the rest. Left and right context condition the same sequence; the suffix does not have to be destroyed first.

**Deep dive:** The forward process gradually replaces discrete tokens with masks (or moves them into an absorbing state). The reverse model learns “given the currently visible sequence, what are the masked sites.” Inference step count T is its own knob: small T is fast and coarse, large T refines—unlike autoregression, where steps equal output length. The cost is that you must pick or estimate a length L and draw L slots; too short truncates, too long fills holes or end markers. In practice you estimate L with a heuristic or a small model, or score several lengths in parallel. A step-by-step KV cache does not transfer cleanly, because each step rewrites the whole span rather than one new position. On long-range coherence and multi-step reasoning these models still trail a mature autoregressive stack. One-shot masked fill-in is a single step, not an iterative full-span loop, and should not be conflated with this denoising cycle.

**Follow-ups:** How do you plot a step–quality curve and pick T under a latency budget? Why leave low-confidence sites for later unmasking? Can length be a variable absorbing process instead of a fixed L? How do you turn indentation and bracket balance into hard constraints during denoising?

**Extended questions:**
- Compare prefix-suffix-middle autoregressive infill with masked-diffusion infill: where do implementation complexity and cache utilization differ?
- If the user later edits only three middle lines, can a diffusion model denoise just those lines? What would an autoregressive model have to do to match that?
- If training predicts all masked sites independently versus jointly, what happens to repeated tokens and global consistency?

**Reasoning:** The known set is context on both sides; the unknown set is the middle span. A process that can unmask an arbitrary subset matches that partition; strict left-to-right treats an already-written suffix as unknown. Slot length is an extra discrete degree of freedom and must be estimated or searched on its own.

## ARCH-042. A user drops in a ~2M-token repository and one security-audit question; the model window is 128k. Why have the model write probing code that reads files on demand, instead of chunking first and retrieving?

**Answer:** Chunk-then-retrieve assumes you already know which fragments the audit trail will land in. Multi-hop questions such as “who uses this key, then follow the data flow” break embedding recall. A recursive setup leaves the repo in the environment (tree, read-only file API). The main model gets a short instruction and a few primitives: list a directory, read a span, spawn a child call. It decides what to cut and what to ask each slice, then reduces child results; children can cut again.

**Deep dive:** You are dodging three things at once: a hard window cap, ignored middle spans in very long context, and the cost of stuffing the whole repo into the prompt. This is a cousin of ordinary tool use—the model chooses an action, the environment runs it—except the raw repo does not enter attention until a slice is “seen.” Unlike retrieval, the exploration policy is chosen at generation time, not at index time. The cost is tens of model calls per user question, higher latency and spend; child errors roll up; probing code must run in a read-only, no-network sandbox with timeouts and a call cap. Single-file questions far under the window are not worth this—just put them in context. Coverage is a first-class output: unread directories must be declared; the system must not pretend the audit finished.

**Follow-ups:** How do you cap recursion depth and total token budget so the bill cannot explode? If a child returns an obvious contradiction, what lets the parent notice? If the repo contains key files, how do you isolate the sandbox and the prompt? How is this different from a map-reduce summary tree followed by one final answer?

**Extended questions:**
- Design hard limits: max child calls, max characters read per level, wall-clock time; on overflow, how do you degrade to “report only what was seen, plus coverage”?
- On “compare two protocol implementations across thirty files,” what does on-demand probing miss versus a prebuilt call graph?
- How do you log each child’s inputs and outputs so a missed path can be reconstructed later?

**Reasoning:** The constraint is that two million tokens cannot enter attention at once; the goal is to spend reading budget according to the question. The minimal mechanism keeps the control plane in the prompt, the data plane in the environment, and turns reading into on-demand I/O via recursive child calls. Without a coverage output, the system systematically under-reports what it never saw.

## ARCH-043. Tickets must be routed into 20 fixed categories. When should you score a closed label set with a classifier instead of letting an LLM generate the class name, and how do you use calibrated probabilities to auto-handle versus hand off?

**Answer:** When the output must land in a closed set, latency must be stable, and you need a thresholdable confidence, score fixed labels with a classifier rather than letting a generator emit a class name: you do not get typos or extra prose, one forward pass is enough, and probabilities can be calibrated on their own. Keep the generator for writing a reply or open-ended reasoning. Auto-handle only when the calibrated top-class probability clears a threshold you set on a validation set and the class is not high-risk; otherwise hand off to a human or escalate to a generator.

**Deep dive:** Generated class names fail as aliases, extra punctuation, or occasional refusals, which forces a second parser; with sampling on, the same ticket can jitter into a neighbor class. A closed classification head softmaxes a fixed-width logit vector, so parse cost is zero, but it can still pick the wrong class—valid format is not a correct label. Calibration (for example temperature scaling, checked with a reliability diagram and calibration error) is what makes a threshold meaningful: if the model says 0.9 it is right about 90% of the time, you can write “above θ, close automatically.” Classifiers do not write rationales and cannot handle a class that did not exist in training; a new line of business needs a new label and a re-eval. A common layout is classifier for routing and guardrails, generator only when text must be written. Evaluate closed-set accuracy, calibration error, p95 latency, and the generative baseline’s parse-fail rate (usually not zero).

**Follow-ups:** Why does “emit JSON” still produce type failures while a closed classification head does not? What is dangerous about an uncalibrated 0.99? When a 21st class appears, what happens if you keep the old classifier?

**Extended questions:**
- Draw a reliability diagram on the validation set and show how you would choose the auto-close threshold.
- Which tasks should not use a closed classification head (must quote the source, must call tools in several steps, labels unknown in advance)?
- In a classifier-plus-generator cascade, how do you stop the two models from disagreeing on what “urgent” means?

**Reasoning:** Read the output contract: closed decision vs open text. Closed, thresholded, stable-latency work belongs on a scoring model; sentence writing belongs on a generator. Thresholds must come from calibrated probabilities, or automation has no honest coverage–risk trade-off. Accept with calibration error, wrongful auto-close rate, and latency.

## ARCH-044. Five million intent-classification calls per day are too expensive on a 70B. What size of small model should take the first hop, and which online signals should escalate a request?

**Answer:** Closed-set decisions—intent, slot fill, a first safety screen—can usually be taken first by a task-finetuned small model of a few hundred million to about a few billion parameters, because the label set is finite and you do not need open-ended generation. Compare quality, p95 latency, and cost per call on your own eval, not a general chat leaderboard. Write escalation as pre-agreed uncertainty: high classification entropy, failed slot validation, the user contradicting themselves, or a high-risk intent—then send the raw text to the large model. Do not escalate at random.

**Deep dive:** “Small” is not a legal threshold. In practice it often means a model that finishes in tens to a couple of hundred milliseconds on a single consumer accelerator or on-device chip, from a few hundred million to low-tens-of-billions of parameters; some teams still treat a 7B-class model as the small hop. Cleaner data, distillation, and longer training let them approach a large model on a narrow task; world knowledge, multi-step reasoning, and long-tail phrasing stay weak. The system is a cascade: high-confidence traffic returns from the small model, the rest escalates. On-device you also quantize, pick a runtime, and check tokenizer coverage for the task language. Eval must include tail intents and adversarial paraphrases so head classes cannot fake “good enough.” What share of traffic stays on the small model comes from your calibrated threshold curve, not a fixed percentage.

**Follow-ups:** How do you calibrate the small model’s probabilities before using them as an escalate threshold? Can distillation copy the teacher’s false refusals? When should you grow the small model instead of cascading forever?

**Extended questions:**
- Design “small model first, escalate on low confidence” routing and list four log fields you would persist.
- What can 4-bit on-device quantization do to classification calibration?
- How do you show a finetuned small model can replace the large model on most traffic, rather than overfitting the dev set?

**Reasoning:** The goal is closed-set coverage under latency and unit-cost caps. Confirm the task is truly closed and price a mistake. If so, a small model plus a threshold cascade is the default; open generation and heavy reasoning stay on the large model. Validate with task quality, latency, escalate rate, and how often escalation saves the request—not with parameter count.

## ARCH-045. The team lets an agent edit its own prompts and tool wrappers, using public-benchmark score as the overnight-loop signal. How do you make sure it is improving capability rather than the evaluator?

**Answer:** Self-improvement feedback is real capability only when the scoring rule is harder to rewrite than the system under test. The harness, gold labels, and a hidden holdout must live outside the agent’s filesystem and permissions: it may submit artifacts, not edit the scorer or read hidden items. Keep two tracks—a development set it can see and a holdout it cannot. Only a holdout rise counts as improvement.

**Deep dive:** Typical shapes include models training on their own synthetic data, self-play, prompt/tool edits checked by an executor, and another model used as a reward. The shared failures are score-hacking and mode collapse (synthetic text getting more homogeneous, entropy falling). Write isolation as mechanism: scorer read-only and hash-pinned; sandbox offline and unable to write the eval directory; every edit leaves a diff and a trace; stop for a human if score or tool-call count jumps past a threshold. A public-set spike with a flat or falling holdout is treated as teaching to the test. If generator and evaluator share weights or a writable prompt, the evaluator is contaminated—split models or at least freeze the eval side.

**Follow-ups:** How does this differ from automatic hyperparameter search (does the search space include the evaluator itself)? When should synthetic self-training watch diversity instead of loss alone? If the evaluator is also a model, how do you stop the pair from inflating each other’s scores? How large a score jump is a tripwire?

**Extended questions:**
- Split the evaluator for a code-optimization loop: which of correctness, runtime, and readability can be fully automatic, and which need human spot-checks?
- How do you detect mode collapse in a synthetic-data loop (repetition, embedding clumping, downstream drops)?
- List signals that must go to a human: holdout drop, attempts to read the eval directory, output-length collapse, abnormal tool-call counts.

**Reasoning:** The sign of the feedback is defined by the evaluator. Freeze “what better means” and put that definition out of reach of the thing being optimized, then allow self-edits. Any loop that can edit the evaluator or that only optimizes a visible proxy score is treated as hacking, not capability gain.

## ARCH-046. A 7B dense decoder is pretrained with next-token loss only. A colleague wants the Meta Multi-Token Prediction (2024) layout: a shared trunk plus n heads that predict tokens t+1 through t+n in one pass. How do you structure the forward and the loss so training stays teacher-forced, why does inference remain ordinary autoregressive decoding, how can the extra heads later draft for speculative decoding, what do n=2 and n=4 trade off, and how many bf16 GiB do n=4 independent d_model→V heads cost versus sharing one LM head with small adapters?

**Answer:** The trunk stays one causal forward on the gold prefix: hidden state h_t depends only on x_≤t. Head k (k=1..n) reads that same h_t and predicts x_{t+k}; k=1 is the ordinary next token. The loss is a weighted mean of the n cross-entropies, dropping any position whose target t+k falls off the sequence. Do not feed a head's own sample back into the trunk — that leaves teacher forcing. The factorization you ship uses only head 1: sample one token, append, forward again. The other heads are outside that chain; delete them and the decode loop is unchanged. They can draft later because one trunk forward already proposes tokens at offsets 1..n, which head 1 then verifies. During training the heads never see each other's samples, so a larger offset is rejected more often. n=2 adds one nearby target, with less gradient interference and less logit memory; n=4 supervises farther tokens and grows both the full-vocabulary activations and the tug on the trunk. As a memory comparison (not the shared-unembedding heads in Gloeckle et al., 2024), count independent d_model→V heads as n·d_model·V. At d_model=4096, V=32000, n=4 the four independent heads are 524,288,000 parameters, 1,048,576,000 bytes in bf16 = 0.9765625 GiB (1000 MiB; GiB = 2³⁰). A normal LM already has one head, so the true addition is three full matrices: 750 MiB = 0.732421875 GiB. Share that single LM head and give each extra head a rank-r=128 down/up adapter: 3·2·4096·128 = 3,145,728 new parameters, exactly 6 MiB in bf16, 1/125 of the three full heads.

**Deep dive:** Let the gold sequence be x[0:T], with h[t] computed from x[0:t] under the causal mask, and head k at position t targeting x[t+k] whenever t+k < T. When head 3 predicts x[t+3], the trunk has not seen x[t+1] or x[t+2]: those tokens sit later in the sequence as inputs to later positions and are masked here. The extra losses do not leak the future into h[t], and head 1 remains the standard conditional P(x_{t+1}|x_≤t). The tail loses targets: head k has T−k supervised positions. With n=4 the last four positions (indices T−4..T−1) have no head-4 label. Average each head over its own valid tokens, then combine with weights w_k, so the short tail is not reweighted by accident.

```python
# Shape check: h[t] predicts x[t+k]; row count must match x[k:].
T, n = 16, 4
for k in range(1, n + 1):
    n_rows = T - k                  # positions 0 .. T-k-1
    assert n_rows == len(range(k, T))
    assert (n_rows - 1) + k == T - 1  # last row predicts the last token
# Weighted mean of per-head token means. w[1] stays 1; later w[k] shrink.
```

Keep w[1] = 1 and shrink or anneal w_k for k>1. An unweighted sum lets the higher-entropy far tokens, whose gradients are noisier, pull the trunk into a hard auxiliary task. Head 1's held-out perplexity can rise while the sum of the n losses is still falling. Accept on head 1's held-out perplexity, with per-offset accuracy beside it. The sum alone records interference as a win.

Decode stays autoregressive because the shipped factorization is still Π_t P_{k=1}(x_t | x_<t). Heads 2..n are auxiliary; after training you can leave them unloaded. You still sample one token per step. Extra heads do not turn the serial depth into 1/n. Writing head k's sample straight into the context replaces the gold prefix used in training with the model's own draft, which is a different conditional. The split between a parallel training forward and serial decode is a separate question; this one only fixes the heads onto that same teacher-forced forward.

Drafting, as far as the pretraining layout can speak for it: once the verified prefix ends at t, one trunk forward produces h[t] and head k proposes the token at offset k. Those proposals are not commits. Head 1 then walks the proposal and accepts a prefix under the target distribution, truncating at the first rejection. The training conditional is P(x_{t+k}|x_≤t), not P(x_{t+k}|x_≤t and the drafts at t+1..t+k−1). The heads are independent of one another, so head 4 can have a finite training loss and still die quickly once the drafts are chained. How a verification tree is scheduled in the kernel, how acceptance is expected to fall with head index, and a one-layer net that autoregresses the next hidden state are serving designs. The pretraining point of Meta Multi-Token Prediction (2024) is that these offset heads have already been supervised on real future tokens, so the draft distribution does not have to be warmed up from a randomly initialized head.

Split n=2 versus n=4 into three ledgers. Signal: each position yields n real future tokens instead of one. Offset 2 shares features with next-token prediction; offset 4 is closer to a set of merely plausible continuations, so the label is noisier. Interference: the trunk gradient is the weighted sum of the head gradients. If w_k does not decay with k, the high-entropy far head raises held-out next-token loss. Capacity: with this paragraph’s own numbers, the three bills from largest to smallest are Adam state, logit activations, then the three extra bf16 full-head matrices. For microbatch B=2, T=4096, V=32000, bf16, the n=4 logit tensor is 4·2·4096·32000·2 = 2,097,152,000 bytes = 1.953125 GiB; n=2 is half of that, 0.9765625 GiB. The three extra full heads are 393,216,000×2 = 786,432,000 bytes = 0.732421875 GiB in bf16. If those three keep an fp32 master copy plus Adam m and v (12 bytes per parameter), the optimizer state is 393,216,000×12 = 4,718,592,000 bytes = 4.39453125 GiB. So 4.39453125 GiB (Adam) > 1.953125 GiB (n=4 logits) > 0.732421875 GiB (three bf16 matrices): the first wall is optimizer state, then activations; the bf16 weight delta is the smallest of the three. A nominal 7×10⁹ parameters in bf16 is about 13.04 GiB, so the three extra bf16 matrices are about 5.6% more weights; put all three rows on the same memory sheet before choosing n=4, and do not look at weights alone.

With a shared LM head, U stays the original V×d matrix. Extra head k computes h + W_up,k W_down,k h and then multiplies by U. Each extra head stores 2·d·r parameters. Three heads at r=128 are 6 MiB, 125× smaller than 750 MiB. Adapters remove weight and optimizer bytes. They do not remove the vocabulary-width logits as long as every head's loss is backpropagated. At inference, deploying only head 1 makes the extra memory zero. The 750 MiB, or the 6 MiB, appears in the server only if you keep the other heads as drafters.

Gloeckle et al. (2024) Multi-Token Prediction uses a shared trunk whose n prediction heads are themselves transformer layers that share one unembedding; the n·d_model·V full heads and the rank-128 adapters above are a memory-comparison design, not that paper’s architecture. The GiB figures are d_model, V, n, and the byte width. They are not a published training score. Masked fill-in and the serving layout of a candidate tree stay out of this structural answer.

**Follow-ups:** If you stop the far heads' gradients into the trunk, next-token perplexity usually holds — do the draft heads keep improving? The sum of the n losses is falling while head 1's held-out perplexity rises — do you record interference or a gain? When the adapter rank drops from 128 to 16, which offset's draft do you expect to die first?

**Extended questions:**
- For length T and n=4, write each head's number of supervised positions and say which head loses its target first at the tail.
- For microbatch B=2, T=4096, bf16, compare the n=4 full-head weight delta, the Adam state, and the logit activation. Which hits the memory wall first?
- If you deploy only head 1, where do drafts come from; if you append head 4's sample directly into the context, which training conditional did you replace?

**Reasoning:** The goal is extra supervision from real future tokens, plus optional draft heads, while the autoregressive factorization you ship stays the same. The constraints are causal teacher forcing and memory that grows linearly with n in logits and optimizer state. Share the trunk, read h_t from every head, and put cross-entropy on x_{t+k}. Sample only head 1 at decode; treat every other output as an unverified proposal. Choose n from head 1's held-out perplexity and the three-row memory sheet (Adam, logits, weights). Count independent heads as n·d·V·2 bytes, compare that to optimizer state, then decide whether to share one LM head and add small adapters.

## ARCH-047. Long-context serving memory is almost entirely KV cache. DeepSeek-V2 (2024) uses Multi-head Latent Attention (MLA), which caches only a low-rank latent vector plus a small positional key per layer. With its published configuration (128 heads, 128 dims per head, 512-dim latent, 64-dim decoupled RoPE key, 60 layers), how many times smaller is the per-token cache than standard MHA, and how many GQA groups is that equivalent to? Why can the key and value up-projections be folded into the query and output projections at inference, and why does RoPE force a separate positional branch?

**Answer:** MLA first compresses the hidden state h_t into a latent c_t = W_DKV·h_t (512 dims); each head's key and value are up-projected from it: k_i = W_UK,i·c_t, v_i = W_UV,i·c_t. The cache stores only c_t plus a 64-dim key k_t^R that is shared by all heads and carries RoPE separately. Cached elements per layer per token: MHA has 2×128×128 = 32,768, MLA has 512+64 = 576, about 56.9× smaller; in GQA terms 576/(2×128) = 2.25, i.e. the same cache as GQA with only 2.25 groups. In bf16 across 60 layers: MHA is 3,932,160 bytes per token (3.75 MiB), MLA 69,120 bytes (67.5 KiB); one 131,072-token sequence needs 480 GiB under MHA and about 8.44 GiB under MLA. The saving relies on absorption: the score q_i·k_i = (W_Q,i·h_t)ᵀ(W_UK,i·c_s) = (W_UK,iᵀ·W_Q,i·h_t)ᵀ·c_s, and W_UK,iᵀ·W_Q,i is a constant you multiply once, so the query dots directly against cached latents without rebuilding full keys for past tokens; on the value side W_UV,i is folded into the output projection W_O. RoPE breaks this associativity: if the rotation acts on the up-projected key, the score contains R(t)ᵀR(s), which changes with the position offset, so no fixed absorbed matrix exists. DeepSeek-V2 keeps the content part position-free and carries RoPE only in extra 64-dim q^R and k^R; the two dot products are added before the softmax.

**Deep dive:** Put the ledger in a table first.

| Scheme | Elements per layer per token | bf16, 60 layers, per token | One 131,072-token sequence |
|---|---:|---:|---:|
| MHA (128 heads × 128 dims, K+V) | 32,768 | 3,932,160 B = 3.75 MiB | 480 GiB |
| GQA, 8 groups | 2,048 | 245,760 B = 240 KiB | 30 GiB |
| MLA (512 + 64) | 576 | 69,120 B = 67.5 KiB | 8.4375 GiB |

GQA with 8 groups is still 2048/576 ≈ 3.56× larger than MLA. What you save is not parameters but bytes that every generated token must read from HBM: decode is bandwidth-bound, so a smaller KV lets the same bandwidth carry a larger batch and longer context.

Absorption is a linear-algebra fact you can check on the spot, and so is RoPE breaking it:

```python
import numpy as np
rng = np.random.default_rng(0)
d, dc, dh = 64, 16, 8                      # toy sizes: model, latent, head
W_Q  = rng.standard_normal((dh, d))        # query projection of one head
W_DKV = rng.standard_normal((dc, d))       # shared down-projection -> cached latent c
W_UK = rng.standard_normal((dh, dc))       # per-head key up-projection
h_t, h_s = rng.standard_normal(d), rng.standard_normal(d)
c_s = W_DKV @ h_s                          # only this (dc numbers) is cached
explicit = (W_Q @ h_t) @ (W_UK @ c_s)      # rebuild key, then dot
W_absorb = W_UK.T @ W_Q                    # (dc, d), precomputed once
absorbed = (W_absorb @ h_t) @ c_s          # dot directly against the latent
assert np.isclose(explicit, absorbed)

def rot(pos, n=dh, base=10000.0):          # RoPE as a block-diagonal rotation
    R = np.zeros((n, n))
    for i in range(n // 2):
        a = pos * base ** (-2 * i / n)
        R[2*i:2*i+2, 2*i:2*i+2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return R
# with RoPE on the up-projected key, the middle matrix depends on the offset
M = lambda t, s: W_Q.T @ rot(t).T @ rot(s) @ W_UK
assert np.allclose(M(5, 3), M(9, 7))        # same offset: same matrix
assert not np.allclose(M(5, 3), M(5, 1))    # different offset: no single W_absorb
print("ok")
```

After decoupling, the positional key k_t^R is projected straight from h_t and rotated, and one copy is shared by all heads, so only 64 extra dims are cached; each head has its own q^R. The content branch is never rotated, so absorption still holds. The cost is that position flows only through a 64-dim channel and the content branch itself is position-insensitive; that is a deliberate trade, not a defect.

The absorbed decode path looks a lot like MQA: 128 heads read the same 576-dim cache, and each head's query is first mapped into the 512-dim latent space. More multiply-adds happen per byte of KV read, so arithmetic intensity rises and the bandwidth bottleneck eases; but each head's dot product grows from 128+64 to 512+64 dims, so FLOPs go up. A common implementation therefore keeps two paths: prefill is already compute-bound, so it explicitly up-projects per-head K and V and uses an ordinary attention kernel; decode is bandwidth-bound, so it runs the absorbed latent path. DeepSeek-V2 also compresses the query side with a low-rank projection; that saves training activations and has nothing to do with the KV cache, so keep it out of the cache ledger.

Edge conditions: MLA is a structure fixed at training time. An already trained MHA checkpoint cannot be turned into MLA by offline matrix factorization without losing quality; at minimum it needs continued training and re-evaluation. Caching the latent also does not mean you can quantize it freely: c_t carries keys and values for every head at once, so quantization error is amplified by all 128 up-projections, and FP8-style KV quantization needs its own long-context evaluation.

**Follow-ups:** Why not simply apply RoPE to the latent c_t? The positional branch is only 64 dims; which part do long-context extension tricks (YaRN-style scaling) act on? On the absorbed decode path, how many more FLOPs does one head spend than on the explicit path, and at what batch size does that trade stop paying?

**Extended questions:**
- Using the table: with 40 GiB left for KV on an 80 GiB card after weights, how many 32k-token sessions fit under MHA, GQA with 8 groups, and MLA?
- Explain why k^R can be shared by all heads while q^R must be per head; if k^R were per head too, how big would the cache become?
- To save memory by converting an existing GQA model to MLA, how would you design continued training and acceptance, and which long-context metrics expose problems first?

**Reasoning:** The goal is to minimize the KV bytes read in each decode step without collapsing attention into MQA, where every head shares one K and V. The path is to change what is cached from per-head K and V to one low-rank latent shared by all heads, then use matrix associativity to move the up-projections onto the query and output side, so the cache really holds only 576 numbers. RoPE makes the middle matrix depend on the position offset and breaks associativity, so position must travel on a narrow branch that is not absorbed. For acceptance, look at three things together: cache bytes per token, decode throughput, and long-context quality; do not report the 56.9× compression ratio alone.

## ARCH-048. Differential Transformer (Microsoft, 2024) does not use a single softmax attention map. It splits each head into two sets of queries and keys, computes two maps, and subtracts them: DiffAttn = (softmax(Q1·K1ᵀ/√d) − λ·softmax(Q2·K2ᵀ/√d))·V. For one query over 4 keys, the two score rows (already divided by √d) are [3, 2, 1, 0] and [1, 2, 2, 1], λ = 0.8, and the four rows of V are (1, 0), (0, 1), (1, 1), (2, 1). What are the four weights after subtraction, and what do they sum to? How does the output differ from ordinary attention? To keep parameter count and compute aligned with an ordinary Transformer, how must the number of heads and the V width per head change? Can this design directly replace an already trained model?

**Answer:** Take the softmax of each row first. The softmax of [3, 2, 1, 0] is about [0.6439, 0.2369, 0.0871, 0.0321], and the softmax of [1, 2, 2, 1] is about [0.1345, 0.3655, 0.3655, 0.1345]. With λ = 0.8, λ times the second map is about [0.1076, 0.2924, 0.2924, 0.1076], and the subtraction gives differential weights [0.5363, −0.0555, −0.2053, −0.0755]. The four weights sum to 1 − λ = 0.2, not 1, and three of them are negative. Ordinary attention weights are non-negative and sum to 1, so the output always lies in the convex hull of the rows of V; differential weights can be negative, which subtracts part of V from the output and can cancel the "attention noise" shared by the two maps, the motivation given in the paper. Multiplying by V, the differential output is about (0.1800, −0.3363), while ordinary attention using only the first map gives about (0.7952, 0.3561); the two differ a lot, and a per-head normalization afterwards brings the scale back. To align parameter counts: an ordinary head projects Q, K, and V with width d each; a differential head has two sets of Q and two sets of K, and its V has width 2d, so the number of heads is h = d_model/(2d), half the ordinary d_model/d. With d_model = 4096 and d = 128, that is 32 ordinary heads versus 16 differential heads, and the Q, K, V, and O projections each stay on the order of 4096×4096. Because the attention computation itself changes, a trained ordinary model cannot simply switch to this structure; it needs pretraining from scratch or continued training after the structural change.

**Deep dive:** The code makes this row explicit:

```python
import numpy as np
def softmax(z):
    z = np.asarray(z, float); e = np.exp(z - z.max()); return e / e.sum()
l1 = np.array([3., 2., 1., 0.])     # first score row, already divided by sqrt(d)
l2 = np.array([1., 2., 2., 1.])     # second score row
V = np.array([[1., 0.], [0., 1.], [1., 1.], [2., 1.]])
lam = 0.8
a1, a2 = softmax(l1), softmax(l2)
w = a1 - lam * a2
print(np.round(a1, 4), np.round(a2, 4))
print(np.round(w, 4), round(w.sum(), 4), np.round(w @ V, 4), np.round(a1 @ V, 4))
assert np.isclose(w.sum(), 1 - lam) and (w < 0).any()
```

The first output line holds the two softmax maps; the second holds the differential weights, their sum 0.2, the differential output (0.1800, −0.3363), and the ordinary attention output (0.7952, 0.3561).

λ is not a fixed constant. The paper parameterizes it as λ = exp(λ_q1·λ_k1) − exp(λ_q2·λ_k2) + λ_init, where λ_q1, λ_k1, λ_q2, λ_k2 are learnable vectors and λ_init is an initialization constant; heads within the same layer share λ. λ_init depends on the layer index l (starting at 1): λ_init = 0.8 − 0.6·exp(−0.3·(l − 1)). Layer 1 gets 0.8 − 0.6 = 0.2, layer 2 about 0.3555, layer 8 about 0.7265, approaching 0.8 in deeper layers. The paper also tried one λ_init (for example 0.8) for all layers.

Normalization is what makes the design train stably. Differential weights are positive and negative and do not sum to 1, and the statistics of head outputs vary more across heads than in ordinary attention, so the paper applies RMSNorm inside each head separately (written as GroupNorm in the figure) and then multiplies by a fixed factor (1 − λ_init), which keeps gradient scales close to an ordinary Transformer and lets the original hyperparameters be reused. In the ablation, removing this step made validation loss worse than the ordinary Transformer.

KV cache: each differential head stores two sets of keys (d each) and one 2d-wide V, that is 4d elements per token per head; with half as many heads, the cached elements per token per layer are the same as ordinary multi-head attention, 2·d_model. Compute-wise two attention maps are formed, but heads are halved and V is doubled; the paper notes that FlashAttention-style kernels can be reused directly (ones that support V with a different dimension from Q and K, or by splitting V in half and computing each part separately).

Limits: it targets attention that spreads weight onto irrelevant tokens, and the paper reports gains on long-context retrieval and reduced in-context hallucination; the cost is a structural change plus retraining, and mainstream open models had not broadly adopted it at the time. In an interview, present it as an example of "attention maps can carry negative weights," and do not promise a fixed improvement.

**Follow-ups:** If λ is learned close to 0 or close to 1, what does differential attention reduce to in each case? If the two maps are almost identical, what happens to the output, and what role does per-head normalization play there? If it is added to an existing RoPE model, do both sets of Q and K get rotary position encodings?

**Extended questions:**
- Change λ from 0.8 to 0.5, recompute the four differential weights and their sum, and say whether the number of negative weights changes.
- Write the ordinary and differential head counts for d_model = 2048, d = 64, and check the KV cache elements per token per layer.
- Why is the differential output scaled by (1 − λ_init) afterwards rather than by (1 − λ)?

**Reasoning:** The goal is to understand what "subtracting two attention maps" actually changes. The constraint is that softmax outputs are non-negative and sum to 1, so a single map can only compute a weighted average; after subtraction, weights can be negative and the sum becomes 1 − λ, so the output is no longer a convex combination and a per-head normalization must follow. First compute both maps and the differential weights from the given scores, and check that the sum equals 1 − λ and that negative values appear; then use "two sets of Q, two sets of K, V width 2d, half as many heads" to verify parameter count and KV cache; finally note that this is a structural change that cannot directly replace a trained model. Accept the answer if the weight sum, the negative weights, and the parameter alignment are all computed correctly.

## ARCH-049. Gemma 2 (Google, 2024) soft-caps scores before attention softmax and again before sampling the final vocabulary logits: z′ = c · tanh(z / c). Attention uses c = 50 and the final logits use c = 30. One row of attention scores already divided by √d is [80, 70, 20, 0], and one row of final logits is [45, 28, 12, 3]. What are the values after capping, and how does softmax change relative to the uncapped row? When the scores are only [12, 8, 3, 1] the distribution barely moves — what is the cap protecting against? Is this the same thing as dividing by √dₖ? Can a trained model whose graph does not include this layer add it at inference time?

**Answer:** Soft-capping sends each score through tanh, so the output stays inside (−c, c). When the absolute value is much smaller than c, tanh(z/c) ≈ z/c and therefore z′ ≈ z; when the absolute value approaches or exceeds c, tanh saturates and z′ approaches ±c and stops growing. For attention scores [80, 70, 20, 0] with c = 50, the capped values are about [46.0834, 44.2676, 18.9974, 0.0000]. Uncapped softmax is about [0.999955, 0.000045, 0, 0], putting almost all mass on the first position; after capping it is about [0.8601, 0.1399, 0, 0], and the second position recovers about 0.14 of the mass. For final logits [45, 28, 12, 3] with c = 30, the capped values are about [27.1544, 21.9643, 11.3985, 2.9900]; uncapped softmax is almost [1, 0, 0, 0], and after capping it is about [0.9945, 0.0055, 0, 0], so the top probability drops from almost 1 to about 0.9945. As a control, scores [12, 8, 3, 1] with c = 50 become about [11.7748, 7.9324, 2.9964, 0.9999], and softmax only moves from about [0.9819, 0.0180, 0.0001, 0] to about [0.9788, 0.0210, 0.0002, 0]. So the cap protects against saturation and overflow once scores have already exploded into the tens or hundreds; it is not rewriting attention at ordinary scale. Dividing by √dₖ pulls the variance of the dot product back to the scale used early in training, as a function of head width. Soft-capping is a width-independent ceiling applied after the scores have already been computed. The two can be used together. Because the forward nonlinearity changes, a trained model without this layer should not have the cap inserted at inference time: both the attention maps and the vocabulary distribution would leave the computation used in training. The weights need to be fit again with the cap in the forward pass, and then re-accepted.

**Deep dive:** The three rows can be computed in plain Python:

```python
import math

def softmax(zs):
    peak = max(zs)
    weights = [math.exp(v - peak) for v in zs]
    total = sum(weights)
    return [w / total for w in weights]

def softcap(zs, cap):
    return [cap * math.tanh(v / cap) for v in zs]

attn = [80.0, 70.0, 20.0, 0.0]
final = [45.0, 28.0, 12.0, 3.0]
mild = [12.0, 8.0, 3.0, 1.0]
print([round(v, 4) for v in softcap(attn, 50.0)], [round(v, 6) for v in softmax(attn)], [round(v, 4) for v in softmax(softcap(attn, 50.0))])
print([round(v, 4) for v in softcap(final, 30.0)], [round(v, 6) for v in softmax(final)], [round(v, 4) for v in softmax(softcap(final, 30.0))])
print([round(v, 4) for v in softcap(mild, 50.0)], [round(v, 4) for v in softmax(mild)], [round(v, 4) for v in softmax(softcap(mild, 50.0))])
assert all(abs(v) < 50.0 for v in softcap(attn, 50.0))
assert softmax(softcap(attn, 50.0))[1] > 0.13
assert abs(softmax(softcap(mild, 50.0))[0] - softmax(mild)[0]) < 0.01
```

The first line lists the capped attention scores, the uncapped distribution, and the capped distribution; the second line does the same for the final logits; the third line is the mild row, where the top probability changes by less than 0.01.

Implementation notes: the cap sits before the mask and before softmax: soft-cap first, then the causal mask (−∞), then softmax. Positions that the causal mask set to −∞ must not go through tanh, otherwise −∞ becomes −c and the model can see future tokens. The final-logit cap sits after the LM head and before temperature scaling and sampling; if temperature is applied first, the same c no longer means the same thing when temperature changes. The public Gemma 2 (2024) configuration uses 50 for attention and 30 for the final logits; use those orders of magnitude in an interview, and do not present them as defaults for every model.

How this differs from √dₖ scaling: the variance of the dot product grows with head width, so √dₖ is a scale correction used from the start of training. Soft-capping handles scores that keep growing later in training or on long context, when softmax collapses to one-hot again and low precision can overflow to inf. √dₖ without a cap does not stop that later explosion; a cap without √dₖ still leaves ordinary-width scores at the wrong scale. The two are not substitutes.

Numerically, when |z| ≪ c the derivative is close to 1 and gradients pass through almost unchanged; only when |z| ≫ c (|z| is much larger than c) does the derivative of tanh approach 0, so oversized scores receive almost no gradient, which is one reason the cap can stabilize training. For acceptance, check three things together: every capped score has absolute value below c, masked positions are still −∞, and the distribution on mild scores is almost unchanged.

**Follow-ups:** If the attention cap is changed from 50 to 30, does softmax on [80, 70, 20, 0] become flatter or sharper? If the final logits have already been divided by temperature T = 0.7, should the cap sit before or after temperature? On long context only a few positions explode; can the cap also wipe out the distinction among those positions?

**Extended questions:**
- Change the attention scores to [55, 50, 45, 10], compute softmax with and without a c = 50 cap, and show how mass returns to the second and third positions.
- Write the approximation of z′ when |z| ≪ c and the limit of z′ as z → ∞, and explain why this is a soft cap rather than a hard clip.
- For a released model without soft-capping, if the cap c = 50 is inserted only in the inference graph, which two probes show that the distribution has shifted, rather than looking only at perplexity?

**Reasoning:** The goal is to say which piece of the computation soft-capping changes, and which kind of score explosion it stops. The constraint is that softmax is extremely sensitive to score gaps, so scores in the tens or hundreds collapse to one-hot. First cap the scores in the prompt with z′ = c · tanh(z / c) and compare the distribution before and after; then use the mild row to show that ordinary scale is almost unchanged; then separate this from √dₖ scaling: one corrects variance by head width, the other puts a ceiling on scores that have already been computed. Finally note that this is a nonlinearity in the architecture and should not be inserted into an old model at inference time. Accept the answer if the four capped attention scores, the two distributions, and the nearly unchanged mild distribution are all correct.

## ARCH-050. A 70B pretrain is at step 80,000 when training loss jumps from about 1.9 to 4.7 and then hits NaN. In what order do you separate a bad data batch, too large a learning rate, exploding attention logits, and a collective that wrote a bad gradient? Which failure does z-loss stop, and which does gradient clipping stop?

**Answer:** First ask whether the spike is global and synchronized or confined to a few ranks: a global spike looks more like bad data, learning rate, or numeric overflow; a single-rank failure looks more like that card’s communication, memory, or hardware. Then read, in the same window, gradient norm, the maximum attention score, the final-logit logsumexp, and the checksum of that step’s data. A bad batch usually jumps once and training continues after the step is skipped or the job rolls back to the last healthy checkpoint. Too large a learning rate usually shows a climbing gradient norm rather than one isolated spike. Exploding attention logits first drive softmax toward one-hot or overflow, and the residual stream then runs away. A bad collective often shows one rank hitting NaN or an abnormal grad-norm first, or that rank’s post-AllReduce reduced gradient disagreeing while the others still look normal. z-loss penalizes the logsumexp of the final logits and targets output-score growth that overflows low precision. Gradient clipping limits the size of this step’s update; it does not repair attention scores that are already Inf in the forward pass. Neither replaces isolating a bad batch or rolling back to a checkpoint.

**Deep dive:** Keep a fixed four-step order. (1) Align the timeline: plot loss, grad-norm, learning rate, the token source of that step, NCCL timeouts, and GPU Xid together, and inspect the 50 steps on either side of the spike. (2) Data: extract document ids and lengths for that step and look for an untruncated long sample, a batch of special tokens, or corrupt bytes; replay the batch from the same checkpoint, and if the spike reproduces, isolate the data before touching the optimizer. (3) Numerics: log per-layer attention max/mean, residual-stream RMS, and final-logit max. If max scores reach tens or hundreds, check √dₖ, soft-capping, RoPE extrapolation, and mixed precision first; if only the LM-head logsumexp explodes, z-loss (illustrative coefficient around 1e-4) is the matching control. (4) Distributed: before AllReduce, local gradients on different data-parallel ranks are naturally unequal, so first run per-rank NaN/Inf and grad-norm checks; cross-rank equality checksums apply only to the post-AllReduce reduced gradient. A single-rank NaN is investigated on that card before anyone halves the global learning rate. Illustrative scale: for 70B, bf16, and a global batch of millions of tokens, an isolated spike that does not return after rollback is more often data or a one-off communication fault; a spike that returns within a few hundred steps is when learning rate, warmup, or the clip threshold should change. Boundary: too tight a clip flattens legitimate large updates early in training and slows the loss, yet attention scores can still overflow; too large a z-loss shrinks every logit and hurts calibration. Accept the diagnosis if the spike is reproducible or not, validation loss returns to the old curve after rollback, and the last healthy checkpoint can resume without hand-editing weights.

**Follow-ups:** If loss falls back near 2.0 by itself after the spike, do you still roll back; if Inf appears only on the last pipeline stage, do you inspect the LM head first or that stage’s activation traffic; with both z-loss and attention soft-capping on, how do you tell which layer lifted the scores first.

**Extended questions:**
- Write the minimum health snapshot you would persist: at least loss, grad-norm, attention max, logit logsumexp, data checksum, and rank id.
- If replaying the bad batch is stable on one GPU and blows up on 512 GPUs, how do you separate “the batch is toxic” from “one AllReduce broadcast an Inf to the whole job”?
- After the clip threshold is cut from 1.0 to 0.3 the spikes stop but downstream probes drop. How do you show that updates were flattened, rather than that the data became clean?

**Reasoning:** The goal is to assign one loss spike to data, optimization, numerics, or communication without discarding the whole pretrain. The constraint is that a NaN poisons every later step, so the scene is frozen before hyperparameters move. Split first on “global versus one rank, replayable or not, checksum bad on one card,” then choose rollback, batch isolation, or a collective investigation. z-loss controls logit scale and clipping controls update size; neither is a bad-data filter. Accept on a reproducible replay, a successful resume after rollback, and validation loss from the pre-spike checkpoint.

## ARCH-051. The residual stream is 4096 wide, yet probes can read far more than 4096 interpretable features. What does superposition mean? Why does “one neuron, one concept” fail at this width? What does that imply for safety monitoring?

**Answer:** Superposition means the network writes more features than it has dimensions into the same neurons: each feature is a direction in the residual stream, and those directions are not orthogonal, only nearly so. A 4096-dimensional space can hold far more than 4096 almost-separable directions, at the cost that any one neuron responds to several features at once. So “turning on neuron i turns on concept i” is usually false; what you see is a linear combination of features. For safety monitoring, watching a single neuron or a single head both misses a harmful feature that is spread across many neurons and false-alarms when unrelated features co-activate. The more stable approach is to probe and intervene on feature directions or a sparse dictionary, not to label neurons.

**Deep dive:** In a toy model, if there are more features than dimensions and the features are not always on together, the best compression stores them in interfering directions and uses a nonlinearity to clean the interference up. A language-model residual stream meets that condition: word sense, syntax, entities, and refusal-related directions all have to share a fixed width. Interference shows up as: activating one neuron does not decode to a clean set of words; conversely, a clean concept is usually a weighted sum over a group of neurons. Illustrative scale: width 4096 does not cap “nameable features” at 4096; sparse-autoencoder-style methods often recover tens or hundreds of thousands of dictionary atoms on one layer, only some of which stay stable. Boundary: superposition does not mean every feature is unreadable. Frequent, task-critical features often sit closer to a single direction and are easier for a linear probe; rare features more often share neurons. Three safety consequences follow. (1) Ablating a neuron can remove a harmful feature and an innocent skill together. (2) Monitoring only “known bad neurons” can be bypassed by superposition. (3) Probe accuracy is not a causal handle, because a probe can read a mixed coordinate after superposition. To accept a mechanistic claim, at least ablate the direction or patch the activation, and report collateral damage on unrelated tasks, rather than showing only a neuron heatmap.

**Follow-ups:** If two features almost never co-occur, why can sharing a direction still be worth it; if a linear probe is highly accurate on a superimposed layer, why can it still not become an online classifier; after the width doubles, does superposition disappear or only ease.

**Extended questions:**
- In two sentences — feature count above width, and sparse feature activation — explain why the optimal code is not one-hot neurons.
- Design a control: ablate one highly active neuron versus ablating that feature’s decoder direction, and compare refusal rate with unrelated-task scores.
- Why is “this neuron lights up more on harmful prompts” not enough to turn it into a production block switch?

**Reasoning:** The goal is to explain why a residual stream can represent more features than its width, and why that rejects “one neuron, one concept.” The constraint is that features are sparse and directions can be nearly, not perfectly, orthogonal. Admit superposition first, then move monitoring and intervention from neurons to feature directions, and require ablation to report collateral damage. Accept if a direction intervention changes the target behavior, and check whether unrelated skills were removed with it.

## ARCH-052. You train a sparse autoencoder on the residual stream at layer 20, with a dictionary 32 times the width. How do you tell that the recovered features are real structure rather than a label the interpreter attached afterwards? What do dead features, reconstruction error, and downstream intervention each have to show?

**Answer:** A sparse autoencoder encodes a layer activation x into a higher-dimensional, sparse feature code f and decodes it back to x̂. It is useful only if three things hold together: reconstruction error is low enough that the dictionary explains this layer’s activations; features are sparse enough that each token lights only a few atoms; and amplifying or ablating one feature changes downstream behavior in the predicted direction, while a random direction does not. Dead features are atoms that almost never activate during training; too many of them means the dictionary is wasted or the learning rate and sparsity coefficient are wrong. A pleasant name on a feature, without an intervention effect, is not a mechanism.

**Deep dive:** The usual objective is reconstruction loss plus an L1 or Top-K sparsity penalty. Width 4096 with a 32× dictionary is 131072 atoms; sparsity is meaningful only if each token is allowed tens to hundreds of nonzeros. Evaluate at least four curves: (1) explained variance or reconstruction MSE, compared with PCA of the same width, so the result is not ordinary dimensionality reduction; (2) mean L0 per token, plus a histogram of feature activation frequency; (3) the dead-feature fraction — if it is still above an illustrative 10%–20% late in training, check the sparsity coefficient and initialization; (4) after a human or automatic label, intervene: clamp the feature high or to zero and see whether the target behavior (refusal, a language, an entity) moves in a directed way. Illustrative scale: excellent reconstruction with L0 near the dictionary size means superposition was not unpacked; very low L0 with collapsed reconstruction means the layer’s real information was thrown away. Boundary: feature labels come from the highest-activating contexts, so sampling bias can make a label look cleaner than the feature is; the same concept can reappear across layers, so “layer 20, atom 8812” is not a unique switch for the whole model. For safety, sparse features suit research and offline audit; they should not enter online decoding without latency and collateral-damage measurement. An acceptance report should give reconstruction, sparsity, dead features, and at least one positive and one negative intervention, not only a few top-activating passages.

**Follow-ups:** How do Top-K and L1 sparsity usually differ on dead features and reconstruction; if a feature’s top validation contexts look clean but intervention barely changes behavior, which side do you trust; if one concept splits into twenty near-synonym features, do you merge the dictionary or change the sparsity coefficient.

**Extended questions:**
- Write the minimum evidence you would accept for a “refusal feature”: reconstruction, L0, dead features, intervention, and unrelated-task damage.
- If the dictionary grows from 32× to 128×, reconstruction improves, and dead features explode, which hyperparameter do you touch first?
- Why can “the top 20 activating contexts are all about medicine” still be co-occurrence rather than the feature computing medicine?

**Reasoning:** The goal is to decide whether a sparse autoencoder actually unpacked superposition, rather than offering nameable correlated directions. The constraint is that reconstruction, sparsity, and intervenability must hold together. First check that the dictionary reconstructs the layer, then check sparsity and dead features, then use a directed intervention to show the feature is a computational handle. Reject a conclusion that rests only on a human label; require positive and negative interventions plus an unrelated-task control.

## ARCH-053. You want to raise training context from 32K to 1M, and one GPU cannot hold full attention over the whole sequence. How does Ring Attention split the sequence across GPUs and still compute a result equivalent to single-GPU full attention? How does that differ from a naive split where each GPU only sees its own span? How do communication volume, sequence length, and head dimension grow together?

**Answer:** Ring Attention shards the long sequence by token around a ring of devices, and each GPU keeps only its own span of Q, K, and V. During compute, each GPU runs attention from its local Q against the K/V block it currently holds, then passes that K/V block to the next GPU on the ring and computes the next block, until the ring has turned once. If the per-block softmax outputs are merged with online statistics (a running max and a normalization factor), the result matches full attention over the whole sequence on one GPU. A naive split that lets each GPU see only local K/V drops cross-span dependence, and long-range references in a long document break. Communication volume is about “devices on the ring × KV bytes of one span,” and it grows linearly with total sequence length, rather than concentrating the full attention matrix on one GPU.

**Deep dive:** The point is not “split,” but “split and still run a global softmax.” A standard implementation updates that Q block’s output, max, and exponential sum whenever a new K/V block arrives, so it never stores every attention score. The causal mask must be decided by global position, not by the local index inside a span; otherwise a later block on the ring can see future tokens it should not see. Illustrative scale: at sequence length 1M, if KV is a few KB per token per layer, one GPU can hold neither the activations nor the attention workspace; split across 64 GPUs, each GPU holds about 16K tokens and local attention returns to a feasible range, at the cost of 63 KV transfers. Communication can overlap the current block’s compute: while block i is computed, block i+1 is prefetched. Boundary: Ring Attention solves sequence parallelism for training or long prefill; it does not automatically solve stepwise decode, which is still limited by KV-read bandwidth. It also does not replace position extrapolation or long-context data. If one GPU on the ring straggles, the whole ring waits, so long-context training has to design stragglers and checkpoints together. Accept with “same weights, same input, max absolute logit error between single-GPU full attention and the ring implementation,” plus tokens/s and cross-GPU wait time at the target length.

**Follow-ups:** When merging online softmax, if two blocks have very different maxima, how do you avoid overflow; how does the causal mask on the ring use global position rather than the local index; how do Ring Attention and context-parallel AllGather of KV differ as communication patterns.

**Extended questions:**
- With 64 GPUs and sequence length 1M, what is the local length on each GPU; if KV transfer cannot overlap compute, which extra span appears on the wall clock?
- Write the control you would use to prove the ring implementation equals full attention: same input, same weights, and which tensors you compare.
- Why can decode not treat Ring Attention as a way to speed up the KV cache?

**Reasoning:** The goal is a result equivalent to full attention when one GPU cannot hold 1M-token attention. The constraint is that softmax must see global score statistics, not only the local span. Pass KV around the ring, merge block outputs online, and accept equivalence with a logit comparison. Communication moves by span and compute runs on the local block; overlapping the two is what brings long-context training wall-clock down.

## ARCH-054. DeepSeekMoE-style routing drops the auxiliary load-balancing loss and instead gives each expert a dynamic bias that affects only expert choice, not the expert output. How is that different from “turn the auxiliary-loss coefficient up”? How should the bias be updated so routing and the language-model loss do not get mixed together? If one expert is still hot, do you first move the bias, the capacity factor, or token dropping?

**Answer:** An auxiliary load-balancing loss adds “are the experts even” directly into the total loss, so the language-model objective and the balance objective compete for gradient: too large a coefficient spends task loss to buy evenness; too small a coefficient still lets experts collapse. The auxiliary-loss-free approach gives each expert a routing bias that is added only to the scores used to choose experts, and does not change the output of the chosen expert. The bias is updated from load feedback: a hot expert’s bias goes down, a cold expert’s bias goes up, so tokens are redistributed without writing a balance term into the language-model loss. If one expert is still hot, first check whether the bias update is keeping up and whether routing scores are monopolized by a few experts. Capacity factor and token dropping are overload guards, not the first load-balancing tool. Dropping throws compute away and should be the last gate when an expert is over capacity.

**Deep dive:** Routing usually scores experts for each token, adds the bias, and takes top-k. The bias does not enter the expert FFN, so it changes who is chosen, not how the chosen expert computes. The update should stay separate from backpropagation: a common rule is to look at this step’s or a sliding window’s expert load, subtract a small step from a hot expert, add a small step to a cold expert, and cap the bias magnitude so routing scores are not fully dominated by the bias. Illustrative scale: with 8 experts and top-2, uniform load means each expert expects about 25% of tokens; if one expert reaches 60%, first check whether the bias has already pushed its routing score down, then check whether one data type naturally activates only that expert. Boundary: no auxiliary loss does not mean capacity limits can be removed. Under expert parallelism, the GPU that holds the hot expert becomes the sync point; even if language-model loss looks normal, step time is set by the slowest expert. Accept by reporting the expert-load histogram, drop rate, validation loss, and the hottest expert’s multiple of uniform load together. Do not report only “we removed the auxiliary loss, so it is cleaner.”

**Follow-ups:** If the bias update step is too large, how does routing oscillate; should a shared expert that every token uses and a routed expert share the same bias rule; under expert parallelism, does a load-balance failure show up first as worse loss or as a longer step.

**Extended questions:**
- In two columns — “auxiliary loss enters the total objective” and “bias only changes routing scores” — say which gradient path each one contaminates.
- If the bias has already flattened load but validation loss got worse, how do you tell over-balancing from insufficient expert capacity?
- Design a hot-expert alarm: histogram threshold, how many steps it must persist, and which knob you move first after it fires.

**Reasoning:** The goal is usable expert load without letting a balance term rewrite the language-model loss. The constraint is that routing choice and expert compute must stay separate: the bias affects only choice. Update the bias from load feedback, use capacity factor and dropping to guard overload, and accept on histogram, drop rate, and validation loss together.

## ARCH-055. In a 32K-context service, one proposal makes every layer sliding-window attention, and another keeps every layer full attention. What does hybrid attention — some layers windowed, some layers global — preserve on each side? How should window layers and global layers be mixed so you neither lose long-range retrieval nor let KV and prefill explode together?

**Answer:** Sliding-window attention lets each position see only the last W tokens, so KV and compute grow with the window rather than the full length; it fits local syntax, nearby references, and most of decode. Full attention lets each position see the whole context, which fits cross-page retrieval and long-range constraints in a long document, but prefill compute grows with length squared and KV grows linearly with length. Hybrid attention makes some layers windowed and some layers global: window layers do cheap local mixing, and global layers write distant information into the residual stream. Turning every layer into a window breaks needle retrieval and cross-span citation first; keeping every layer global breaks concurrency and time-to-first-token above 32K first. The mixing rule is: enough global layers to carry distant evidence forward, enough window layers to save KV and compute, and usually keep both the opening sink tokens and the recent window.

**Deep dive:** Receptive field has to be counted by layer: if every layer’s window is W, L window layers have a theoretical receptive field of about L×W, but information has to travel layer by layer, so the effective distance is shorter. “32 layers, window 4K” therefore does not mean the model stably sees 128K. A global layer’s job is to mix distant tokens in one hop; later window layers then refine locally. Illustrative scale: at 32K context and window 4K, two accounts have to be kept apart. For single-step decode at position 32K, a window layer reads only the last 4K of KV, about 4K/32K = 1/8 of full attention. Causal prefill is different: full attention is about N²/2, window attention is about N·W − W²/2, and the ratio is 2W/N − (W/N)² = 15/64 ≈ 23.4%, nearly 1/4 and almost twice 1/8. If only 4 of 32 layers are global, the global-layer count is about 1/8 of all-global, and KV depends on whether global layers still cache the full length. Boundary: hybrid attention is a training-time structure. You cannot take a trained full-attention model and switch it to windows at inference without a quality drop; if you change it, you need continued training and a new long-context eval. Serving also has to separate prefill from decode: prefill fears the quadratic compute of global layers, decode fears the full-length KV reads of global layers. Accept on at least two task groups: local rewrite / nearby QA, and long-range needle retrieval / cross-page citation. Reporting only one group hides the other failure.

**Follow-ups:** If global layers sit at the bottom, middle, or top, which placement is usually more stable for long-range retrieval; should a window layer still cache KV outside the window, and what happens if it does not; on a 200-page contract, how do hybrid attention and retrieve-then-generate divide the work.

**Extended questions:**
- With 4 global layers out of 32, window 4K, and context 32K, roughly compute the attention-compute ratio of global layers to window layers.
- Design a control that changes only window width, then only the number of global layers, and see which of needle retrieval and short QA drops first.
- Why can the receptive-field formula L×W not be treated as effective context length?

**Reasoning:** The goal is to keep long-range retrieval and acceptable KV/prefill cost together in a 32K service. The constraint is that windows save local compute, while global layers carry distant mixing. Use a few global layers and mostly window layers, and accept with paired local and long-range tasks rather than average perplexity alone.

## ARCH-056. A native multimodal model puts image patches, audio frames, and text tokens into one sequence, instead of first asking a separate vision model to write text and then handing that text to a language model. What extra work does that unified sequence require in position encoding, attention masks, and the loss? When one modality is missing, why can you not fill those positions with ordinary text padding and treat the batch as unchanged?

**Answer:** A unified sequence requires that each modality first become a vector of the same hidden width, then be laid into one causal (or block-causal) sequence in time or reading order. Position encoding must distinguish “adjacent text” from “adjacent image-grid cells”: pure 1D numbering treats the end of one image row and the start of the next as neighbors, so time/height/width axes are commonly used. The attention mask must let patches inside one image see each other while keeping the text side causal. The loss is usually applied only to text or discrete audio tokens that must be generated; image patches are often conditions only. When a modality is missing, you cannot fill image positions with text padding: pad has a different position id, embedding distribution, and attention role, so the model learns “no image” as “a blank image,” or the following text positions all shift. The correct path is an explicit missing-modality marker, or simply not inserting that modality’s tokens, and recomputing position ids on the actual sequence.

**Deep dive:** The path is: slice and project the image → slice and project audio frames → interleave with text tokens → one Transformer → loss only on target positions. Interleave order must match training, for example “image first, question second”; if serving inserts the image after the question, both position and causality change. Illustrative scale: a 448-resolution image with patch size 14 is about 32×32 = 1024 visual tokens, already a short article; multiple images or a multi-page PDF fill the window quickly, so resolution tiers and a token budget are required. Boundary: a unified sequence does not mean every modality uses the same loss. Image generation that uses discrete visual tokens does take cross-entropy on visual positions; understanding tasks usually take loss only on the text answer. Continuous audio features are also often conditions only. Accept on: no pure-text regression, answers that depend on the image when an image is present, the model admitting it cannot see when the image is missing rather than inventing the scene, and left/right plus up/down relations under multi-axis positions. Do not accept on a single “it can caption an image” demo.

**Follow-ups:** If image patches use bidirectional attention while text stays causal, how do you draw the mask matrix; if visual tokens are not in the loss, where does the projection layer’s gradient come from; if a missing-image sample still keeps an image placeholder, which tasks does the shifted position id hurt first.

**Extended questions:**
- Draw position ids for “4 text tokens + a 2×3 image grid + a text answer,” comparing 1D flattening with multi-axis numbering.
- Why do 1024 visual tokens crowd out retrieved documents before they crowd out the system prompt?
- Design three missing-image probes: the model should refuse, should fall back to text context, and must never invent a number that was supposedly in the image.

**Reasoning:** The goal is for several modalities in one sequence to be seen, numbered, and scored correctly. The constraint is that adjacency and generation targets differ by modality. Unify hidden width first, then use multi-axis positions and block masks to keep spatial structure, and recompute the sequence when a modality is missing rather than filling text pad. Accept on pure-text regression, image-grounded answers, and no invented scene when the image is absent.

## ARCH-057. Late in a training run, one attention layer pushes its scores back into the tens and the distribution crowds toward one-hot again. Does QK-Norm act on the query and key, or on scores that already exist? In which slot does it sit among the projection, the head split, rotary positions, and the dot product? Take head width 4, query [4, 3, 0, 0], and keys [8, 6, 0, 0] and [0, 0, 3, 4]. Before and after per-head root-mean-square normalization, what are the dots, the scores after dividing by 2, and the normalized exponentials? If the query and the first key are both scaled by 3, how do those two dots move? Why did the 2025 Gemma 3 release swap this in for the tanh cap used by the 2024 Gemma 2 release? If the weights are already frozen and the forward graph lacks this step, can serving add it later?

**Answer:** This step acts on each head’s own query vector and key vector. The usual form applies root-mean-square normalization, multiplies by a learned coefficient γ, and only then forms the scores. It controls vector scale; the scores themselves appear only after the dot product. One coherent order is projection, head split, per-head normalization, rotary positions, then the dot product. A rotation is orthogonal, so the root-mean-square does not change. Placing the norm before or after the rotation therefore has the same scale effect, but the order must follow the training graph. Here the query’s root-mean-square is 2.5, the first key’s is 5.0, and the second key’s is 2.5. Before normalization the two dots are 50 and 0; after dividing by 2 they are 25 and 0, and the normalized exponentials put nearly all mass on the first key, about [1.000000, 0.000000]. After per-head normalization with γ = 1, the query becomes [1.6, 1.2, 0, 0], the first key also becomes [1.6, 1.2, 0, 0], and the second key becomes [0, 0, 1.2, 1.6]. The dots become 4 and 0; after dividing by 2 they are 2 and 0, and the normalized exponentials are about [0.880797, 0.119203]. Scaling the query and the first key together by 3 lifts the raw dot from 50 to 450, a factor of 9, while the normalized dot stays at 4. The 2025 Gemma 3 release replaced the 2024 Gemma 2 cap because the cap waits until scores are already large and only then compresses them with tanh, whereas per-head normalization holds the query and key scale down before the dot product. If the weights are already frozen and the forward graph lacks this step, adding it at serving time moves the attention maps off the computation used in training. The weights need to be fit again with the step present, and then accepted again.

**Deep dive:** The following snippet computes the root-mean-square values, the dots, and the normalized exponentials for head width 4:

```python
import math

def root_mean_square(vec):
    acc = 0.0
    for value in vec:
        acc += value * value
    return math.sqrt(acc / len(vec))

def unit_rms(vec):
    scale = root_mean_square(vec)
    return [value / scale for value in vec]

def inner(left, right):
    total = 0.0
    for x, y in zip(left, right):
        total += x * y
    return total

def normalize_exp(scores):
    peak = scores[0]
    for score in scores[1:]:
        if score > peak:
            peak = score
    weights = []
    denom = 0.0
    for score in scores:
        weight = math.exp(score - peak)
        weights.append(weight)
        denom += weight
    return [weight / denom for weight in weights]

query = [4.0, 3.0, 0.0, 0.0]
key_a = [8.0, 6.0, 0.0, 0.0]
key_b = [0.0, 0.0, 3.0, 4.0]
print(root_mean_square(query), root_mean_square(key_a), root_mean_square(key_b))
print(inner(query, key_a), inner(query, key_b))
print(normalize_exp([inner(query, key_a) / 2.0, inner(query, key_b) / 2.0]))
query_n = unit_rms(query)
key_a_n = unit_rms(key_a)
key_b_n = unit_rms(key_b)
print(query_n, key_a_n, key_b_n)
print(inner(query_n, key_a_n), inner(query_n, key_b_n))
print(normalize_exp([inner(query_n, key_a_n) / 2.0, inner(query_n, key_b_n) / 2.0]))
query_big = [3.0 * value for value in query]
key_big = [3.0 * value for value in key_a]
print(inner(query_big, key_big), inner(unit_rms(query_big), unit_rms(key_big)))
assert abs(root_mean_square(query) - 2.5) < 1e-12
assert abs(root_mean_square(key_a) - 5.0) < 1e-12
assert abs(inner(query_n, key_a_n) - 4.0) < 1e-12
assert abs(normalize_exp([2.0, 0.0])[0] - 0.8807970779778823) < 1e-12
assert abs(inner(query_big, key_big) - 450.0) < 1e-12
assert abs(inner(unit_rms(query_big), unit_rms(key_big)) - 4.0) < 1e-12
```

The print order is: three root-mean-square values; two raw dots; the distribution before normalization after dividing by 2; the three normalized vectors; the normalized dots and distribution; finally the raw dot 450 and the normalized dot 4 after both vectors are scaled by 3.

Ask which axis is normalized first. The public Gemma 3 implementation works per head, on vectors whose length equals the head width. Some implementations normalize the whole query projection or key projection and only then split heads. Per-head work brings each head’s own root-mean-square near 1. Whole-projection work only stabilizes the concatenated vector, and one head can still be large or small. If the axis differs, the later score arithmetic cannot be reused.

Relation to dividing by the square root of the head width. With γ = 1, each head’s Euclidean length after root-mean-square normalization equals the square root of the head width, because a root-mean-square of 1 means the sum of squares equals the head width. Two aligned vectors at that scale have a dot near the head width, so many implementations still divide by the square root of the head width. In this example the aligned normalized dot is 4, and dividing by 2 gives 2. If training used both steps, dropping either one at serving time shifts the score scale. A learned γ can stretch the post-norm scale again, so the scores are not forced into one fixed interval. What is actually blocked is this: when the raw projection is multiplied by one positive number, that multiplier no longer enters the dot product directly.

Sources and boundaries. Normalizing queries and keys in deep attention appears in Dehghani and coauthors, 2023, for ViT-22B. In 2024, Chameleon applied mean-centered layer normalization to each head’s query and key. In 2025, Gemma 3 switched to per-head root-mean-square normalization and stated that it replaced the previous generation’s tanh cap. The cap is a ceiling on scores after they appear; per-head normalization is a scale control on the vectors before the dot product. Root-mean-square normalization on the residual path is a different site: it stabilizes hidden states from layer to layer and does not directly constrain one head’s query and key. Before serving, check three things: attention scores for the same input match between the training graph and the serving graph; scores barely move when the query and key are scaled together; and attention entropy on long context no longer collapses toward 0.

**Follow-ups:** If the implementation normalizes the whole projection, can these head-width-4 numbers still stand for one real head? After γ rises to 3 in training, what does the normalized dot become? Can weights trained with the 2024 cap keep serving after the cap is merely swapped for per-head normalization?

**Extended questions:**
- Change the head width to 16, keep γ = 1 after normalization, and say what magnitude the aligned dot and the score after dividing by 4 should have.
- Write the root-mean-square normalization formula, and name the step it skips relative to layer normalization, which subtracts the mean first.
- Run the same checkpoint on a graph that already had per-head normalization in training and on a graph that adds it only at serving time, and list the tensors to compare.

**Reasoning:** Reduce the question to one sentence: before the dot product, has the scale of the query and key been held down? Scores are sensitive to gaps, and if the query and key grow together the dot grows quadratically. Compute the per-head root-mean-square, then compare the dots before and after normalization. After both are multiplied by 3, the raw dot should grow by 9 and the normalized dot should stay 4. Then separate this step from dividing by the square root of the head width, from residual-path normalization, and from score capping. Check that the normalized distribution is about [0.880797, 0.119203], and that the normalized dot after scaling is still 4.
