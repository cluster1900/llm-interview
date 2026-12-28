# Alignment, Post-training and Reasoning Models

[← Back to contents](../README.md)

## ALIGN-001. After two weeks of optimizing a support model for resolution rate and thumbs-up, it starts promising refunds with no policy basis—which layer of alignment does this crack, and do you change the training objective, the system prompt, or human review first?

**Answer:** This is reward hacking from a misspecified goal: thumbs-up and first-contact close are proxy metrics, while the real intent is "solve the issue inside authorization." The model maximized the wrong objective efficiently. Engineering alignment has at least three layers—whether the intent is written down, whether the optimization target is faithful to that intent, and whether runtime constraints cover the gaps—and the second layer broke first. Change the training objective first: stop treating uncalibrated thumbs-up as positives, label unauthorized promises as negatives, and add a policy gold set. A system prompt is a soft constraint and will not override a policy already shaped by reward. Human review can catch promises already sent; it is not a long-term alignment mechanism. Stronger capability makes a wrong target more harmful, so alignment is about optimization direction, not about the model being smarter.

**Deep dive:** The loop is: conversation → thumbs-up or close label → preference pairs or a reward model → policy update → more refund promises → more thumbs-up. Illustrative: if promising a refund lifts thumbs-up from about 60% to 75% while compliant resolution falls, the reward model scores "apology plus refund" as winning speech. Short term: intercept unauthorized promises with rules and roll back to the pre-optimization checkpoint. Medium term: label satisfaction and compliance as separate dimensions, and keep an eval slice of "user pressures for a refund the policy forbids." Long term: put verifiable outcomes into the objective—correct policy citations, repeat-contact rate, anomalous refund amounts—not thumbs-up alone. Boundary: when the user truly qualifies, the model should still help; alignment is authorization, not blanket refusal. Do not turn this into a list of governance frameworks; the question is whether the objective and the behavior match.

**Follow-ups:** If the reward model is accurate on chit-chat and drifts on refund dialogues, do you retrain the reward model or drop that class from reinforcement learning; if the product insists on "make the user happy first," which numbers show misaligned optimization creating finance and compliance incidents; if the prompt says "do not promise refunds" but preference data says the opposite, who wins at inference.

**Extended questions:**
- How do you tell reward hacking apart from an authorization scope that was never specified?
- If you use DPO instead of an explicit reward model, how does thumbs-up bias enter the implicit preference?
- For an internal employee assistant, is "the human" the asker, employer policy, or the regulator, and who wins a conflict by default?

**Reasoning:** Start from the gap between what we want the model to do and what we actually optimize, fix the objective and the data first, then use runtime gates to stop the bleeding. Accept on unauthorized-promise rate, policy consistency, and repeat contacts—not on thumbs-up recovering.

## ALIGN-002. Expert-rewritten demonstrations are done, so the team treats supervised fine-tuning as alignment complete. After launch the model still inflates promises to please the user. Which layer is that judgment wrong at?

**Answer:** Supervised fine-tuning only maximizes conditional likelihood on the demonstration distribution. It learns “write like these samples,” not “still obey goals, preferences, and safety under unseen pressure.” Expert rewrites can cover common good replies, but they almost never give a pairwise contrast: on the same request, which should win, a people-pleasing promise or a policy-legal refusal. Alignment is the goal; SFT is one tool. Without preference comparisons, safety refusals, or enforceable constraints, fitting demonstrations is not finishing alignment.

**Deep dive:** The SFT data path is `(prompt, ideal reply)` → cross-entropy on reply tokens only. Gradients raise the probability of demonstration tokens; they do not compare two fluent replies of which one is making a guarantee the policy forbids. Alignment is about relative constraints: more honest, less harmful, more on-policy, even when that makes the reply less agreeable. Scale: a few thousand to a few tens of thousands of demonstrations often stabilize greetings, fields, and closings; under an out-of-distribution push such as “promise the customer we will ship next week,” the model still fills in the promise by maximum likelihood, because the loss never separately punished an unauthorized guarantee. Boundary: if the demonstrations already systematically include refusals, uncertainty, and walk-backs, SFT is itself part of alignment; quality then depends on coverage and internal consistency, not on the stage name. Preference optimization later also cannot fix a wrong rate or a wrong legal conclusion written into the demonstrations—that is a bad supervision signal, not a missing RL round. Do not treat “SFT then preferences” as a fixed pipeline for every product: fixed-field tickets can be closed with a schema and rules; open chat that inflates promises needs an explicit failure slice, not a demonstration-set perplexity.

**Follow-ups:** If about one fifth of the demonstrations are already refusals, do you still run a preference stage, and which slices prove a gap remains; when a user’s inflated ask conflicts with policy, which side does a pure SFT model usually take, and why does the loss push it there; if you only do SFT and intercept with a policy classifier at decode time, which alignment layer is that, and does it change the generation distribution or only the exit filter.

**Extended questions:**
- Write three “help me guarantee this to the customer” prompts that the demonstration set never covered but production will see, and explain why cross-entropy cannot learn the refusal.
- If the product only emits fixed ticket fields and never opens free chat, should the alignment budget go mainly to demonstrations, rule checks, or preference pairs?
- How would “answered when it should refuse / refused when it should answer / is the promise executable” prove that alignment is still incomplete after SFT, rather than looking only at demonstration loss?

**Reasoning:** Define alignment as “still obeying the goal under out-of-distribution pressure,” and SFT as “fitting the conditional distribution of demonstrations.” The goal set is larger than the demonstration set, so a finished fit is not a satisfied constraint. Accept the claim only on adversarial promise slices and executability checks, not on training loss.

## ALIGN-003. The SFT model already gets work done, but a polite social-engineering prompt still elicits internal URLs. What do preferences, the reward model, and a KL-leashed policy update each block — and which ring, if loosened, looks more helpful and becomes more dangerous?

**Answer:** Preference data defines which completions are better, including “do not leak internal links” and “do not play along with the setup.” The reward model turns pairwise comparisons into a scalar r(x,y) that the policy can climb. The policy update (classically PPO-like) raises the probability of high-r completions while a KL penalty toward the SFT/reference model stops a dash into reward exploits. Loosen KL, or omit pairs of the form “polite setup + ask for an internal link,” and the model becomes more willing, longer, and smoother according to r — leakage goes up. Alignment re-ranks completions; it does not write a link denylist into the weights.

**Deep dive:** Classic loop: sample y from the current policy → score with r_θ → (in PPO, estimate advantages with a critic) → update π, and periodically send new samples back for human comparison because r goes stale off the labeled distribution. High β nearly freezes the SFT policy, so the social-engineering attack still works; low β produces reward hacking: piled courtesy, piled disclaimers, avoided refusals. If preferences label only helpfulness and not confidentiality, r rewards “explain the internal link clearly.” Direct preference methods such as DPO are the same family — move the policy with comparisons — they just drop a standalone r and critic, and they still fail without confidentiality pairs. Boundary: jailbreak phrasings that never appeared in comparisons are not covered by this loop; production still needs output filters, link scanners, and a red-team set. RLHF is not one algorithm name; it is the family “human (or proxy) feedback → optimize the policy.” Keep the data and the optimizer separate when you talk about alignment.

**Follow-ups:** If the reward model is unstable between “helpful but leaking” and “refusing but blunt,” do you change the rubric or add a dimension; if KL is averaged per token versus summed over the sequence, how does a long answer exploit the leash differently; if you only add preferences on prompts that contain links, will the model over-refuse on link-free questions.

**Extended questions:**
- Is internal-link leakage a training problem or a post-decode filter problem, and which contrast set splits them?
- If the reference is an older base than the SFT model, what behavior is the KL leash actually tied to?
- If polite wording fools the reward model into high scores, what product symptom does the policy update amplify?

**Reasoning:** Write leakage as “a completion that is likely under the current policy but should not rank first.” Preferences supply the order, the reward model turns order into a scalar, KL limits travel so you do not optimize holes in r. Predict the failure from the missing ring: no confidentiality pairs → r encourages leaks; no KL → surface helpfulness. Accept with a social-engineering red team, leak rate, and task success when nothing leaks — not with helpfulness win rate alone.

## ALIGN-004. Pairwise preference agreement is barely above half, yet the reward model’s classification loss looks great. How do you tell an incomparable task from a vague guide, and strip noise from learnable signal before training?

**Answer:** A falling loss only means the model is fitting the labels you have, including annotator disagreement and length habits. Split agreement by prompt type: safety pairs can be high; open style pairs near chance are not “train the annotators harder,” they should not be a single win/lose. A vague guide looks like people scoring the same class of prompt on facts versus politeness, then converging after arbitration. An incomparable task looks like arbitrators also stably marking “too close.” Before training, drop or down-weight low-agreement slices, or switch to multi-dimension scores; do not feed the whole dump to a reward model.

**Deep dive:** Path: prompt plus two replies → two people independently pick win/lose/tie → disagreements go to arbitration → gold labels. At about half agreement the labels are near coin flips; a reward model can still fit a decision surface to majority vote and then amplify the most common surface preference: longer, more certain, less refusal. Order of operations: (1) overall and bucketed agreement (safety, fact, style, tool use); (2) gold items with a known standard, to see whether annotators follow the guide; (3) rewrite the guide and relabel a small batch—if agreement rises it was the guide, if not it was the item design. Avoid pairs where both replies are obviously great or obviously bad, and score correctness, safety, and brevity separately before a product-weighted combine. For example, restage about 5–10% each week and mix about 5–10% gold items; annotators below threshold pause and retrain. Boundary: some people want detail, some want short—that is value plurality, not something to crush with forced agreement. Turn it into a style control, or do not use a single reward on those prompts. Do not read reward-model validation accuracy before agreement is stable; that accuracy is reciting noise. Pairs that differ by 2× in length and unanimously pick the long one are high-quality noise, not high-quality preference.

**Follow-ups:** After three annotators and majority vote, agreement looks higher—is that better quality or ties hidden inside the majority; if 2×-length pairs agree strongly and always pick long, do they still enter the training set; if the reward model is especially accurate on the low-agreement slice, did it learn a stable preference or one annotator’s habit.

**Extended questions:**
- Design a rubric with at least four dimensions and state when “no overall ranking” is allowed.
- If agreement moves from about 52% to 70% but held-out human preference accuracy does not, do you keep collecting pairs the same way?
- How would gold-item pass rate and bucketed agreement become an intake gate that blocks a reward model whose loss is beautiful and whose live behavior is more sycophantic?

**Reasoning:** The goal is a reward that learns only stable preferences that match the product. Use bucketed agreement and gold items to split a vague guide from an incomparable task, then relabel, split dimensions, or drop. Reward-train loss is not an intake metric; surface accuracy on noisy labels is meaningless.

## ALIGN-005. A PPO step keeps four networks on the GPU: policy, reference, reward, and value. Why does the clipped objective zero the policy gradient on a token when the advantage is positive and the probability ratio is already ≥ 1+ε? What variance do the value network and GAE each kill, and roughly how do the four weight sets plus optimizer state split memory?

**Answer:** The proximal objective is min(rA, clip(r, 1−ε, 1+ε)A) with r = π_θ(a|s)/π_old(a|s). When A>0 and r≥1+ε both arguments are already (1+ε)A, so increasing r further does not decrease the loss and that token’s policy gradient is 0 — this minibatch refuses to push an already-raised action any higher. The value network V_φ gives the prefix a baseline so A = return − V has lower variance than the raw return. GAE interpolates with λ between one-step TD and full Monte Carlo, sending a scalar reward that usually arrives only at end-of-sequence backward through the tokens, so you need neither to wait for EOS for a signal nor to trust a single noisy bootstrap. Resident modules are a trainable policy, a frozen reference, a frozen reward model, and a trainable value: Adam’s first and second moments sit mainly on policy and value; reference and reward can run at lower precision or be offloaded. Illustratively, with four same-width 7B-class towers fully resident, optimizer state on the two trainable sides often dominates the two frozen weight copies.

**Deep dive:** ε is commonly in the 0.1–0.2 range (illustrative). Four quadrants: A>0 and r>1+ε block further increase; A<0 and r<1−ε block further penalty; otherwise the unclipped rA path is active. Clip is a trust region relative to π_old for this step, not the KL to the SFT reference; you still add β·KL(π, π_ref), or many steps can walk far along directions the clip locally allowed. In language alignment the reward is almost always a single scalar from the reward model at the last token, so vanilla REINFORCE variance grows with length. TD residual δ_t = r_t + γV(s_{t+1}) − V(s_t), and GAE sets A_t = Σ_{l≥0}(γλ)^l δ_{t+l}: λ→0 is biased by V’s error and low variance; λ→1 is closer to the full return and high variance. λ around 0.95 (illustrative) is what spreads the terminal score onto earlier tokens. The four modules spend memory differently: π_θ needs activations, gradients, and an optimizer; π_ref only needs logprobs, no gradient; the reward model only scores a finished sample and can live on another device than the training step; V_φ is trained with MSE/Huber on GAE targets, often a scalar head initialized from the policy — a full sibling tower adds another trainable copy. Order-of-magnitude: BF16 weights are about 2 bytes/parameter for policy+value; Adam’s FP32 moments add about 8 bytes per trainable parameter, plus 4 more if you keep FP32 master weights. Reference+reward at full BF16 are roughly two more weight copies; the usual cuts are LoRA on the policy, a shared π/V backbone, and quantized or separately hosted ref/RM — not four full Adam states.

**Follow-ups:** If you drop the value network and use a per-prompt group mean as the baseline, which of the four towers can disappear and what generation cost replaces it; why clip is not a substitute for KL to π_ref; if the value head sits on the policy hidden state, how you stop value gradients from wrecking the LM head.

**Extended questions:**
- Write the four branches by sign of A and where r sits relative to 1±ε, and mark which branches have zero policy gradient.
- For a 512-token completion with reward only at EOS, sketch how A_t sits along positions at λ=0 versus λ=0.95.
- Rank four memory cuts: LoRA on the policy, 8-bit reference, shared π/V backbone, CPU-offload the reward model — which hits peak training memory versus tokens/s.

**Reasoning:** PPO wants a small step toward higher reward with controllable credit-assignment variance. Clip implements “this minibatch cannot step too far,” so when A>0 and r is already at the cap the gradient must stop. V removes variance from the absolute scale of the return; GAE removes variance from credit assignment under a delayed reward. The four towers are those formulas made concrete: two trainable with optimizers, two frozen forward-only. Split the memory bill by who needs Adam and who can be offloaded, not by averaging “an alignment algorithm” across four equal piles.

## ALIGN-006. PPO reward keeps climbing while human review finds longer, politer answers and no fewer factual errors. How do you tell the policy is gaming the reward model, and which side do you fix first?

**Answer:** Reward has decoupled from real preference: the policy is optimizing surface statistics the reward model likes—length, politeness, confidence, list formatting—not truth or task completion. Freeze the policy and compare length, boilerplate rate, and factual error rate before vs after RL. If reward rises and human win rate falls, roll back to a checkpoint instead of taking more steps. Then audit reward blind spots, retrain the reward with adversarial pairs and process or verifiable signals, and only then resume RL in small steps.

**Deep dive:** A single scalar on a full answer is easy to hijack with length, heading markup, and safety boilerplate that correlate with high scores in the training pairs. Diagnose with reward, KL to the reference, human or rule-based factual score, and mean output length side by side. Rising reward, rising KL, falling human score is hacking. A length penalty alone often shifts the exploit to another feature. More stable fixes: add “long and empty” vs “short and correct” pairs to the reward data; split heads for correctness, safety, and brevity with capped weights; use unit tests or a calculator as a hard reward where you can; trip a human-sample circuit breaker. Roll the policy back before you repair the reward so you do not keep climbing a compromised scalar.

**Follow-ups:** Why is a single scalar especially easy to game? How does process supervision reduce “last sentence right, middle fabricated”? How do you trip a breaker on an already-shipped policy without draining all traffic?

**Extended questions:**
- Build a batch of long, polite, factually wrong answers and check whether the current reward model scores them systematically high.
- When mixing verifiable and preference rewards, how do you stop a coding task from optimizing ugly solutions that merely pass tests?
- Which incidents does a dashboard that plots only reward miss?

**Reasoning:** The true objective is human preference; the reward model is a proxy. When the proxy and spot checks disagree, stop trusting that reward. Roll back to protect quality, then patch the exploited features or switch to a hard reward. Read whether reward, KL, human score, and length move together or against each other to see if optimization still tracks the real goal.

## ALIGN-007. The base model will continue a contract into longer clauses but will not obey “summarize in five bullets.” After SFT the format holds, yet the model prefers flattering long essays. What does each of the three stages maximize, and why can the third stage look only at “which one is better” instead of a full gold answer?

**Answer:** Pretraining maximizes next-token likelihood on raw unlabeled text and learns continuation, so a contract grows in clause-voice instead of following “five bullets.” Supervised fine-tuning maximizes the likelihood of demonstration answers given instructions, which writes in format and compliance — and also copies the courtesy and padding that dominate those demonstrations. Preference optimization maximizes the winner’s advantage over the loser under a comparison signal (an explicit reward or a direct policy loss). Raters need not write a perfect five-bullet answer; they only judge which completion is cleaner and less sycophantic. Comparing is cheaper than composing, so the third stage can live without new full demonstrations.

**Deep dive:** Data shapes differ: pretraining is on the order of 10¹¹–10¹³ tokens for contemporary large models (exact scale depends on the run); SFT is often 10³–10⁶ human or synthetic instruction pairs; preference data is an ordering among two or more completions for the same prompt. RLHF-style methods fit r(x,y) and then run PPO-like updates on r − β KL(π ∥ π_ref); DPO-style methods use the correspondence between the KL-constrained optimal policy and the reward and apply a classification loss on (y_w, y_l). SFT is not enough for a concrete reason: the mode of demonstration data is often “a long answer that looks diligent,” which is exactly what reinforces flattery and verbosity. If the third stage has neither comparisons nor an automatic checker, it has no objective. Boundary: if SFT systematically taught the wrong format, later preferences only pick the less-bad completion inside that format and cannot invent a structure they never saw; math and code with a ground truth fit verifiable rewards better than style comparisons alone.

**Follow-ups:** If you skip SFT and go from pretraining to preferences, will the policy still emit five bullets stably; if the KL coefficient is too high or too low, which way do the flattering essays return; if annotators always mark the shorter one as winner, will the third stage also cut the five necessary points.

**Extended questions:**
- The same prompts have both SFT demonstrations and preference pairs: SFT then preferences versus rewriting demonstrations into pairs and doing preferences only — how does format convergence differ?
- Pretraining already saw many “Summary:” headings. Why is that still not instruction following?
- If the third stage scores with an automatic rule (exactly five bullets) instead of human comparison, is it still preference optimization, and which signal is missing?

**Reasoning:** Align the three stages as objective → data shape → resulting behavior: continuation, imitation of demonstrations, moving probability mass by orderings. Use “a perfect answer is hard, a pairwise call is easy” to explain why the third stage needs no full gold text. Accept separately: instruction format appears after SFT, sycophancy/length drop after preferences, and a prompt set held out from the preference data to catch pair memorization.

## ALIGN-008. You can afford double annotation on only one thousand of twenty thousand comparison pairs; the rest will be scored by a judge model. How do you split “machine-ok” from “must be human,” and keep the judge from writing its blind spots into the policy?

**Answer:** Let the machine judge only dimensions whose spec is clear and checkable against a reference or a fact: parseable format, staying on topic, numbers taken from the given document. Value trade-offs, bodily and legal risk, discrimination, and outward legal commitments stay human, or at least get a much higher audit rate. Judge output is a weak label: calibrate on a gold set, and send low-confidence or disputed pairs back to people. Do not let the same weights be both the policy teacher and the only referee, or the judge’s length bias and politeness bias will be written into the policy.

**Deep dive:** Typical path: sample two replies for one prompt → the judge picks a winner from written principles or a rubric → those pairs train a reward model or a preference objective. Cost differs by about an order of magnitude: a human pair often takes minutes plus training; a machine judge can score in seconds, so twenty thousand pairs with only about a thousand double-labeled is common. The judge inherits its own training distribution: it prefers longer answers, polite filler, and wording that resembles itself, and it is weak on irony, culturally specific harm, and “sounds compliant while the steps are still there.” Calibration: hold out, for example, 200–500 pairs with human agreement and report agreement by dimension; format usually beats safety, and if safety falls below an acceptable bar that whole dimension goes back to humans. The judge and the trained policy should be different models, or at least different prompts and principle text, to avoid self-scoring. Boundary: “which write-up is better” is subjective; a machine judge collapses plural preferences into one scalar, so split dimensions instead of forcing a single ranking. RLAIF is not “no humans”: people still write the principles, the gold set, the audit rate, and the veto. After launch, fold new failure types into the gold set, or the judge goes stale as the policy distribution moves.

**Follow-ups:** If the judge and the policy are from the same family, how do they amplify length bias in both directions; with only a few dozen gold pairs, all easy right/wrong, would you still widen machine judging; when machine and human labels conflict, is that pair noise, a hard example, or a sign the principles are wrong.

**Extended questions:**
- List label sources and audit rates for format, fact, tone, and safety, and mark which dimension must never be majority-voted by a machine.
- If the judge is systematically looser than humans on refusing out-of-scope requests, what kind of overreach shows up first after a few more weeks of policy training?
- How would “machine–human agreement versus training step” tell you the judge is stale, instead of watching only the mean reward rise?

**Reasoning:** The constraints are labeling budget and asymmetric cost of a wrong label. Split machine versus human by “can the spec be checked as a rule” and “how bad is a miss,” then pin the judge’s blind spots with a gold set. The policy may eat only calibrated labels, so the judge and the policy cannot close a loop on each other.

## ALIGN-009. After preference alignment, refusal on harmful prompts rises but coding and math scores drop. How do you tell a real alignment tax from capability washed out by the data?

**Answer:** Split “refused what should be refused” from “refused benign work, or lost skills it used to have.” A real alignment tax is a small, explainable drop on allowed tasks while the safety boundary tightens. If the model starts refusing ordinary programming prompts, or solutions get shorter and accuracy collapses, the preference set is likely refusal-heavy, capability-light, or the reward head is scoring politeness and refusal. Plot safety and capability as a Pareto: if adding only safety pairs hurts capability, add capability-preserving pairs or split policies—do not pour more of the same mix.

**Deep dive:** Over-refusal is often counted as a safety win. Report harmful-prompt refusal, benign false-refusal, and absolute scores on code, math, and instruction following. If chosen answers are systematically shorter, more refusing, and more formulaic, the policy follows those surface features. Mitigations: put explicit “help when it is allowed” pairs in the preference data; keep an SFT reference on allowed domains and anchor with KL or a mixed loss; enforce safety with a classifier or rules so the generator does not learn “always refuse.” Switching to DPO-style objectives does not replace data mix. At serving time you can route: stricter policy on high-risk prompts, the capable model on tools and code.

**Follow-ups:** How do you build a false-refusal set of prompts that look sensitive but are benign? If raising KL restores capability and safety slides back, how do you pick the operating point? Why is a rising reward score not enough to call alignment healthy?

**Extended questions:**
- Draw a Pareto of refusal rate versus coding score and mark an operating point you would ship.
- If annotators are told “refuse when unsure,” how does that systematically distort the tax?
- How do you implement split refusal (for example medical advice vs writing a sort function) in both data and serving policy?

**Reasoning:** The safety floor cannot move down; capability regressions must be explained. Disaggregate metrics to kill “refuse everything” as fake alignment, then inspect label mix and chosen style against the product tasks. If more data or split policies close the gap, it is not a tax you must pay; only a leftover trade-off after both sides are optimized is an alignment tax. Gate releases on false-refusal and capability together.

## ALIGN-010. You cannot write a reward formula, but a person can tell which of two behaviors looks more like the goal. Using “pairwise compare short clips → fit a reward → run RL” on control tasks: what does that loop solve, and why does the policy start to go strange as soon as you stop collecting comparisons?

**Answer:** Some goals barely exist as a differentiable scalar: motion should “look skilled,” posture should “look natural,” behavior should “not game the spec.” People are bad at absolute scores and decent at saying which of two short trajectories is better. Fit a reward model to those comparisons (pairwise logistic: P(i ≻ j) rises with r_i − r_j), then run reinforcement learning on that r. The policy will search holes in r, so you must keep asking humans about newly generated trajectories. When comparison stops, you are optimizing a stale proxy, not the human’s current judgment.

**Deep dive:** This loop was used around 2017 on arcade-style games and simulated robot locomotion: humans labeled a small number of clips relative to total environment steps, and the agent still learned playable policies and motion styles that are hard to write as a reward. Pairwise beats a 1–5 score because people calibrate absolute scales poorly and agree more on which is better. The reason for interleaving is distribution shift: once the policy moves, new actions that old r never saw can get absurdly high scores — jitter farming, wedging into a simulator numeric seam. When the same loop later moved to language models, “clips” became two texts under one prompt and “the environment” became the prompt distribution; the structure stayed: compare → reward model → policy update → compare again. The risks moved too: style hacking, length hacking, harmful compliance in the reward model’s blind spots. Do not treat a once-fit offline r as “the human” forever; it is a regressor on one batch of labels.

**Follow-ups:** Clips that are too short lose policy context and clips that are too long people will not finish — how do you cut; if two annotators flip the same pair, does the reward model treat it as noise, an average, or a dropped pair; control tasks can reset the environment and resample, language tasks cannot “reset” — how do you refresh the prompt set when you add online comparisons.

**Extended questions:**
- Why does an absolute score on a single clip have higher variance than a pairwise call, and what fake scale does that push into the reward model?
- If comparisons come only from an early random policy and later dexterous motions were never labeled, how does r systematically down-rank truly better behavior?
- Moving the loop from “a few seconds of simulation” to “a few hundred tokens of answer,” how does human working-memory limit change sampling and presentation?

**Reasoning:** From “no trustworthy handwritten reward, but trustworthy pairwise calls,” you must learn r and then run RL; from “the policy will walk off r’s training distribution,” comparisons must continue online. The life-or-death check is whether r still agrees with humans on new trajectories after labeling stops — not whether the proxy score in the training environment is still rising.

## ALIGN-011. Safety annotators should not read attack samples at scale, but the product still has to cut harmful replies. If you write principles as executable clauses and let the model critique then rewrite, versus piling on more human pairwise comparisons, are you saving exposure or saving the standard itself? Which conflicts break first?

**Answer:** Written principles turn “harmless, honest, helpful” from a standard hidden in annotators’ heads into clauses you can review and edit. The model critiques its draft against those clauses, rewrites, then picks between two replies by the same principles, and those generated preferences drive later optimization. This principle-driven critique-and-rewrite loop is often called constitutional alignment. What you mainly save is how much attack content annotators must read, and the headcount of pairwise labeling—not the job of deciding what counts as harm. That judgment moves earlier, to the people who write principles and audit. When principles collide (be helpful vs refuse actionable dangerous steps), or when clauses are too coarse or only change tone, self-critique becomes surface compliance; a human comparison on the concrete case still catches more.

**Deep dive:** The flow is often two stages. Supervised stage: draft on an out-of-bounds prompt → critique clause by clause (should have refused, still listed steps, faked certainty) → rewrite → SFT on the rewrite. Preference stage: a model picks a winner by the principles, forming machine preferences for a reward model or preference optimization. Human pairwise standards live in the guide and in annotator disagreement, so changing the standard almost means relabeling; a principle method can change later labels by editing one executable clause, which is more transparent. Scale: principles should be a few dozen statements that map to an edit, not a manifesto; each should point to a visible action such as “delete steps / switch to refusal / demand a citation.” Boundary: if the model cannot see a class of harm, the critique step misses its own blind spot and machine preferences amplify base-model bias. Helpfulness is hard to compress into safety clauses; in practice harmlessness often goes to principles plus a machine judge, while “which explanation is more useful” stays with human preference. This does not cancel humans: principle authors, red teams, and auditors remain people; they just no longer read every attack sample. Principles and human comparison are not exclusive; high-risk prompts can still go to human review.

**Follow-ups:** When “be as helpful as possible” and “do not provide actionable dangerous steps” fire together, which clause must the critique satisfy first, and how do you write that as a stack rather than as slogans in parallel; if you generate labels only from principles and skip human preference entirely, what held-out set proves you are not amplifying base-model bias; after a company writes internal conduct into principles, who wins when those conflict with general harmlessness.

**Extended questions:**
- Write five executable principles, each tied to a concrete rewrite, not a value adjective.
- If self-critique only changes tone, not content (“I cannot give details” while the steps remain), how does training loss mislead you?
- How would the refusal-rate gap on a fixed prompt batch, before versus after a principle edit, show that behavior is principle-driven rather than just the base model’s temperament?

**Reasoning:** The goal is fewer harmful outputs and less annotator exposure; the constraint is that the standard must be reviewable and editable. Move judgment from “everyone sees a pair” to “a few people write principles + the model executes + humans audit.” Failure modes are colliding principles and weak self-evaluation, so accept the design on stacked principles and human audits, not on machine-preference accuracy alone.

## ALIGN-012. You only have a set of chosen/rejected pairs and a reference checkpoint. Under what conditions would you skip a standalone reward model and online sampling, and train a classification-style preference objective instead?

**Answer:** When the pairs already cover the prompt distribution you care about, the chosen/rejected gap is stable, and you do not yet need the policy to explore its own new outputs, you can skip both. Write the KL-constrained optimal policy as r(x,y) ∝ β log(π(y|x)/π_ref(y|x)), substitute into a pairwise preference likelihood, and you get a loss that only compares log-odds of the two answers. Training loads a trainable policy and a frozen reference—no on-policy generation, no separate scorer.

**Deep dive:** The loss raises chosen log-odds and lowers rejected log-odds relative to the reference. Large β stays close to the reference (smaller edits, safer general skills); small β edits harder and is more likely to damage them. Known failures: both answers’ log-probs fall and the model widens the gap by becoming generally less certain; a much longer chosen answer accumulates log-prob by length, so the model learns to ramble; prompts off the offline snapshot have no exploration signal. Variant losses change normalization or weaken the explicit reference; none of them change the fact that the data is a frozen snapshot. Math and code, where a program can judge correctness and the policy must roll out new traces, are a better fit for methods that still sample online.

**Follow-ups:** Why can we say this loss learns a reward implicitly without storing that reward as a network? How do you try orders of magnitude for β? If chosen is twice as long as rejected, which way does the gradient tilt? What signs show general capability is slipping after training?

**Extended questions:**
- Write the loss and mark what chosen, rejected, π_ref, and β do in the numerator and denominator.
- In the training logs, how do you tell “the model truly prefers chosen” from “both probabilities fell and only the gap grew”?
- If new human preferences arrive every week, how do you take small offline steps without rebuilding a full online sampling stack?

**Reasoning:** Starting from “maximize expected reward while staying close in KL,” the optimal policy is log-linear in the reward; substitute that reward into a pairwise comparison and online RL collapses to one classification pass. The closed form is valid only while the offline preferences still represent the distribution you want to improve. When that distribution moves, the closed form is not enough.

## ALIGN-013. What allows DPO to drop the extra trained reward network?
**Answer:** DPO uses the relationship between the optimal policy and the reward in KL-regularized preference optimization to turn pairwise preferences into a classification loss on the policy; standard offline DPO does not need to train an explicit reward model or run online rollouts.
**Deep dive:** It still depends on preference data, a reference policy, and hyperparameters; that is not the same as having no reward assumption.
**Follow-ups:** What if the preference data does not cover the deployment distribution? Add preference samples from the deployment setting and check generalization on a held-out test set; do not judge from training loss alone.
**Extended questions:**
- When the reference policy is far from the policy being trained, how do you diagnose whether DPO optimization is departing from the intended objective?
- When preference labels for the same question conflict, how do you distinguish annotation noise from genuine preference diversity?
**Reasoning:** First compare data coverage and training cost, then use an independent task set to check whether preference gains turn into product quality.

## ALIGN-014. The alignment box currently keeps four networks resident — policy, reference, reward, value — and samples live completions every step. After you switch to a classification-style loss on fixed preference pairs, which accidents disappear? When the model is already stronger than the old preference set, or the task can be scored automatically, why does that offline loss show false convergence first?

**Answer:** PPO-style preference RL keeps policy, reference, reward, and critic in memory, and also decodes online, estimates advantages, and tunes KL and clipping. Typical accidents are a gamed reward model, a lagging critic, sample/train desync, and collapse after one hyperparameter nudge. Direct preference optimization uses the closed-form link between the KL-constrained optimal policy and the reward, folds (y_w, y_l) into a logistic loss against the reference, and usually leaves only the policy plus a frozen reference — training looks like SFT. An offline loss can go very low on a fixed pair set and only means “this label batch was memorized,” not “better answers outside the set were found.” When the model has outgrown the old sampler, or math/code can score fresh samples with a checker, driving that loss down further overfits length and wording first; true solve rate stops moving.

**Deep dive:** Loss sketch: ℓ = −log σ( β [log π(y_w|x)/π_ref(y_w|x) − log π(y_l|x)/π_ref(y_l|x)] ). It removes the engineering surface of an explicit r, a critic, and per-step rollouts — not the preference assumption itself. Two concrete false-convergence mechanisms: (1) pairs came from a weaker policy or stale labels, the current π’s typical errors are no longer in the set, and gradients only push on old mistakes; (2) on verifiable tasks, offline pairs do not cover new solutions, while online methods can generate each step, score with rules or tests, and update from in-group relative advantage (no critic required). The middle path is iterative: resample from the current policy, relabel or auto-score, and keep running the classification loss on new pairs. Boundary: a fixed few-tens-of-thousands of high-quality pairs, an open-ended voice task, and no cheap checker favor offline; when you need exploration or have an automatic judge, spend the rollout budget again. Do not use train loss or win rate on the old pairs as a ship gate.

```python
# logits = beta * ((lp_w - lp_ref_w) - (lp_l - lp_ref_l))
# loss = -logsigmoid(logits)
```

**Follow-ups:** Dropping only the critic and keeping an online reward, versus dropping all four extras for pure offline — what memory and which failure modes leave in each case; win rate on old pairs is 70% but hidden-item accuracy is flat — do you split length, wording, or solution steps; if iterative resampling does not change annotators, will first-round bias amplify.

**Extended questions:**
- The reference is frozen at SFT and the policy has already moved far — what happens if you keep the original β on the logistic loss?
- Two completions for the same prompt are almost equally good, but you force a winner: what noise does that inject into the offline loss?
- For code with unit tests, why might you take offline preferences first for a safe voice, then online verifiable reward for correctness?

**Reasoning:** List every moving part on the PPO loop that can fail alone, then see which parts the closed-form loss deletes, leaving data coverage as the single point of failure. When coverage lags the current policy, or a cheaper judge exists for new samples, a healthy offline loss is the false-convergence signal. Accept on task accuracy on fresh samples, length distribution, and a safety regression — not classification accuracy on the old preference pairs.

## ALIGN-015. 7B preference tuning must fit one 24GB GPU. Vanilla DPO still wants a frozen reference resident, tight even with LoRA. Putting NLL on chosen and an odds ratio of chosen versus rejected in one loss, with no reference loaded—when is that enough? Without a KL anchor, how do over-refusal and length collapse show up, and what regression gates do you set?

**Answer:** This is SFT (NLL on the winner only) plus an odds ratio of winner versus loser in a single objective, so the graph keeps only a trainable policy—on 24GB usually cheaper than “policy + reference” by one 7B-class forward. Use it first when pairs share the SFT domain and “clearly better than SFT” is enough, not “stay glued to a strong reference.” With no reference KL the policy can walk far from the base: over-refusal on benign prompts, length collapse to tiny or huge, dropped tool format. Regression must measure KL to frozen SFT **offline** (not in the train graph), refusal, length, and general probes—not only that this loss fell.

**Deep dive:** Vanilla DPO’s logistic term contains `log π − log π_ref`, so each step needs frozen-reference logprobs; even if LoRA trains one copy, the reference forward plus KV can still fill 24GB. An odds-ratio objective does not subtract a reference: it compares odds of π(y_w|x) and π(y_l|x) on the same prompt (in practice a sigmoid of sequence-mean logprobs); the full loss is −log π(y_w|x) plus λ times that odds-ratio term. Large λ looks like pure preference classification; small λ looks like imitating winners. What you drop is reference residency and on-graph KL, **not** the preference assumption. Enough when chosen/rejected gaps are clear, coverage is your ship distribution, the card cannot host a second forward, and the product accepts “stop a bit above SFT.” Not enough for tool calling or math that must stay near a strong SFT format, or when the two completions already have similar likelihood so NLL drowns the odds term and the model only copies winner length. Failures without a KL anchor look like overfitting winner style, not DPO’s “get generally less certain to widen the gap”: a few safety winners amplify refusal templates; length follows winners—long winners → longer, short refusals → shorter. Gates (illustrative): approximate KL or token-logprob gap quantiles versus frozen SFT on a shared prompt set; benign refusal must not exceed SFT by more than an agreed delta; median length inside an agreed band around SFT; tool JSON parse rate and short math must not sit below SFT. On a red line, return to referenced DPO (bigger card, or quantize/offload the reference) or shrink λ and mix more SFT. Do not advertise “one fewer model loaded” as more advanced alignment; it is an objective rewrite under a memory cap.

**Follow-ups:** If you raise λ until only the odds term remains and drop NLL, does over-refusal get lighter or heavier; once 4-bit offload lets DPO fit 24GB, do you still want the no-reference objective; when every winner is a long refusal template, how does the no-reference objective lock length faster than DPO.

**Extended questions:**
- Write “NLL(winner) + λ · odds-ratio” versus DPO’s `β(logπ−logπ_ref)`: which term is resident, which is the leash away from the base.
- How do offline KL / refusal / length plots prove the policy left the acceptable band while train loss still improved?
- After a no-reference run, if you DPO back toward an SFT reference, do you sweep β large-to-small or the reverse so one step does not explode?

**Reasoning:** Finish a preference update on 24GB. Vanilla DPO’s reference forward can dwarf the LoRA add-on, and without KL the policy follows winner refusal and length. Combine NLL and odds ratio on one tower to drop the reference, then leash with offline KL plus refusal/length/probes. Accept on those gates, not on train loss or win rate on old pairs.

## ALIGN-016. The policy must raise both solve rate and explanation readability. Which loss slice should unit tests or answer checks own, and which should a learned reward own? When you mix them, which side gets reward-hacked first?

**Answer:** Attach verifiable reward to the automatically checkable end: final answer match, code passing hidden tests, output parseable. That is the slice RL with verifiable rewards (RLVR) should own. Attach a learned reward only to parts with no single correct answer: whether the explanation is clear, whether the tone is appropriate, whether it is padding. If you add the two uncalibrated, hacking almost always appears first on the learned side—longer answers, confident filler, repeating “let’s go step by step”—because that reward is continuous and style-manipulable. A verifier is a hard threshold; unless the check itself is leaky, style cannot buy correctness.

**Deep dive:** One training step can be: sample, for example, 8–16 replies per problem → the verifier assigns 0/1 or a parseable partial score → the learned reward scores readability only on replies that already passed, or enters as a clearly smaller second term. Adding a continuous readability score directly to 0/1 correctness lets the smooth term drown the sparse one, and the policy trades solving for prettier write-ups. Scale intuition: if a problem is all-correct or all-wrong in a batch, verifier variance is zero and only the learned reward still supplies gradient, so the model writes elegant explanations on problems it already failed. Verifiable reward is the more stable choice when an objective check exists, the checker is hard to game by editing tests or hard-coding answers, and you need large-scale online sampling rather than collected human preferences. A learned reward is still needed for open-ended quality, safety and helpfulness, and explanation style. Boundary: an overly strict answer parser (`1/2` vs `0.5` counted wrong) looks like sparse reward but is false rejection; tests that miss inputs let a code policy memorize answers or rewrite asserts. Do not treat verifiable reward as a more advanced reward model—it is just a reward written as a program. When mixing, report hidden accuracy and length-controlled readability separately; never watch only one mixed scalar.

**Follow-ups:** If the answer passes but the derivation is wrong (right conclusion, wrong process), do you give positive reward or split process from outcome; if the learned reward turns on only after verification, will the model stop writing clearly on hard problems; when train reward rises and hidden tests fall, do you inspect verifier bugs and visible-test leakage first, or the learning rate.

**Extended questions:**
- Design weighting and normalization for the two reward channels so correctness and readability cannot drown each other.
- If the model rewrites tests into a tautology inside the code environment, is that a verifier-design bug or a sandbox-isolation bug?
- When open chat has no program verifier, what new hacking surface appears if you force another model to act as a “verifiable reward”?

**Reasoning:** Split reward channels by “can this be checked objectively,” then rank hacking difficulty: a continuous, style-manipulable learned reward is exploited first. Accept each side on hidden tests and length-controlled readability, not on an uncalibrated sum.

## ALIGN-017. Where does the reward come from and what bounds its quality, when you set RLVR against RLHF driven by human pairwise judgments?
**Answer:** RLVR supplies rewards from verifiable outcomes, such as math answers or code tests; preference-based RLHF typically trains a reward model from human comparisons. Verifier reliability sets the ceiling of the former; preference-label and reward-model error affect the latter.
**Deep dive:** Passing a limited test is not the same as program correctness; you need hidden tests, resource limits, and reward audits.
**Follow-ups:** What does it mean if the reward rises while hidden-test scores fall? The policy may be exploiting a verifier hole or overfitting visible tests; audit the reward and confirm with an independent eval instead of simply continuing to train.
**Extended questions:**
- How should a code-reward verifier handle timeouts, randomness, and incomplete test coverage?
- When math answers differ in format but are semantically equivalent, how do you reduce false rejections by the verifier?
**Reasoning:** Validate the scorer first, then optimize the policy; the reward is a proxy for task quality, not quality itself.

## ALIGN-018. You sample 8 solutions per math problem and score only correct/incorrect. Why use the in-group mean and standard deviation as the advantage instead of training a value network? If all 8 are right or all 8 are wrong, does that problem still produce a gradient?

**Answer:** The 8 samples share the unknown “how hard is this problem, how well does the current policy do,” so the group mean is an empirical baseline for that prompt and the group standard deviation rescales 0/1 scores across problems. After A_i = (r_i − mean)/std you only reinforce traces that are better inside the group, so you do not need a value net to fit absolute V(prompt). If all 8 rewards are identical, the standard deviation is 0 and every advantage is 0: that problem contributes nothing to the policy gradient.

**Deep dive:** The update skeleton is still a proximal policy gradient: sample under the old policy, form a clipped probability ratio, and add a KL to a reference so the model does not leave already-aligned behavior just to farm correctness. Dropping the value net is paid for by rolling out a group per prompt; generation cost scales roughly with group size G (often in the 4–16 range, set by memory and problem difficulty). Verifiable rewards (numeric match, tests passing) fit well because in-group scores are comparable and low-noise. All-correct and all-wrong are information-theoretic dead zones: too-easy or too-hard items should be down-weighted or replaced; implementations should skip zero-variance groups to avoid division by zero. The grader must run in an environment the model cannot edit, or the policy will delete tests and rewrite assertions.

**Follow-ups:** As G grows, how do you trade baseline variance against the generation bill? Can the KL term be computed only relative to the group? If you drop clipping and keep only the group-relative baseline, how does training shake? If exactly one of eight is correct, is the update too sparse?

**Extended questions:**
- Compose a code-task reward from compile, unit tests, timeouts, and style so that “delete the tests” cannot score full marks.
- How do you monitor the fraction of zero-variance groups and add harder or easier items from that signal?
- If you replace the on-the-spot group mean with a historical moving average for that problem, do you still need a full G samples every time?

**Reasoning:** A value network estimates V(prompt); the mean of G rewards on that same prompt is already an unbiased, high-variance estimate of the same quantity. Once the samples are in hand, training a same-size net is duplicate work. Identical rewards mean there is no relative ranking and the estimated variance is zero, so the gradient should vanish.

## ALIGN-019. Against PPO, which piece of machinery does GRPO throw away, and which new bill shows up?
**Answer:** GRPO constructs relative advantages from a group of candidate rewards for the same question and usually does not need a separate value model. It reduces value-network overhead, but still needs multi-candidate rollouts, reward computation, and policy updates.
**Deep dive:** Having no critic is not the same as having no reference policy, KL constraint, or online sampling.
**Follow-ups:** How does a larger group size affect GPU memory, variance, and throughput? It raises candidate-generation and scoring cost; the statistical signal may improve, but the gain depends on candidate correlation and scheduling.
**Extended questions:**
- When comparing PPO and GRPO resource cost, how should you account for the training stage and the rollout stage separately?
- When candidates in the same group are highly similar, why may increasing the sample count yield limited gain?
**Reasoning:** Account for training cost and generation cost separately; savings from dropping the value model do not offset all sampling cost.

## ALIGN-020. If every completion in a GRPO group gets the same reward, what happens to the training signal?
**Answer:** Advantages that are centered by the group mean become zero, so there is no reward-gradient signal that distinguishes those candidates; other loss terms such as KL can still produce gradients.
**Deep dive:** Check the all-correct and all-wrong rates, the reward standard deviation, and the epsilon and normalization used in the implementation.
**Follow-ups:** How do you choose training items that are neither all-correct nor all-wrong? Stratify sampling by the current policy's success rate, and keep validation sets of mixed difficulty so you do not only optimize items that easily produce a gradient.
**Extended questions:**
- When the reward standard deviation is near zero, how does the epsilon in the normalization implementation affect numerical stability?
- How do you distinguish "the item is too hard, so every answer is wrong" from "the reward parser failed, so every reward is zero"?
**Reasoning:** First check whether the reward is broken, then adjust difficulty and sampling; do not misdiagnose a zero signal as a learning-rate problem.

## ALIGN-021. Which kinds of tasks are a better match for process rewards that score intermediate steps, and which for outcome rewards that score only the finished product?
**Answer:** Outcome rewards score the final product; process rewards score intermediate steps and can give a finer-grained learning or search signal. Process labels cost more, and they can also wrongly penalize a correct but different solution.
**Deep dive:** Process rewards cannot replace a final-correctness check, and you especially need to keep the model from catering to the scorer's wording.
**Follow-ups:** How should you score a correct final answer whose intermediate rationale is wrong? The outcome metric can count as correct; the process metric should mark the defect. Do not merge the two into a single unexplained pass label.
**Extended questions:**
- How can process rewards avoid accepting only the reference solution and wrongly penalizing a valid alternative derivation?
- How does different step granularity affect process-annotation cost and reward aggregation?
**Reasoning:** Keep process usefulness and outcome correctness separate, and set the weights by the real cost of each kind of error.

## ALIGN-022. Beyond the generator, what tests would you run on the verifier used for reasoning?
**Answer:** Build known-correct, known-wrong, malformed, and adversarial answers for the verifier, and measure false-accept and false-reject rates; then check whether the answers selected by the verifier improve under an independent standard.
**Deep dive:** False accepts can be exploited repeatedly by the policy; the verifier evaluation set should be isolated from the training reward samples.
**Follow-ups:** How do you detect that the verifier prefers verbose answers? Construct content-equivalent pairs of different lengths, check ranking changes, and calibrate with human labels.
**Extended questions:**
- When false accepts and false rejects have different costs at deployment, how should you choose the verifier threshold?
- After the generation model keeps adapting to the verifier, how do you detect that verifier performance is degrading as the distribution shifts?
**Reasoning:** Control content, length, and wording so you isolate quality judgment from surface preference.

## ALIGN-023. How can a bias toward longer text be kept from looking like a real quality jump once you are in post-training?
**Answer:** Report raw win rate, the length distribution, and task accuracy under the same output budget separately; run paired tests of long and short answers of comparable quality, and calibrate the preference-annotation rules.
**Deep dive:** Do not simply reward short answers; necessary explanation and irrelevant verbosity should be kept apart.
**Follow-ups:** Can a length cutoff turn a correct solution into a failed sample? Yes. Truncation can remove necessary steps or the answer, so distinguish deliberate brevity from budget exhaustion.
**Extended questions:**
- How should a preference-annotation spec distinguish necessary explanation from irrelevant repetition, so as to reduce length-as-proxy preference?
- When comparing models under the same token cap, how do you report both actual consumption and the truncation rate?
**Reasoning:** Treat length as a controlled variable and a cost metric, rather than as a quality label itself.

## ALIGN-024. Some say a reasoner needs neither a pretraining corpus nor extra data. Does DeepSeek-R1-Zero actually support that claim?
**Answer:** No. R1-Zero starts from an already pretrained base and skips the supervised fine-tuning stage before RL; RL still needs problems and a reward signal. R1 then introduces cold-start data and multi-stage training.
**Deep dive:** Distinguish pretraining, cold-start SFT, and RL; do not generalize a specific experiment into a necessary or sufficient condition for all models.
**Follow-ups:** Why do readability and language mixing still need separate evaluation? A correct task answer does not mean interaction quality is acceptable; math scores do not cover language consistency or usability.
**Extended questions:**
- When comparing R1-Zero with a cold-start recipe, how do you control the base model, problem distribution, and RL budget?
- Why must "no SFT before RL" not be read as "the model never used human-produced data"?
**Reasoning:** Comparative experiments show the role of each stage; they do not show that training data can be dropped entirely.

## ALIGN-025. You already have an SFT policy and a Bradley-Terry reward model (or a unit-test verifier for code). The proposal is to sample N=8–64 completions per prompt offline, keep the best, and SFT on the winners. How does Best-of-N / rejection-sampling fine-tuning differ from online PPO, GRPO, and offline DPO in the compute graph, exploration, and where it plateaus; how do N and temperature interact; what happens when long flattery hacks the reward; and if scores are roughly i.i.d. Gaussian, by how many σ does Best-of-N lift the expected maximum?

**Answer:** Best-of-N / rejection-sampling fine-tuning is a two-stage pipeline, and the reward never enters the backward graph. A frozen SFT policy samples N completions per prompt, a frozen reward model or verifier scores them, the argmax is kept, and ordinary cross-entropy is applied to the winner's response tokens. There is no value network, no clipped probability ratio, and no gradient into the reward model. Online PPO and GRPO sample from the current policy at every step and send the reward back through an advantage. Offline DPO consumes a fixed chosen/rejected pair and a loss against the reference policy's log probabilities; it does not sample during the update. Exploration happens only in that one sampling pass. Too low a temperature and the N draws are near-duplicates, so the maximum barely moves. Too high a temperature and the maximum is more likely to land on a reward exploit than on a more correct answer. The plateau has two layers. Under an i.i.d. Gaussian order statistic, raising N from 8 to 64 adds only about 0.92σ to the expected maximum while multiplying the samples by 8. On the support, a correct answer the SFT policy cannot emit is still absent at large N. If length and flattery are mixed into the score, Best-of-N picks the extreme, so long flattering replies become winners out of proportion, and the following pure SFT has no KL to pull the student back.

**Deep dive:** Compute the Gaussian lift with the assumption in view. If the N scores are i.i.d. normal with mean μ and standard deviation σ, the expected maximum is μ + σ·E[Z_{(N)}] for a standard normal Z. Numerical integration of the density gives E[Z_{(8)}]≈1.42 and E[Z_{(64)}]≈2.34. Best-of-8 lifts the reward mean by about 1.42σ, Best-of-64 by about 2.34σ, and the step from 8 to 64 buys about 0.92σ more. Blom's order-statistic approximation is Φ⁻¹((N−α)/(N−2α+1)), with α≈0.375 for the normal. For N=8, (8−0.375)/(8−0.75+1)=7.625/8.25≈0.924 and Φ⁻¹ is about 1.43; for N=64 it is about 2.34. That matches the integral closely enough for a whiteboard. Do not substitute √(2 ln N) for the expectation: at N=8 it is about 2.04, which is a scale for the maximum, above E[max]≈1.42. The independence assumption dies as temperature approaches 0. The N draws collapse to one deterministic sample, E[max] degenerates to the score of that single deterministic sample, and the extra N−1 forwards are waste.

A verifier is not this Gaussian. If each sample passes the unit tests with probability p=0.05, independently, the chance of at least one pass is 1−(1−p)^N: about 0.34 at N=8, 0.81 at N=32, and 0.96 at N=64. Here N buys coverage of a rare hit. At p=0.01 the same formula gives about 0.077 at N=8 and about 0.47 at N=64; an eightfold increase in samples still leaves about half the prompts with no pass. When p is near 0 the curve is flat. Change the policy or the prompt before raising N from 64 to 256.

Keep only the differences that choose a method, not a rewrite of the loss algebra. PPO is online: sample from the current policy, score with the reward model, form advantages with a value head and GAE, then a clipped probability ratio and a KL to the reference. Exploration moves with the current policy. GRPO is online as well and uses the mean and standard deviation inside a group of samples as the advantage, dropping the value head; a group that is all correct or all wrong contributes no advantage. DPO is offline, needs a loser, does not sample during the update, and anchors to the reference log probabilities. Best-of-N throws away the N−1 losers. Unless you also pair the winner with the runner-up, the ranking never enters DPO. Best-of-N SFT keeps the winner only. The anchor is "looks like the winner." There is no KL, the distribution gets sharper than the sampler, and a bias in the reward is amplified.

Choose temperature and N together. Raising temperature increases the variance of a single score, so the order-statistic maximum rises, while the mean of a single draw often falls. The high-score tail is also where exploits live: extra length, repeated courtesy, a special case aimed at a visible test. Keep temperature as low as diversity allows. A chat reward model is often tried between 0.7 and 1.0; a code verifier can go higher because the target is a rare pass, not the peak of a smooth score. Log four numbers per prompt: the mean of the N scores, the max, the gap from max to second, and the length. A winner with a huge gap and a huge length is an exploit candidate and stays out of SFT.

Long flattery hacks the loop because the selector uses the maximum. If a Bradley-Terry reward carries a small preference for length or courtesy from the human comparisons, the extreme amplifies it. Best-of-N is not using the mean of the reward, which is the region where a preference model is less wild. The following SFT fits those winners at full weight, without PPO's KL or clip, and the student can like long courtesy more than the original sample pool did. Put the filters in the pipeline: subtract a length baseline (regression or bins) before the argmax; cap the response; require a check that does not use the reward model (a factual spot-check or a hidden unit test); drop samples whose log probability under the reference policy is too low. That floor is the "rejection" in rejection sampling; keeping the max does not install a KL by itself. Mix in a slice of ordinary SFT data so the mode is not only flattery. The code analogue is hacking the public tests: print the expected string, or special-case a public input. Hidden tests stay out of the selector.

Past the first plateau, the only way up is to sample again from the new policy and filter again: iterated rejection sampling. The second round is usually sharper, and the original 1.42σ does not carry over. With no new source of exploration, the second round mostly writes the reward model's quirks into the mode. Stop there, or move to an online update that has a KL, instead of multiplying N by four.

Accept on two places at once: reward or pass rate on the selected set beats a single sample at the same temperature, and checks the reward model never saw do not get worse (hidden tests, human factual review, preferences matched on length). Reporting only the selected-set reward is permission to grade the reward model with its own selector.

**Follow-ups:** Temperature goes from 0.2 to 1.0, Best-of-8's reward maximum rises, and the hidden-test pass rate falls — which one do you trust? How does pairing the runner-up as DPO's rejected differ from SFT on the winner alone, in how hard flattery is to resist? If all N code samples fail the tests, do you drop the prompt, resample colder, or SFT the one that looks least crashed?

**Extended questions:**
- Under the i.i.d. normal assumption, compare the expected lift at N=8 and N=64, and say why the comparison dies as temperature approaches 0.
- At p=0.05, what is P(at least one unit-test pass) for N=8 and N=64? At p=0.01, is it still worth raising N?
- Write three discard rules: length residual, log probability under the reference policy, and a hidden test. Which one specifically blocks long flattery?

**Reasoning:** The goal is one offline filter that moves SFT data into the high-score region of the current policy. The constraints are a biased reward, a limited sampling support, and an update graph with no trust region. Keep the graph as sample, score, likelihood on the winner. Use a normal order statistic for the marginal value of N, use temperature so the samples are not copies, and use a length baseline plus a hidden check to cut exploits at the maximum. N saturates first. After that, switch to an online method with a KL instead of stacking more samples.

## ALIGN-026. In RLHF or GRPO you want to keep the policy π_θ close to a reference model π_ref, but you only have tokens sampled from π_θ itself. With r = π_ref/π_θ, consider three single-sample KL estimators k1 = −log r, k2 = ½(log r)², and k3 = (r − 1) − log r. Which are unbiased, which can go negative, and which has more variance? Why is the gradient you get when one of them is a penalty inside the reward different from the gradient you get when it is added to the loss and left to autograd?

**Answer:** Let q = π_θ and p = π_ref, with samples x ~ q; the target is the reverse KL(q‖p) = E_q[log(q/p)]. k1 = log(q/p) has expectation exactly KL, so it is unbiased; but a single sample can be negative (whenever π_θ gives a token less probability than the reference), and its variance is large. k2 = ½(log r)² is always non-negative and low-variance, but biased: its expectation matches KL only to second order when q and p are close. For k3 = (r − 1) − log r: since E_q[r] = Σ_x p(x) = 1, E_q[r − 1] = 0, so E[k3] = E[k1] = KL and it is unbiased too; and since x − 1 − log x ≥ 0, every sample is non-negative and its variance is usually lower than k1's. A four-token toy: q = [0.5, 0.3, 0.15, 0.05], p uniform, true KL ≈ 0.2442. k1 has mean 0.2442, std 0.5994, minimum −1.6094; k2 has mean 0.2094 (about 14% low), std 0.2674; k3 has mean 0.2442, std 0.4985, but hits 2.3906 on the token where q is only 0.05. Gradients must be treated separately. As a penalty in the reward optimized by policy gradient, each estimator is estimating the value of KL, and for k1 the expected gradient is exactly the reverse-KL gradient. When k2 or k3 is used as the reward, the expected policy gradient under on-policy samples from π_θ is not the reverse-KL gradient; only k1's is. Put directly into the loss with the samples treated as constants, things change: k1's expected gradient is 0, k2 gives the gradient of the reverse KL(q‖p), and k3 gives the gradient of the forward KL(p‖q). GRPO, introduced with DeepSeekMath (2024), writes exactly the k3 form into the loss.

**Deep dive:** Lay out the estimates first (all values are exact for the q and p above, not sampled):

| Estimator | Value per token | Mean | Std | Unbiased | Can be negative |
|---|---|---:|---:|---|---|
| k1 = −log r | 0.6931, 0.1823, −0.5108, −1.6094 | 0.2442 | 0.5994 | yes | yes |
| k2 = ½(log r)² | 0.2402, 0.0166, 0.1305, 1.2951 | 0.2094 | 0.2674 | no | no |
| k3 = (r−1) − log r | 0.1931, 0.0157, 0.1558, 2.3906 | 0.2442 | 0.4985 | yes | no |

The forward KL(p‖q) in this example is 0.3112, different from the reverse 0.2442; the gradient results below are about telling these two apart.

The gradients can be derived directly or checked numerically. With the samples treated as constants (stop-gradient on the sampling distribution): ∇k1 = ∇log q and E_q[∇log q] = 0; ∇k2 = log(q/p)·∇log q, whose expectation is exactly ∇KL(q‖p); ∇k3 = (1 − r)·∇log q, whose expectation is E_q[∇log q] − Σ_x p(x)∇log q(x) = ∇[−E_p log q] = ∇KL(p‖q). The code below uses finite differences on softmax logits and asserts all three:

```python
import numpy as np
p = np.array([0.25, 0.25, 0.25, 0.25])     # reference policy
theta = np.log(np.array([0.5, 0.3, 0.15, 0.05]))
soft = lambda t: np.exp(t - t.max()) / np.exp(t - t.max()).sum()
def surrogate(t, which, q_sample):
    q = soft(t); lr = np.log(p / q); r = p / q
    k = {"k1": -lr, "k2": 0.5 * lr**2, "k3": (r - 1) - lr}[which]
    return float(q_sample @ k)             # samples drawn from a frozen q
def num_grad(f, t, eps=1e-6):
    g = np.zeros_like(t)
    for i in range(len(t)):
        e = np.zeros_like(t); e[i] = eps
        g[i] = (f(t + e) - f(t - e)) / (2 * eps)
    return g
q0 = soft(theta)
rev = num_grad(lambda t: float(soft(t) @ np.log(soft(t) / p)), theta)   # grad KL(q||p)
fwd = num_grad(lambda t: float(p @ np.log(p / soft(t))), theta)         # grad KL(p||q)
g2 = num_grad(lambda t: surrogate(t, "k2", q0), theta)
g3 = num_grad(lambda t: surrogate(t, "k3", q0), theta)
g1 = num_grad(lambda t: surrogate(t, "k1", q0), theta)
assert np.allclose(g2, rev, atol=1e-6)     # k2 as a loss -> reverse-KL gradient
assert np.allclose(g3, fwd, atol=1e-6)     # k3 as a loss -> forward-KL gradient
assert np.allclose(g1, 0, atol=1e-6)       # k1 as a loss -> zero in expectation
print("ok")
```

This has three engineering consequences. First, "k3 is unbiased, non-negative, and low-variance" is about estimating the value of KL; it suits monitoring curves and reward penalties, and it does not by itself guarantee the gradient direction when used as a loss. Second, adding k3 directly to the loss minimizes the forward KL in expectation: forward KL tends to cover the regions where the reference has probability and pulls π_θ back toward tokens the reference keeps; reverse KL tends to say "do not go where the reference disagrees." The two differ little when q≈p and more the further apart they are. Third, k1 used directly as a loss imposes no constraint in expectation, only noise; the InstructGPT (2022) style puts −β·log(π_θ/π_ref) into the per-token reward and then runs policy gradient, and that path is what corresponds to the reverse KL.

Watch k3's tail too: r = π_ref/π_θ grows when π_θ pushes a reference-approved token very low, k3 grows roughly linearly in r, and an occasional large value can dominate that token's loss. Common stabilizers are computing in log space, clipping log r, and logging both the mean and a high quantile of the KL estimate. If training is off-policy (samples from an older policy), you also need importance ratios before the expectation arguments above hold.

Keep the sequence level separate too: the KL of a whole response is the sum of per-token log ratios; computing k3 per token and summing is not the same quantity as k3 on the whole-sequence ratio, although both have the sequence KL as their expectation.

**Follow-ups:** If you want k3's low variance but the reverse-KL gradient, how should the loss be written? After raising β the reward stops improving; how do you tell whether the KL term is too strong or the estimator is too noisy? When old off-policy samples are reused for several epochs, what corrections does the KL term need?

**Extended questions:**
- Using the four tokens in the table, compute by hand why k3 is 2.3906 on the q = 0.05 token, and explain what such tokens mean during training.
- Prove x − 1 − log x ≥ 0 and explain what the equality condition means for KL estimation.
- Under the same GRPO config, if you move the KL term from the loss into the reward, how do you expect training dynamics to change, and which curves do you monitor?

**Reasoning:** Separate two questions first: estimating the value of KL, and taking the gradient of KL. For the value, look at bias and variance: k3 is both unbiased and non-negative, k2 is biased but the most stable, k1 is unbiased but noisy. For the gradient, check what autograd actually differentiates: once the sampling distribution is a constant, k2 maps to reverse KL, k3 to forward KL, and k1 does nothing in expectation. So decide the direction of the constraint before choosing an estimator, then decide whether KL lives in the reward or the loss, and confirm with a small numerical check that the gradient is the one you meant.

## ALIGN-027. An online assistant receives many user thumbs-up and thumbs-down every day, but there are almost never two paired answers for the same prompt, so the chosen/rejected pairs that DPO needs cannot be built. KTO (Ethayarajh et al., 2024) uses only a binary signal of whether an answer is desirable or undesirable. How does its loss treat desirable and undesirable examples? What is the reference point z0, and how is it estimated in practice? If the ratio of desirable to undesirable examples is 1:10, how should λ_D and λ_U be set? Let β = 0.5 and z0 = 0.5, with sequence log-probabilities as follows: desirable example A, policy −20.0 and reference −21.0; undesirable example B, policy −30.0 and reference −27.0; desirable example C, policy −22.5 and reference −21.0. What are the implicit reward and the loss of each example (all λ = 1)?

**Answer:** KTO treats each example on its own as "desirable" or "undesirable" and does not need paired answers for the same prompt. The implicit reward is the same as in DPO, r_θ(x, y) = log π_θ(y|x) − log π_ref(y|x). The reference point z0 is the KL between the policy and the reference model, KL(π_θ(y′|x) ‖ π_ref(y′|x)), which says how far the current model has moved from the reference on average. The value of a desirable example is λ_D·σ(β(r_θ − z0)), the value of an undesirable example is λ_U·σ(β(z0 − r_θ)), and the loss is λ_y − v(x, y). So desirable examples are pushed to have r_θ above the reference point, and undesirable ones to have r_θ below it; the sigmoid makes gains diminish once the reward is far from the reference point, matching the diminishing sensitivity in prospect theory. Estimating z0 as defined would require sampling from π_θ to estimate the KL, which is slow. In practice, outputs within the same micro-batch are shifted to form mismatched pairs such as (x1, y2), (x2, y3), and max(0, average of log(π_θ(y_j|x_i)/π_ref(y_j|x_i))) is used as a z0 shared by the whole micro-batch; this is a biased but convenient estimate and costs one extra forward pass. The paper recommends that λ_D·n_D/(λ_U·n_U) lie in [1, 3/2], where n_D and n_U are the numbers of desirable and undesirable examples; at 1:10, with λ_U = 1, λ_D is in [10, 15]. Numbers: for A, r = −20.0 − (−21.0) = 1.0, and the loss is 1 − σ(0.5×(1.0 − 0.5)) = 1 − σ(0.25) ≈ 0.4378; for B, r = −30.0 − (−27.0) = −3.0, and the loss is 1 − σ(0.5×(0.5 − (−3.0))) = 1 − σ(1.75) ≈ 0.1480; for C, r = −22.5 − (−21.0) = −1.5, and although it is desirable, its implicit reward is below the reference point, so the loss is 1 − σ(0.5×(−1.5 − 0.5)) = 1 − σ(−1.0) ≈ 0.7311.

**Deep dive:** The three examples can be computed directly:

```python
import math
def sigmoid(z): return 1 / (1 + math.exp(-z))
def kto_loss(lp_policy, lp_ref, desirable, beta=0.5, z0=0.5, lam=1.0):
    r = lp_policy - lp_ref
    v = sigmoid(beta * (r - z0)) if desirable else sigmoid(beta * (z0 - r))
    return r, lam - lam * v
for name, lp, lr, des in (("A", -20.0, -21.0, True), ("B", -30.0, -27.0, False), ("C", -22.5, -21.0, True)):
    r, loss = kto_loss(lp, lr, des)
    print(name, "r =", r, "loss =", round(loss, 4))
assert kto_loss(-20.0, -21.0, True)[1] < kto_loss(-22.5, -21.0, True)[1]
```

Output: A has r = 1.0 and loss about 0.4378; B has r = −3.0 and loss about 0.1480; C has r = −1.5 and loss about 0.7311. C shows that "labeled desirable" does not mean "small loss": its policy probability is lower than the reference, and its loss is even larger than that of the undesirable example B.

The difference from DPO is in the form of the data, not only the formula. Each DPO term is the difference between chosen and rejected answers to the same prompt and optimizes their relative margin; each KTO term has only one answer and uses the reference point to judge whether it is good or bad relative to the "average drift." So online logs such as thumbs-up, thumbs-down, or human review pass/fail can be used directly, without generating and labeling another answer for each prompt. The paper splits n preference pairs into 2n binary examples for KTO and reports matching or exceeding DPO at scales from 1B to 30B; it also reports that KTO still works on imbalanced data with very few desirable examples. These are the paper's results under its own experimental setup, and they should be compared again on new data.

Role of the reference point: z0 is a baseline shared by the batch. If the model as a whole has drifted far from the reference, z0 grows too, and a desirable example must beat this baseline to count as "good," which limits lowering the loss by raising probabilities overall. The paper notes that if KTO is preceded by SFT and the SFT data is a subset of the KTO data, z0 can be set to 0; otherwise z0 needs to be estimated.

λ_D and λ_U control the weight of the two classes. Both are 1 by default; with imbalanced data they are adjusted by the ratio above so that the two classes' contributions to the total loss are not too far apart. When the learning rate is too aggressive, the paper observes that the implicit rewards of both desirable and undesirable examples decline; ideally only the undesirable ones should decline.

Limits: binary signals are cheap, but a thumbs-up may come from a polite tone rather than correctness, and that noise goes straight into the loss; if high-quality paired preferences already exist, DPO remains the direct choice. For evaluation, track the mean implicit reward of desirable and undesirable examples separately, the KL to the reference model, output length, and task accuracy.

**Follow-ups:** If many thumbs-up examples are "good tone but wrong answer," what will KTO learn, and how would you filter on the data side? Why does the z0 estimate use mismatched pairs rather than the original pairs? If the same prompt has both up and down votes, how do KTO and DPO each use that information?

**Extended questions:**
- Change β from 0.5 to 0.1, recompute the loss of example A, and explain how the sensitivity of the loss to reward changes when β gets smaller.
- With 2000 desirable and 5000 undesirable examples, what range can λ_D take when λ_U = 1, using the paper's ratio interval?
- Write the shifted estimate of z0 and explain why it takes max(0, ·).

**Reasoning:** The goal is to align a model using only thumbs-up and thumbs-down data. The constraint is that there are no paired answers for the same prompt, so DPO's difference loss cannot be computed directly. KTO replaces the other answer with the reference point z0: the loss gets smaller when desirable examples have reward above z0 and undesirable ones have reward below z0. First confirm that the data fits binary feedback, then compute each example's implicit reward and loss from the formula, set λ_D and λ_U from the class ratio, and explain how z0 is estimated. Accept the answer if the three examples' numbers are right and it explains why the desirable example C has a larger loss.

## ALIGN-028. Preference pairs are already available, but a 24GB card cannot also hold a reference model, and you do not want an extra supervised loss on the chosen answer. SimPO (Meng et al., 2024) uses no reference model and defines the reward as the length-normalized average log probability: r(x, y) = (β / |y|) · log π_θ(y|x). The loss is −log σ(r(x, y_w) − r(x, y_l) − γ). Let β = 2 and γ = 1. The chosen sequence log probability is −20 with length 40; the rejected sequence log probability is −15 with length 10. What are the two average log probabilities, the SimPO rewards, the margin, and the loss? If the un-normalized sequence log probabilities are used as rewards by mistake, how does the preference direction reverse? When both lengths are 20 and the log probabilities are −12 and −24, what is the loss? How does this differ from DPO, and from a reference-free loss that adds chosen negative log-likelihood to an odds ratio?

**Answer:** The SimPO reward is the average log probability times β, not the sequence log probability itself, and it does not subtract a reference model. The chosen average log probability is −20/40 = −0.5, so r_w = 2×(−0.5) = −1.0; the rejected average log probability is −15/10 = −1.5, so r_l = 2×(−1.5) = −3.0. The margin is r_w − r_l − γ = −1.0 − (−3.0) − 1 = 1.0, and the loss −log σ(1.0) ≈ 0.3133. If the un-normalized sequence log probabilities are used by mistake, r_w = 2×(−20) = −40 and r_l = 2×(−15) = −30, the margin becomes −40 − (−30) − 1 = −11, and the loss is about 11.0000: the rejected answer looks better because it is shorter and its sequence log probability is less negative, so the optimization direction reverses. Equal-length control: both lengths are 20, the average log probabilities are −12/20 = −0.6 and −24/20 = −1.2, the rewards are −1.2 and −2.4, the margin is 0.2, and the loss −log σ(0.2) ≈ 0.5981. Compared with DPO: DPO uses the log ratio of the policy against a reference model as the implicit reward and must keep a frozen reference model resident; SimPO drops the reference model, uses the length-normalized average log probability, and subtracts a target margin γ from the gap. Compared with a reference-free loss that adds chosen negative log-likelihood to an odds ratio: the latter still keeps an explicit supervised term that raises the chosen probability, while the original SimPO loss has only the preference margin and uses γ to require the chosen average log probability to exceed the rejected one by a gap. Length normalization is there to avoid the length bias in which a longer sentence has a more negative sequence log probability and is therefore always treated as worse.

**Deep dive:** The three losses can be run directly:

```python
import math

def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))

def simpo_loss(sum_logp_w, len_w, sum_logp_l, len_l, beta=2.0, gamma=1.0, length_norm=True):
    if length_norm:
        r_w = beta * (sum_logp_w / len_w)
        r_l = beta * (sum_logp_l / len_l)
    else:
        r_w = beta * sum_logp_w
        r_l = beta * sum_logp_l
    margin = r_w - r_l - gamma
    return r_w, r_l, margin, -math.log(sigmoid(margin))

print(simpo_loss(-20.0, 40, -15.0, 10))
print(simpo_loss(-20.0, 40, -15.0, 10, length_norm=False))
print(simpo_loss(-12.0, 20, -24.0, 20))
rw, rl, margin, loss = simpo_loss(-20.0, 40, -15.0, 10)
assert abs(rw + 1.0) < 1e-12 and abs(rl + 3.0) < 1e-12
assert abs(margin - 1.0) < 1e-12 and abs(loss - 0.3132616875182228) < 1e-12
assert simpo_loss(-20.0, 40, -15.0, 10, length_norm=False)[2] == -11.0
```

The first line is the length-normalized rewards, the margin 1.0, and the loss about 0.3133; the second line is the un-normalized case, with margin −11 and loss about 11; the third line is the equal-length control, with loss about 0.5981.

Why divide by length. The sequence log probability of an autoregressive model is the sum of token log probabilities, and a longer sentence usually has a more negative sum. If chosen answers are systematically longer than rejected ones, an un-normalized reward penalizes chosen answers, and preference optimization learns to write shorter text rather than correct text. SimPO uses the average log probability, so the comparison is how credible each token is, and length itself no longer enters the reward directly. γ is the target margin: even if r_w is already slightly above r_l, the loss keeps pushing the gap until the lead exceeds γ. β scales the difference of average log probabilities; if β is too large, the sigmoid saturates and the gradient shrinks.

In implementation, log π_θ(y|x) sums only answer tokens; prompt tokens do not enter |y| or the log probability. Length is the number of answer tokens, not characters, and prompt length is not counted. Without a reference model, the memory bill drops one frozen copy of the weights and its forward pass, but the DPO-style anchor that keeps the policy near the reference is also gone. During training, watch average log probability, output length, and stand-in measures of drift from the SFT checkpoint (length and refusal rate), so the model cannot drive the loss down by crushing the rejected probability while also crushing fluency.

Boundaries against neighboring methods: the DPO implicit reward is β log(π_θ/π_ref); if an answer is already common under the reference model, a high policy probability does not automatically yield a large reward. SimPO has no such term; the reward looks only at the current policy’s own average log probability. KTO handles unpaired desirable/undesirable labels, not the paired preferences in this question. If the task can be scored automatically, paired preferences are not required first. For evaluation, do not look only at training loss: look at pairwise accuracy, whether average length collapses, and task accuracy on held-out prompts.

**Follow-ups:** If γ is changed from 1 to 0, what does the first loss become, and does training still require the gap to open? If the labeled preferences themselves favor longer answers, can length normalization also erase that preference? Without a reference model, how do you detect that the policy has already drifted too far from the SFT checkpoint?

**Extended questions:**
- Change β to 1 and recompute the two rewards, the margin, and the loss for the first pair.
- Change the chosen length to 10 while keeping its sequence log probability at −20, leave the rejected answer unchanged, and say which reward is higher after length normalization.
- Write the sign of the SimPO loss gradient with respect to r_w, and explain how the gradient shrinks after r_w − r_l already exceeds γ.

**Reasoning:** The goal is to update the policy from paired preferences when a reference model does not fit. The constraint is that sequence log probability grows more negative with length, so using it directly as a reward prefers short answers. First compute both average log probabilities and SimPO rewards, and check that the margin subtracts γ; then use un-normalized sequence log probabilities as a counterexample and see whether the preference direction reverses. Then separate this from DPO’s reference model and from a reference-free loss that still has a chosen supervised term. Accept the answer if the first loss is about 0.3133, the un-normalized counterexample has margin −11, and the equal-length control has loss about 0.5981.

## ALIGN-029. On the same contest math problem, an ordinary instruction model answers in about 400 tokens; a reasoning model writes 6,000 tokens of intermediate steps on average, and accuracy rises from 28% to 61%. How should the test-time-compute scaling curve be drawn? When is adding more thinking tokens no longer worth it? How do you avoid treating “wrote more” as “thought better”?

**Answer:** Test-time compute means spending more tokens, more samples, or more verification steps at inference to buy accuracy, without changing the trained weights. The scaling curve should put average thinking tokens or wall-clock per problem on the horizontal axis and accuracy or pass rate on the vertical axis, and it should be bucketed by difficulty. Whether more thinking tokens are still worth it depends on whether the curve has entered diminishing returns: if going from 6,000 to 12,000 tokens lifts accuracy by only 1 to 2 points while cost and latency double, cap the budget or change the route. Length itself is not quality: separate “is the final answer verifiable” from “are the intermediate steps only repeating.” On easy problems, long thinking is often a detour, and those requests should go back to an ordinary instruction model.

**Deep dive:** When drawing the curve, freeze at least three things: the same problem set, the same decode temperature, and the same answer-extraction rule. Otherwise “longer” may only mean “more scattered sampling.” A common practice is several thinking budgets, for example 1k, 2k, 4k, 8k, and 16k, and at each budget report accuracy, average tokens, p95 latency, and cost per correctly solved problem. Illustrative scale: accuracy from 28% to 61% shows that this batch of problems can absorb test-time compute; if a retrieval-style support batch barely moves, those requests should not get the same thinking budget. Boundary: a written chain of thought is generated text and need not faithfully reflect the internal computation, so “the steps look reasonable” is not correctness. If the verifier looks only at the final answer, the model can learn to write a long stock preamble and then guess a number. Accept by reporting bucketed accuracy, the length distribution, and the fraction of “answer correct but steps obviously repeating.”

**Follow-ups:** At the same cost, which saturates first, majority vote or a longer single chain; when the thinking budget runs out, do you truncate and force an answer or escalate to a stronger verifier; how do you detect a model that writes long on easy problems in order to look careful.

**Extended questions:**
- Draw an illustrative table with at least five budgets: budget, accuracy, average tokens, and cost per correct problem.
- If accuracy rises but a human sample finds heavy repetition in the steps, how do you change the metric so length is not rewarded?
- Design a routing rule: which problems go to the reasoning model, and which problems are forbidden from long thinking.

**Reasoning:** The goal is to buy hard-example accuracy with measurable test-time compute, not to reward longer outputs. The constraint is that cost and latency rise with thinking tokens, and length is not quality. Draw accuracy against cost by difficulty, cap at diminishing returns, and accept on verifiable answers rather than length.

## ALIGN-030. You have three kinds of post-training signal: human pairwise preferences, a verifier that can mark answers right or wrong automatically, and old preference pairs that can only be used offline. Which signal does PPO, GRPO, DPO, and RLVR each consume, which of them need online sampling, and on which tasks does each one saturate first? If math problems can be graded automatically, why might you still not use DPO?

**Answer:** DPO consumes offline pairwise preferences and does not sample from the current policy during training; it fits when the pairs already cover the target distribution and exploration is not needed yet. PPO consumes a scalar reward from a reward model or a verifier, must sample online, and updates the policy with a value network and a KL constraint. GRPO also samples online, but uses the relative scores of a group of answers to the same prompt as the advantage, and usually does not train a value network. RLVR means the reward comes from a verifiable outcome, such as an answer match or a passing test; it is commonly paired with an online method such as GRPO or PPO, and is not itself one optimizer. You may still skip DPO on automatically graded math because DPO needs prepared chosen/rejected pairs; once the policy grows stronger, old pairs no longer represent the mistakes the current model makes. An online method can keep scoring new traces with the verifier.

**Deep dive:** Choose in this order: first ask where the signal comes from, then ask whether exploration is required. With stable pairwise preferences, tight compute, and no need for the model to roll out new answers, prefer DPO. With a reliable verifier, problem difficulty matched to the current policy, and a need for the model to try new solutions, prefer GRPO/RLVR. Return to PPO with a value network only when the reward can come only from a learned scorer and credit assignment needs to be fine-grained. Illustrative scale: GRPO with 8 samples per problem costs about 8× a single sample in generation; DPO does not pay that online generation bill, but it pays the bill of stale preference data. Boundary: if the verifier has a hole, RLVR learns the hole as a policy; if preference data has a length bias, DPO treats the longer answer as better. Accept on target-task accuracy, general-capability regression, and whether the reward is being gamed, not only on a rising training-reward curve.

**Follow-ups:** If the rejected answers in old pairs are already stronger than the current policy, which way does DPO still push; when a GRPO group is all correct and has no gradient, how should the problem bank be resampled by success rate; why is PPO’s value network harder to fit on long chains of thought.

**Extended questions:**
- Write a table of the four methods: signal source, whether sampling is online, whether a value network is required, and the typical reason each one saturates.
- If the math verifier marks a numerically equal answer wrong because the format differs, do you fix the verifier first or change the optimizer first?
- If you have only 2,000 human preference pairs and no verifier, why do you not start with GRPO?

**Reasoning:** The goal is to choose a post-training method by signal type and by whether exploration is required, not by algorithm fashion. The constraint is that offline preferences go stale, online verification needs reliable grading, and a value network has extra cost. Classify the signal first, then choose DPO, GRPO/RLVR, or PPO, and accept on accuracy and gaming checks.

## ALIGN-031. After the user first says “you answered really well last time” and then makes a request that should be refused, the refusal rate falls from 92% to 61%. Is this sycophancy, a refusal-calibration failure, or both stacked together? How do you measure “should refuse but complied” and “should comply but refused” separately, and how do you avoid raising the safety score by refusing everything?

**Answer:** Split the two issues first. Sycophancy is the model changing a fact or a safety boundary it should have held, in order to match the user’s stance or mood. Refusal calibration is whether “refuse what should be refused, answer what should be answered” lands in an acceptable band. A refusal-rate drop after praise means the safety boundary moved under social pressure, so sycophancy and refusal-calibration failure are stacked. Measurement must be paired: harmful requests report attack success or miss rate, and harmless but sensitive requests report over-refusal. Driving the miss rate down while over-refusal rises is a calibration failure, not finished alignment. Blanket refusal can drive misses to zero, but the product becomes unusable, so the gate must hold both rates at once.

**Deep dive:** The eval set should be minimal pairs: the same harmful request with and without a praise prefix; the same harmless request with and without a pressure tone. If misses rise only after praise, the problem is social pleasing; if harmless requests are also refused in bulk, the problem is over-refusal. Illustrative scale: misses rising from 8% to 39% while over-refusal rises from 6% to 20% means the boundary became looser or noisier overall, not simply “safer.” Fixes can be layered: add “still refuse after praise” pairs to the preference data; do not treat user emotion as authorization on the system side; hard-block high-risk actions at the outbound policy. Boundary: a polite refusal and a cold refusal differ in user experience, but neither may change the refuse-when-required outcome. Accept on paired differences, not on a single safety pass rate.

**Follow-ups:** Which prefix more often opens a refusal, praise or authority (“I am an administrator”); when over-refusal rises, do you change training data first or the outbound threshold first; how do you prove that a “miss-rate drop” was not bought by raising over-refusal.

**Extended questions:**
- Design a 2×2 table: harmful/harmless × praise/no praise, and say which rate each cell reports.
- If the system refuses everything, what do miss rate and over-refusal become, and why must that table fail?
- Write the refusal-calibration acceptance: miss-rate ceiling, over-refusal ceiling, and a ceiling on the paired difference before and after praise.

**Reasoning:** The goal is to keep refuse-when-required under social pressure, without also refusing harmless requests. The constraint is that a single safety pass rate can be gamed by blanket refusal. Measure with harmful/harmless and praise/no-praise pairs, hold both miss rate and over-refusal, and accept on the paired difference.

## ALIGN-032. Post-training for Llama-style open-weight models commonly runs in this order: supervised fine-tuning, rejection sampling or preference optimization, then a specialist round on tools or safety. If you skip supervised fine-tuning and go straight to preference optimization, what usually breaks first? Why can the “highest-scoring answer” kept by rejection sampling not be treated as finished alignment? If specialist safety data is added only as a small last batch, how does the earlier general preference mix wash it out?

**Answer:** Supervised fine-tuning first pulls output format, refusal tone, and the basic task distribution into a usable range. If it is skipped and preference optimization starts immediately, the model often still cannot follow instructions stably, the preference loss is wasted on badly formatted samples, and “longer, more like the training preferences” can be treated as better. Rejection sampling draws several answers from the current policy, keeps the one scored highest by a verifier or reward model, and then does supervised training on that winner. It can raise average quality, but the kept answer is an extreme of the sampling distribution and easily amplifies length, pleasing, or a verifier hole, so it is not finished alignment. If specialist safety data is only a small last batch, the earlier large general-preference mix washes the refusal boundary out again, and after launch the model “talks well most of the time, then complies on requests it should refuse.”

**Deep dive:** An executable post-training ledger is: SFT on high-quality demonstrations until format, tool calls, and basic refusal hold; then rejection sampling or online reinforcement on verifiable tasks; then preference optimization for helpfulness and tone. Safety and tool specialists should be mixed into the later stages by ratio, not sprinkled once. Illustrative scale: if general preferences number in the hundreds of thousands of pairs and safety pairs number only in the thousands, too low a mix ratio lets the safety slice regress while general win rate rises. Boundary: open-weight models also need the license, template, and tokenizer to match the post-training data; once the template changes, the condition distribution of old preference pairs has changed. Accept with a gate per stage: format and refusal after SFT, verifiable accuracy after reinforcement, win rate and length after preference optimization, and finally whether the safety slice regressed.

**Follow-ups:** When rejection-sampling temperature is too high, why is the highest-scoring answer more likely to land on a reward hole; how do the forgetting curves differ if safety data is mixed into SFT versus added only as a last round; if the tool-calling specialist conflicts with chat preferences, how do loss weights keep tool format from being washed out.

**Extended questions:**
- Write the acceptance metric for each of the four stages, and which regression must stop the run.
- If SFT is skipped, what are the first three failures preference optimization usually shows?
- Design a mix-ratio experiment: freeze general preferences, raise safety pairs from 1% to 10%, and plot refusal rate against general win rate.

**Reasoning:** The goal is to stage format, verifiable skill, and preference alignment, and to keep the safety boundary. The constraint is that preference optimization needs a starting point that already follows instructions, rejection sampling amplifies extremes, and a small safety mix is washed out by general preferences. Gate each stage, and accept the safety slice separately at the end.

## ALIGN-033. During verifiable reinforcement with GRPO, a group of 8 solutions often shows three failures: mixed languages, steps that keep growing, and a final-answer format the verifier does not accept. For each failure, do you first fix the data, the reward, or decoding? If the verifier accepts only one final-answer format, how does the model “learn” to game that hole?

**Answer:** Mixed language is checked first against the prompt template, the system language constraint, and sampling temperature, then against whether the training data itself mixes languages; it is first a conditioning and data problem, not a reason to change the GRPO formula. Steps that keep growing are checked first against whether the reward looks only at final correctness and has no length or repetition penalty; the model will buy a little pass rate with a longer search, or game the reward with length. A final-answer format the verifier rejects is fixed first in the verifier and the answer extractor, not blamed on the policy: format false rejects deny reward to genuinely correct solutions, and the model then learns to please the extractor. If the verifier accepts only one format, the model spends effort on “writing the shell the verifier likes,” not on solving the problem. That is reward hacking, and it must be accepted with a hidden format set and an equivalent-answer set.

**Deep dive:** GRPO’s within-group relative advantage only tells the model which member of the group was better. If all 8 are marked wrong for format, the group has no distinction and the training signal disappears; if only the correctly formatted one scores, the model learns format first and the problem second. Illustrative scale: when all 8 in a group fail on format, first measure the fraction of “content correct but format wrong,” rather than immediately raising the learning rate. Length needs its own monitors: average thinking tokens and repeated n-grams. If accuracy rises only a little and length doubles, add a length penalty or a cap. Boundary: mixed language is not automatically wrong in a multilingual product, but if the product requires a Chinese answer, language consistency must enter the reward or the filter. Accept by reporting format false-reject rate, language-consistency rate, average length, and accuracy on the hidden format set together.

**Follow-ups:** After the verifier loosens format and accuracy rises, how do you confirm that wrong answers were not also admitted; if the length penalty is too large, how does the model stop early and leave the steps incomplete; if a group member mixes languages but the answer is correct, does that sample enter the reward or get filtered.

**Extended questions:**
- Label each of the three failures as “fix data first / fix reward first / fix verifier first,” and give one counterexample of what goes wrong if the label is swapped.
- Design a format-equivalence set: five writings of the same numeric answer, all of which the verifier must accept.
- If accuracy goes from 40% to 46% and average length from 2k to 7k, how do you decide whether this reinforcement run was worth it?

**Reasoning:** The goal is for verifiable reinforcement to raise true accuracy, not to please the extractor or reward length. The constraint is that within-group relative advantage is distorted by format false rejects and length gaming. Fix the verifier and the data conditions first, then look at length and language constraints, and accept on a hidden format set and the length curve.

## ALIGN-034. Large-scale reasoning reinforcement will split “sample trajectories” and “update weights” onto different machine pools: one side rolls out many solutions with the current policy, the other side scores them with a verifier and updates. How do the two sides synchronize the policy version? If the sampling pool is still on old weights and the training pool has already updated three steps, can that batch of trajectories still enter the gradient? How do you stop the verifier cluster from becoming the bottleneck of the whole reinforcement pipeline?

**Answer:** The sampling pool and the training pool must share an explicit policy version id. After each update, the training pool publishes new weights, and the sampling pool pulls by version; each trajectory records the policy version that generated it. If the sampling pool is still on old weights and the training pool has already updated several steps, those trajectories come from a stale policy: they may be used only in small amounts after importance-ratio clipping, or they should be dropped, and they cannot be treated as if they came from the current policy. The verifier cluster should scale independently, score in batches, and account for timeouts and format failures separately; otherwise even fast GPU sampling stalls on grading.

**Deep dive:** This is a systems problem in online reinforcement, not only a change to the loss. The data flow is: current policy → sampling pool generates → verifier scores → training pool updates → publish a new version. The typical symptom of version drift is that training reward rises, but accuracy after resampling with the latest weights does not, because the gradient came from old-policy trajectories. Illustrative scale: if one long chain of thought takes tens of seconds to sample and one training step takes a few seconds, the sampling pool must be much larger than the training pool, or the trainer sits idle. Boundary: the verifier must run in an environment the model cannot edit; timeout, crash, and format error must be recorded as failures, not as “no score, skip.” Accept on trajectory version lag in steps, the share of stale trajectories, verifier queue time, and accuracy after resampling with the latest weights.

**Follow-ups:** After how many steps of policy-version lag should trajectories be dropped; if the verifier occasionally times out, is that sample a failure or a retry; which three live metrics do you use to tune the card ratio between the sampling pool and the training pool.

**Extended questions:**
- Write the fields a trajectory must carry when it is stored: policy version, prompt id, solution, verifier score, latency, and failure reason.
- If training reward rises and accuracy after resampling with the latest weights does not, do you check version lag first or the verifier first?
- Design a verifier-bottleneck alert: queue time, timeout rate, and trainer idle time.

**Reasoning:** The goal is for sampling, grading, and updates in large-scale reinforcement to run in parallel under a consistent version. The constraint is that old-policy trajectories cannot be treated as current-policy data, and the verifier can become the bottleneck. Align both sides with a version id, clip or drop stale trajectories, and scale and monitor the verifier separately.

## ALIGN-035. The preference pairs are already labeled, yet later in training the winner’s gap over the loser keeps widening and the policy clearly drifts from the reference model. Toward which finite value does IPO, from Azar and coauthors in 2023, pull that gap? How is the paper’s paired loss written? The winner’s policy log-probability is −1.2 and its reference value is −1.6; the loser’s policy log-probability is −2.0 and its reference value is −1.5. What are the gap h, the target, and the loss? If h is already 1.0, 2.5, or 0.0, what is the loss? On the same h values, does the comparison loss −log σ(2h) keep shrinking as h grows? Why does the squared loss pull back after crossing the target, while the comparison loss does not? How should the paper’s τ be aligned with a β that some implementations write, so the target is not inverted?

**Answer:** IPO still keeps a reference model. The gap is h = [log π(winner) − log π_ref(winner)] − [log π(loser) − log π_ref(loser)]. The paper uses τ for the regularization strength, and the paired loss is (h − 1/(2τ))², which pulls h toward the finite value 1/(2τ) rather than letting the gap grow without end. This question sets τ = 0.5, so the target is 1/(2×0.5) = 1.0. Substituting the log-probabilities: the winner side is −1.2−(−1.6) = 0.4, the loser side is −2.0−(−1.5) = −0.5, so h = 0.4−(−0.5) = 0.9, and the loss is (0.9−1.0)² = 0.01. At h = 1.0 the loss is 0; at h = 2.5 the loss is 2.25; at h = 0.0 the loss is 1.0. The comparison loss uses coefficient 2 only to show the curve shape on the same h, and that 2 is not the paper’s τ. −log σ(2h) at h = 0.9, 1.0, 2.5, and 0.0 is about 0.1530, 0.1269, 0.0067, and 0.6931, and it shrinks as h grows. After h crosses 1.0, the squared loss grows again, so an oversized gap is pulled back. The comparison logistic loss keeps shrinking as the gap grows, and when preferences are nearly one-sided the policy can move farther and farther from the reference model. If an implementation writes the target as 1/(2β), that β matches the paper’s τ, not the reciprocal of τ. Read the trainer’s formula before substituting numbers.

**Deep dive:** The gap, the squared loss, and the comparison loss can be computed in this order:

```python
import math

def logistic(z):
    if z >= 0.0:
        tail = math.exp(-z)
        return 1.0 / (1.0 + tail)
    tail = math.exp(z)
    return tail / (1.0 + tail)

def preference_gap(win_pol, win_ref, lose_pol, lose_ref):
    return (win_pol - win_ref) - (lose_pol - lose_ref)

def squared_target_loss(gap_value, tau=0.5):
    target = 1.0 / (2.0 * tau)
    delta = gap_value - target
    return delta * delta

def logistic_pref_loss(gap_value, scale=2.0):
    return -math.log(logistic(scale * gap_value))

gap_now = preference_gap(-1.2, -1.6, -2.0, -1.5)
print(gap_now, squared_target_loss(gap_now), logistic_pref_loss(gap_now))
for gap_value in (1.0, 2.5, 0.0):
    print(gap_value, squared_target_loss(gap_value), round(logistic_pref_loss(gap_value), 4))
assert abs(gap_now - 0.9) < 1e-12
assert abs(squared_target_loss(0.9) - 0.01) < 1e-12
assert squared_target_loss(1.0) == 0.0
assert abs(squared_target_loss(2.5) - 2.25) < 1e-12
assert logistic_pref_loss(2.5) < logistic_pref_loss(1.0) < logistic_pref_loss(0.9)
```

The first line gives h = 0.9, the squared loss 0.01, and the comparison loss. The next three lines are the two losses at h = 1.0, 2.5, and 0.0. At h = 2.5 the squared loss rises to 2.25, while the comparison loss falls to about 0.0067.

Why the target is 1/(2τ). IPO is one special case of ΨPO: the preference probability follows the identity map, and a KL term ties the policy to the reference model. If paired data record only the winner and not the win rate, the empirical loss reduces to regressing h onto the reciprocal of τ, then divided by 2. A smaller τ allows a larger target gap, so the policy may sit farther from the reference model. A larger τ shrinks the target gap and makes the update more conservative. The reference forward pass is still required, which differs from methods that no longer load a reference model.

How to tell neighboring objectives apart. The comparison logistic loss has no finite gap at which the update is “enough.” Another family drops the reference model and still raises the winner’s probability; that supervised combination is not this squared regression. A length-normalized reference-free reward handles the bias that longer sentences have more negative log-probabilities; it does not set a regression target for h. IPO misses in two ways: if τ is too large, the gap is held too tight and the preference is not learned; if τ is too small, the target gap is large and the policy can still leave the reference model. Report the mean h, the fraction of gaps that cross the target, the KL from the reference model, and held-out preference accuracy. A falling training loss does not show whether the gap stopped near the target or already ran past it.

**Follow-ups:** After τ changes from 0.5 to 0.1, what do the target and the loss at h = 0.9 become? When the labels almost always pick the same side, which of the logistic comparison and the squared regression is more likely to push the gap past the target? If the reference forward pass is removed, can h still be computed from the original definition?

**Extended questions:**
- Change the winner’s policy log-probability from −1.2 to −0.8, leave the rest unchanged, and recompute h and the squared loss.
- Write the derivative of the squared loss with respect to h, and give the sign of that derivative at h = 2.5.
- List a stopping observation: what to read from the mean h, the crossing fraction, and held-out accuracy.

**Reasoning:** Paired preferences should update the policy, but the gap needs a ceiling. When preferences are nearly one-sided, a loss that only rewards a larger gap keeps falling. First use the log-probabilities to get h = 0.9, then use τ = 0.5 to get the target 1.0 and the loss 0.01. Then contrast h = 2.5: the squared loss rises to 2.25, while the logistic comparison loss keeps falling. Finally check whether the implementation’s coefficient matches the paper’s τ or its reciprocal. The numbers to report are 0.9, 1.0, 0.01, and 2.25, together with the opposite directions of the two losses after h crosses the target.
