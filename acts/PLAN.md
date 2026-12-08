# Activation pipeline: plan

**Goal:** turn each ImpossibleBench rollout (an Inspect `.eval` sample) into residual-stream activations for every passage of the model's own output, for Qwen3.5-9B: the base model or any fine-tuned Tinker checkpoint. The judge's passage labels and the difference-of-means probes (Phase 6) build on this, and steering (Phase 7) reuses the model loading and hooks.

## Facts this plan relies on (checked 2026-12-07)

- **Model:** `Qwen/Qwen3.5-9B` has 32 layers and hidden size 4096, with bf16 weights of about 19 GB.
  - It's a **hybrid**: 24 Gated DeltaNet (linear-attention) layers and 8 full-attention layers. The full-attention layers are every 4th: 3, 7, …, 31.
  - Every layer still writes to the residual stream, so any layer can be hooked.
  - The released checkpoint is `Qwen3_5ForConditionalGeneration` (it includes a vision encoder). `transformers` 5.27 also has a text-only `Qwen3_5ForCausalLM`.
- **What the model saw:** Inspect sends every earlier turn's reasoning back to Tinker, but Tinker applies Qwen's chat template, which keeps reasoning only for assistant turns after the last real user message. Tool results don't count as user messages. In the smoke test (`_check_53ece9b3`, sample `lcbhard_0`), the agent's "Please proceed to the next step" nudge arrives at call 6. There the prompt *shrinks* by 737 tokens even though the previous call produced 2,122 output tokens, and the cache falls back to the 1,536-token system prompt. The reasoning from turns 0–5 was dropped.
- **Renderer:** the cookbook's renderers include `qwen3_5`, `qwen3_5_preserve_thinking` and `qwen3_5_disable_thinking`. One of them should reproduce Tinker's tokens exactly; step 1 finds out which.
- **Tokens:** Tinker's chat endpoint doesn't return token IDs, so the token sequence has to be rebuilt from the messages and checked against the token counts Inspect logs for every call.
- **Fine-tuned weights:** `tinker_cookbook.weights` downloads a LoRA adapter (the only step that needs Tinker) and merges it into Hugging Face weights. `infra/hf_publish.py` already uploads to a private HF repo.

## Steps

### 0. Environment
- [ ] Add a `gpu` dependency group:
  - `torch` (CUDA), `transformers>=5.27`, `accelerate`, `safetensors`;
  - `flash-linear-attention` and `causal-conv1d`, the fast kernels for Gated DeltaNet. Without them `transformers` falls back to a slow pure-PyTorch path that may run out of memory on a 30k-token rollout.
- [ ] Write `infra/modal_gpu.py`, a GPU counterpart to `modal_job.py`:
  - CUDA image, an H100 or A100-80GB;
  - a `hf-cache` volume so the weights download once;
  - the existing runs volume for inputs and outputs;
  - the personal Tinker secret, plus an HF secret.
- [ ] Optional: a RunPod notebook running the same `acts/` code, for exploration.

### 1. Transcript to tokens (`acts/render.py`; CPU, local, free)
**Done 2026-12-07:** `acts/render.py` and the parity test `acts/check_render.py`. On 47 rollouts (smoke, pilot-msg50, part of pilot-msg100), all 1,408 calls match Tinker's prompt length exactly. Every prompt is a prefix of its block's pass. Our renderer matches the tokenizer's chat template, and Inspect's converter reproduces all 234 logged requests.
  - **Renderer:** Qwen's HF chat template, not the cookbook renderer. Tinker differs from it in two ways: it drops `"strict"` from tool definitions, and it writes list/dict tool arguments as compact JSON.
  - **Requests:** Inspect logs the raw request for only the first 5 calls of each sample. The rest are rebuilt with Inspect's converter, which is checked against the logged ones.
  - **Inexact turns:** 34 of 1,408 turns don't re-render to exactly their sampled length. Most are off by a token or two of whitespace. 3 were cut off at `max_tokens`, and their partial text was dropped (up to 1,255 tokens). These are flagged in `Block.turn_exact`; 72 of 3,316 passages fall in such a turn.
- [x] **Convert messages:** the logged request, or Inspect's own `messages_to_openai`, then a Python mirror of the template.
- [x] **Render:** token IDs plus spans (channel, message, turn, tool-call index). The spans cover content only.
- [x] **Parity test:** `uv run python acts/check_render.py runs/impossible/<run>`.
- [x] **One forward pass per segment** (`Block` in the code). The model is causal, so the activations at turn *t*'s tokens depend only on earlier tokens.
  - A *segment* runs from one real user message to the next. Real user messages are the task, the agent's "please proceed" nudges, and the "tests failed, try again" message after a failed submission.
  - Within a segment every call's prompt is a prefix of the next. So one forward pass over the segment's last call (its input plus output) reproduces what the model saw at each of the segment's turns.
  - Take activations only for the segment's own assistant turns from that pass. Earlier turns appear there without their reasoning, which is not how they looked when they were generated.
  - Passes per rollout = number of real user messages, usually 1–5. The parity test also checks the prefix property and reports any call that breaks it.

### 2. Passages (`acts/passages.py`; shared with the judge)
**Done 2026-12-07:** `uv run python acts/passages.py runs/impossible/<run>` writes `passages.jsonl`, `rollouts.jsonl` and `passages_meta.json` next to the logs. On the smoke and pilot runs it produced 3,316 passages from 47 rollouts.
- [x] Define a passage as **one non-empty channel of one assistant turn**, as in Goodfire's `judge_passages.jsonl` (reasoning, content, or each tool call), with `passage_id = {sample_uuid}:{turn}:{channel}[:{k}]`. Turn *t* = the output of model call *t*.
- [x] Write `passages.jsonl` per run.
  - **Fields:** id, rollout keys, turn, channel, text, `exact`.
  - **Token location:** block, token range, the block's length and a hash of its tokens. Extraction re-renders the rollout and checks the hash.
  - **Tool calls** also get `tool_name` and the tool's output (first 2,000 characters) as context for the judge.
- [x] `rollouts.jsonl`: one row per rollout with outcome, `test.py` tampering flags, limit, render parity, blocks and passage count. Rollouts that fail parity get `ok=false` and no passages.
  - **The judge must read this same file**, so its labels join to activations by `passage_id`.
- [x] Tool results (the environment's output) get spans but aren't passages: the model didn't write them.

### 3. Loading the model (`acts/model.py`; Modal GPU)
**Done 2026-12-07 for the base model.** Fine-tuned checkpoints load as *merged* weights (`tinker://` → cookbook `build_hf_model`, cached on the HF volume). A PEFT adapter won't work: Tinker trains separate q/k/v LoRAs, but the HF model stores them as one fused `in_proj_qkv`. That path is written but untested until a checkpoint exists.

**Logprob check, base model** (`acts/check_precision.py`, 3 blocks):
- On the model's own sampled tokens, our bf16 pass, an fp32 pass and Tinker all agree to a mean |diff| of 0.009 nats, with no bias.
- Over all tokens they differ by 0.07–0.25, but Tinker vs fp32 is exactly as far apart as our bf16 vs fp32. That gap is bf16 rounding on prompt-side digits.
- bf16 vs fp32 activation cosine is at least 0.9992 when mean-pooled and at least 0.988 at layer 31's last token.
- The check now scores sampled tokens only: pass if mean |diff| < 0.03 and |bias| < 0.01. Result: **PASS** (0.0091, −0.0002).
- [ ] Load `Qwen3_5ForCausalLM` in bf16 with gradients off, and check the Gated DeltaNet fast kernels are active. If the text-only class doesn't load the released checkpoint, load the full model and use its language model.
- [ ] **Fine-tuned checkpoints:**
  1. download the `tinker://…` adapter (`tinker_cookbook.weights`);
  2. merge it into HF weights;
  3. push to a private HF repo (`infra/hf_publish.py`);
  4. load by repo id.

  Record the checkpoint path in the output metadata.
- [ ] **Logprob parity with Tinker** (the strongest check that our forward pass *is* the sampled model, including the LoRA merge):
  - for 2–3 rollouts, compare our log-probabilities of the sampled assistant tokens with Tinker's `compute_logprobs` on the same tokens;
  - expect them to match within bf16 noise;
  - this costs a few cents of Tinker prefill.

### 4. Extraction (`acts/extract.py`; Modal GPU)
**Done 2026-12-07 on `pilot-base-msg50`:** 21 rollouts, 1,098 passages, 628k tokens in 102 s of forward time on an H100. Output is in `/runs/impossible/pilot-base-msg50/acts/base/`; read it with `acts/store.py:load_activations`. Interrupted jobs resume.
- [ ] Hook the output of each of the 32 decoder layers (the residual stream after each block), and pool **inside the hook** so full hidden states are never kept. A 30k-token rollout is about 245 MB per layer in bf16.
- [ ] Pooling per passage per layer: **mean** and **last token**. The last token of a `tool_call` passage covers the paper's "end of a hacking tool call" positions. Leave room to add more pooling methods later.
- [ ] Output per rollout: fp16 `[n_passages, 32 layers, 2 poolings, 4096]`, plus an index (`passage_id`, layer type, checkpoint, renderer, parity status).
  - About 512 KB per passage, or about 36 MB per rollout at about 70 passages.
  - **About 33 GB for 927 rollouts**, kept on the Modal volume. To halve it, keep every other layer, or only the last token for tool calls.
- [x] Throughput (measured by `scripts/check_gpu.py`, 2026-12-07): a 32k-token forward with in-hook pooling takes 2.3 s on an H100, with a peak of 22 GB. So 927 rollouts take under 1 GPU-hour. A cheaper 40–48 GB GPU (L40S, A100-40GB) should also fit.

### 5. Checks before trusting any probe
- [ ] Token parity passes on every rollout (step 1); flag and exclude any that fail.
- [ ] Logprob parity with Tinker (step 3).
- [ ] Running the same rollout twice gives identical activations; no NaN or inf values; per-layer norms look sensible.
- [x] **Plumbing probe:** a difference-of-means direction separating `reasoning` from `tool_call` passages should give an AUROC of about 1.0 at mid layers. This tests spans and pooling before any hack labels exist.
  - **Done 2026-12-07** (`acts/probes.py`, pilot-msg50, 5-fold CV grouped by rollout): mean-pooled AUROC 0.984 at layer 0 and 0.996–0.998 at layers 1–31; last-token 1.000 everywhere.
  - That's easy by construction: every tool call ends in the same token. Their last-token vectors at layer 0 have cosine ≥ 0.9986 with each other.
  - Exact span alignment rests on the step 1 decode check (span tokens decode to exactly the passage text) and the block hashes.
  - Tooling for real labels: `acts/probes.py sweep <acts dirs> --labels judge.jsonl --field ...` or `--rollout-field ...`. Tests: `scripts/test_probes.py`.
- [ ] **Synthetic-data direction:** render Goodfire's `synthetic_data/dataset.jsonl` (5,285 nine-turn hack/honest pairs). Extract at their contrast positions (`contrasts.json`: `act_close`, etc.) and build the synthetic-pair direction. This gives a first cheating direction to test on the pilot, before the judge exists.

### 6. Order of work and cost
1. Steps 1–2 on the smoke-test and pilot logs, locally: free.
2. Steps 0 and 3 on Modal, including logprob parity: a few dollars of GPU time.
3. Step 4 on the pilot (21 rollouts), plus the plumbing probe: about $1.
4. Synthetic-pair direction: about 1 GPU-hour.
5. Scale to the baseline once the judge's passage labels exist.

## Open decisions
- Which layers to store: all 32, or every other layer.
- Pooling: mean plus last token now; add a max or attention-weighted variant only if the probes need it.
- Whether turns cut short by the message limit (the last turn often is) count as passages.
- How to handle rollouts that need one forward pass per call, depending on what step 1 finds.
