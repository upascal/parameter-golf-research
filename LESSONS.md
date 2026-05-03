# Lessons from a 2-day Parameter Golf research session

These are observations from running ~25 experiments (16 on 8×H100, 9 on 1×H100) over April 30 – May 2, 2026. We started at val_bpb 1.0920 and ended at 1.07134, closing the gap to the eventual leader (1.06141) by 68%. Total spend ~$300.

## Headline: 1×H100 probes have a confirmed sign-flip rate against 8×H100 reality

We ran a 1×H100 probe before committing to expensive 8×H100 runs whenever we had a meaningful single-feature change to test. Two of the probes were validated at 8×H100 scale, and **both flipped sign** between probe and full:

| Feature | 1×H100 probe Δ | 8×H100 full Δ | Mechanism |
|---|---|---|---|
| Simple TTT (full-param SGD) | -0.076 BPB | **+0.042 BPB** | Probe-time model is poorly quantized; TTT recovers a lot of quant damage. Full-time model is well-quantized; TTT just adds noise. |
| `NUM_LOOPS=0` (recurrence off) | -0.032 BPB | **+0.006 BPB** | Probe-time EMA hasn't warmed up to the recurrence-active state (decay 0.9965 has 285-step half-life, recurrence enables at step 210); the EMA model is a Frankenstein blend. Full-time EMA fully captures the recurrence-active state. |

**Pattern**: any "repair-the-broken-thing" technique (TTT, post-hoc fine-tune, distillation refinement) and any **late-binding feature** (regularizers that take time to bite, EMAs with long half-lives, scheduled features that enable mid-training) is **expected to look great at probe scale and worse at full scale**. The mechanism is the same in both cases — at probe scale the model has more "headroom for repair" because it's under-trained.

What we *think* probes still translate cleanly for (untested at full): tokenizer choice, model architecture (depth/width), optimizer choice, activation function. Anything that affects the model from step 1 and stays stable through training. The hypothesis is that these don't have the same probe-time-headroom-collapse dynamic, but we didn't validate.

**Practical implication for our session**: we should have just trusted the leader's stack composition for late-binding features and only used probes for orthogonal questions (tokenizer, architecture, optimizer). We wasted ~$60 running probes that gave wrong answers and ~$30 running an 8×H100 experiment to disprove a probe.

## TTT specifically: it's a quantization-repair technique masquerading as a representation-learning technique

The TTT paper framing ("learn document context at eval time") is partially true but obscures the dominant mechanism on this benchmark. Looking at our run breakdowns:

```
run_afabfc:
  pre-quantization (post-EMA): 1.07083 BPB     ← clean float model
  quantized:                   1.09328 BPB     ← +0.022 from quant
  quantized + sliding-window:  1.07515 BPB     ← -0.018 from sliding
  quantized + Phased TTT:      1.07134 BPB     ← -0.004 from TTT-on-quant
```

TTT is recovering 0.018 of the 0.022 BPB lost to quantization, then squeezing another 0.004 on top. That's "doing GPTQ over again on each chunk's narrow data distribution," not "learning new representations." When the leader gets -0.013 from Phased TTT (vs our -0.004), the bigger delta comes from their model having more quant headroom for TTT to recover from, not from TTT being more clever per se.

**Implication**: tighter quantization (more bits, better calibration, better outlier handling) reduces TTT's value. If you're at the artifact cap and trading bits for TTT effectiveness, you might be optimizing the wrong thing. Conversely, if you have headroom, give it to bits before you give it to TTT-tuning — quant headroom turns into bits, bits turn into TTT-effectiveness.

## Hparams beat features for closing the last 0.01 BPB

Our biggest single-experiment win wasn't a new feature, it was four hparam changes from the leader:

```
WARMDOWN_FRAC: 0.30 → 0.85       (much longer LR tail)
MATRIX_LR:     0.022 → 0.026     (~18% higher peak LR)
EMBED_CLIP_SIGMAS: 20 → 14       (tighter embedding clip pre-quant)
GPTQ_RESERVE_SECONDS: 8 → 4      (~4 extra training seconds)
```

That bundle: -0.0062 BPB. Bigger than any single architectural feature we shipped. We had been running with optimizer/schedule defaults inherited from an older base — months-old defaults that were never re-tuned for our current sp12288 + Phased TTT stack.

**Implication**: any time the architecture changes substantially (new tokenizer, new TTT, new quant scheme), re-do an hparam sweep. The leader's hparams are tuned for their full stack; transplanting just one feature without the surrounding hparams loses most of the benefit. Conversely, transplanting the hparams without the feature can capture half the win.

## Bugs we found in our Phased TTT + LoRA port (educational for anyone porting)

1. **`cu_seqlens` plumbing**: The leader's `train_val_ttt_global_sgd_distributed` builds a `cu_seqlens` array from BOS positions and passes it to `flash_attn_varlen_func` so attention can't leak across document boundaries during the prefix-update SGD pass. If your `GPT.forward` doesn't accept `cu_seqlens`, you silently no-op this path. Cost of the bug: Phased TTT delta vs sliding was −0.0012 instead of −0.0037 (3× smaller). Fix: thread `cu_seqlens, max_seqlen` through `GPT.forward → Block.forward → CausalSelfAttention.forward → flash_attn_varlen_func` (~30 LOC).

2. **Parallel-lane mismatch in `forward_ttt`**: If your base model trains with parallel residuals at some `PARALLEL_RESIDUAL_START` layer, your LoRA-injected `forward_ttt` must mirror that branching. Our initial port ran single-path through all layers; the LoRA was learned against single-path activations but the base trains with parallel — train/eval mismatch on the parallel layers. Fix: add `_parallel_block_with_lora` method and a corresponding branch in `forward_ttt` (~80 LOC).

Both bugs were **silent** (no crash, no obvious symptom — just smaller-than-expected TTT deltas). The way we caught them was comparing our absolute TTT delta to the leader's claimed delta and asking "why is ours 10× smaller."

## Attribution and confounding: the SparseAttnGate + split-clip mistake

We ran one experiment (`run_0bccd9`) with both SparseAttnGate AND split quant clip sigmas enabled. Result: -0.0088 BPB but artifact 16.78 MB (over the 16 MB cap). The win was real but we couldn't ship it, AND we couldn't tell which feature drove the gain or the cap violation. Re-running with each feature separately took two extra 8×H100 runs ($60).

**Implication**: bundle features only when both are clearly orthogonal and you can pre-predict the artifact impact. Otherwise single-variable changes are worth the extra cost. We didn't expect tighter clip sigmas to *grow* the artifact (counterintuitive: tighter clip → less entropy in quantized values → should compress better; actually tighter clip → more LQER residual to encode → grows). Empirical artifact predictions are unreliable; assume single-variable until proven additive.

## Infrastructure surprises (for anyone running long GPU experiments via SSH)

- **SSH connections die mid-eval if you don't keep them alive.** Our sliding-window evaluation takes ~13 minutes on 1×H100 and longer on 8×H100. Default SSH connection drops with no keepalive. Add `-o ServerAliveInterval=60 -o ServerAliveCountMax=30 -o TCPKeepAlive=yes` to all SSH/SCP commands.
- **Pod-stop logic must be in `finally`.** If the SSH command for setup OR training raises, you don't want the pod to keep running while you debug. Move `stop_pod(...)` into a `finally` block, not after a successful return. We orphaned 2-3 pods at $20/hr each before we caught this.
- **Local `bash &` backgrounding doesn't survive parent-shell exit.** Background launches (`python launch.py ... &`) propagate SIGHUP to the SSH child and kill the remote training when the parent shell exits. Either use `nohup setsid` to fully detach, or run launch.py via a tool that manages process lifetime properly.
- **Workspace race condition on shared volumes.** RunPod's `/workspace` is on the network volume — two pods running concurrently in the same datacenter share it. They'll race on `data/manifest.json` writes. Use `/tmp/parameter-golf` (pod-local) instead of `/workspace/parameter-golf`.
- **8×H100 supply is genuinely scarce.** We spent multiple hours waiting on `SUPPLY_CONSTRAINT` over the session. Use `--no-volume` (routes to any datacenter) when you need a slot urgently and can pay ~5 min for a fresh data download.

## Things we never got to (worth trying)

- **Fill the artifact headroom**: we have ~131 KB unused. The single-feature `run_0bccd9` showed split-clip gives -0.0088 BPB but went over cap. With LZMA wrap on `train_gpt.py` (saves ~90 KB) and ATTN-only split clip (codex 5.5's prediction that MLP_CLIP=10 is the artifact bomb), sub-1.07 looks plausible.
- **Bucket B/C infra**: refactor `train_gpt.py` to support `MODE=quant_only` and `MODE=eval_only` paths that load a saved post-EMA float checkpoint. Many of our quant-time and eval-time ablations didn't need fresh training. Estimated 3-5× ablation throughput at the same GPU cost.
- **A proper hparam sweep on the post-CaseOps stack**: we tried one set (the leader's) and it worked. We didn't search.
- **NUM_LAYERS=11 vs 12**: leader uses 11. The recurrence schedule on 11L (`encoder:[0,1,2,3,4,5,3,4,5] decoder:[5,6,7,8,9,10]` or similar) might be structurally cleaner than our 12L's overlap.

## Acknowledgements

Most credit goes to the public `openai/parameter-golf` participants whose record submissions we built on top of. Special thanks to whoever's on the GitHub PRs for #1626 (VarLen + fused MLP + multi-phase global SGD TTT, dexhunter), #1729 (lossless CaseOps, romeerp), #1787 (PR1787 base + SparseAttnGate, multiple), and #1851 (BOS-fixed SmearGate + LQER + Phased TTT, aquariouseworkman). Without those records, this session wouldn't have been possible at all.
