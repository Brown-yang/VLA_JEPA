---
name: integrate-world-model-into-vla
description: >-
  Research-grade workflow for integrating latent world models (e.g., JEPA-style
  predictors) into Vision-Language-Action (VLA) systems. Covers architecture
  decomposition, dual-token conditioning, latent dynamics losses, co-training,
  and train-vs-inference separation. Use when designing or implementing world
  model + VLA fusion, wm_loss, action-conditioned predictors, VLA-JEPA-style
  pipelines, or reviewing robotics papers that add dynamics supervision to VLAs.
---

# Integrate World Model into VLA

General methodology distilled from latent-world-model VLA research (canonical reference: **VLA-JEPA**). Apply this skill when extending a VLA with **dynamics-aware auxiliary supervision** without changing deployment inference.

## Core Principle

> **Train with a world model; deploy without it.**

Add a latent dynamics branch that regularizes the VLM representation during training. At inference, keep the standard VLA path: `(image, language) → policy head → actions`.

## When to Use This Pattern

| Scenario | Fit | Notes |
|----------|-----|-------|
| Robot demos + human egocentric video available | ✅ Strong | Co-train `action_loss` + `wm_loss` |
| Only robot trajectories with short video clips | ✅ Good | Robot-only `action_loss + wm_loss` |
| Pixel-level video generation required at inference | ❌ Poor | Use generative video models instead |
| Real-time control with strict latency budget | ✅ Good | WM is training-only, zero inference overhead |
| Need model-based planning at test time | ⚠️ Caution | Requires rollout policy (not covered here) |

## Architecture Template

Decompose into **four modules** with explicit train/freeze policy:

```
┌─────────────┐   wm_condition_tokens    ┌──────────────────┐
│ VLM backbone│ ───────────────────────► │ Latent predictor │──► wm_loss
│ (trainable) │                          │ (trainable)      │
└──────┬──────┘                          └────────▲─────────┘
       │ policy_condition_tokens                   │ past latent states
       ▼                                           │
┌─────────────┐                          ┌─────────┴────────┐
│ Policy head │ ◄── action labels        │ Latent encoder   │ ◄── video clip
│ (trainable) │                          │ (usually FROZEN) │
└─────────────┘                          └──────────────────┘
```

| Module | Typical source | Gradients | Key constraint |
|--------|----------------|-----------|----------------|
| VLM | Qwen-VL, LLaVA, etc. | Yes (lower LR) | Must support `output_hidden_states=True` |
| Latent encoder | V-JEPA, DINO-video, R3M | **Frozen** (`no_grad`) | Stable pretrained video features |
| Latent predictor | New Transformer | Yes | Action-conditioned, causal over time |
| Policy head | Flow matching / diffusion / MLP | Yes | Same API as baseline VLA |

## Design Workflow (Follow in Order)

Copy and track:

```
Integration Progress:
- [ ] 1. Define representation space (latent vs pixel)
- [ ] 2. Choose conditioning interface (tokens vs vectors)
- [ ] 3. Split VLM outputs (wm vs policy streams)
- [ ] 4. Specify predictor + loss (teacher forcing)
- [ ] 5. Align data schema (image + video + action)
- [ ] 6. Compose losses + training schedule
- [ ] 7. Verify inference path excludes world model
- [ ] 8. Document ablations and gradient paths
```

### Step 1 — Representation Space

Prefer **frozen pretrained latent encoders** over end-to-end pixels:

- ✅ Lower compute; stable targets; matches JEPA literature.
- ✅ Encoder input: short clip `[B, V, T, C, H, W]` at **WM resolution** (often higher than VLM image size).
- ✅ Output: spatiotemporal tokens `[B, N_tokens, D_latent]`.

**Document:**
- Encoder checkpoint path (e.g., `facebook/vjepa2-vitl-fpc64-256`)
- `tubelet_size` (temporal downsampling factor, typically 2 or 4)
- Tokens per frame (e.g., `(H/patch_size) × (W/patch_size)`)
- Multi-view concat rule (concat along feature dim or batch dim)

**Common pitfall:** Forgetting to account for `tubelet_size` when computing `T' = T // tubelet_size` for predictor input.

### Step 2 — Conditioning Interface (Critical Design Choice)

**Recommended (token bridge):** Extend VLM vocabulary with special tokens; extract their **last-layer hidden states** as world-model conditions.

| Token role | Purpose | Consumed by | Gradient source |
|------------|---------|-------------|----------------|
| `wm_condition` (e.g. `<\|action_i\|>`) | Latent dynamics / temporal reasoning | Latent predictor | `wm_loss` |
| `policy_condition` (e.g. `<\|embodied_action\|>`) | Low-level control | Policy head | `action_loss` |

**Why separate tokens?**
- Prevents gradient conflict (wm_loss and action_loss pull in different directions)
- Enables modular ablation (can disable WM without touching policy)
- Matches human reasoning: "what will happen" vs "what to do"

**Avoid** feeding raw action vectors directly into the predictor if the goal is **VLM–dynamics alignment** — raw actions bypass the language backbone and lose grounding.

Register tokens in `expand_tokenizer()` + `resize_token_embeddings()`.

### Step 3 — CoT-Style Prompts

Use explicit prompt slots so token positions are deterministic:

```python
# Robot data (has action labels)
robot_prompt = "Your task is {instruction}. Infer the temporal dynamics from frames {wm_slots} and produce the corresponding policy actions {policy_slots}."

# Video data (no action labels)
video_prompt = "Your task is {instruction}. Infer the temporal dynamics of future frames {wm_slots}."
```

Replace `{wm_slots}` / `{policy_slots}` with repeated special tokens **before** tokenization:

```python
wm_replace = "".join([f"<|action_{i}|>" * num_tokens_per_step for i in range(T-1)])
policy_replace = "<|embodied_action|>" * num_policy_tokens

prompt = template.format(
    instruction=lang,
    wm_slots=wm_replace,
    policy_slots=policy_replace
)
```

Index them via `torch.isin(input_ids, token_id_list).nonzero()`.

### Step 4 — Latent Predictor

Implement an **action-conditioned** spatiotemporal Transformer:

**Architecture stack:**

1. `predictor_embed`: `D_latent → D_pred` (map encoder features to predictor dim)
2. `condition_encoder`: `D_vlm → D_pred` (map VLM hidden states to predictor dim)
3. **Per timestep:** interleave `[condition_tokens | spatial_tokens]`
   - Example: `[wm_0..wm_7 | patch_0..patch_255]` for each frame
4. **Causal attention** over time (no future leakage)
   - Build block-diagonal mask: frame `t` can attend to frames `≤ t`
5. Strip condition tokens; `predictor_proj`: `D_pred → D_latent`

**Teacher forcing target:**

```python
# Split encoder output into context and target
T_latent = T // tubelet_size
tokens_per_frame = (H // patch_size) * (W // patch_size)

input_states = latents[:, : (T_latent - 1) * tokens_per_frame, :]  # frames 0..T-2
gt_states    = latents[:, (T_latent - 1) * tokens_per_frame :, :]  # frames 1..T-1

# Predict next-frame latents autoregressively (teacher forcing)
pred_states = predictor(input_states, wm_condition_tokens)

# L1 loss (or smooth L1 / cosine similarity)
wm_loss = F.l1_loss(pred_states, gt_states, reduction="mean")
```

**Key hyperparameters:**
- `depth`: number of transformer layers (12-24 typical)
- `num_heads`: attention heads (8-16)
- `num_add_tokens`: condition tokens per timestep (matches `num_tokens_per_step`)
- `is_frame_causal=True`: enforce temporal causality

### Step 5 — Policy Branch (Unchanged Semantics)

```python
# Extract policy tokens from VLM hidden states
policy_tokens = last_hidden[policy_indices].view(B, -1, D_vlm)

# Standard policy head forward (same as baseline VLA)
policy_loss = policy_head(policy_tokens, action_targets, state)
```

Keep policy head API identical to baseline VLA so benchmarks and deployment wrappers stay compatible.

**Action target alignment:**
- Take last `action_horizon` steps from trajectory
- Match policy head's chunk size (e.g., 6-10 steps)
- Normalize actions using dataset statistics

### Step 6 — Data Schema

Each training sample should provide:

```python
{
    "image":  List[PIL.Image],         # Multi-view current frame, VLM resolution (e.g., 224×224)
    "video":  np.ndarray [V,T,H,W,C],  # Multi-view video clip, WM resolution (e.g., 256×256)
    "lang":   str,                     # Task instruction
    "action": np.ndarray [T_a, D_a],   # Robot only: action trajectory
    "state":  np.ndarray [D_s],        # Optional: proprioceptive state
}
```

**Critical rules:**

- `video_horizon` == WM `num_frames` (must be divisible by encoder `tubelet_size`)
- `action_horizon` aligns with policy chunk size
- Video-only batches: **omit `"action"` key** → skip `policy_loss`
- Multi-view: `V=2` typical (wrist + third-person), concat along feature dim in encoder

**Dual resolution rationale:**
- VLM uses lower resolution (224) for efficiency
- WM encoder uses higher resolution (256) for better spatiotemporal features
- Do NOT force single resize without ablation

### Step 7 — Loss Composition

| Data type | Loss | Weight |
|-----------|------|--------|
| Robot | `policy_loss + λ_wm * wm_loss` | `λ_wm = 0.1` (start) |
| Human video | `wm_loss` only | `λ_wm = 1.0` |

**Co-training loop** (two dataloaders, shared weights):

```python
for step in range(max_steps):
    # Robot batch
    batch_robot = next(robot_loader)
    optimizer.zero_grad()
    out_robot = model(batch_robot)  # {"action_loss": ..., "wm_loss": ...}
    loss_robot = out_robot["action_loss"] + lambda_wm * out_robot["wm_loss"]
    accelerator.backward(loss_robot)
    optimizer.step()
    lr_scheduler.step()
    
    # Video batch
    batch_video = next(video_loader)
    optimizer.zero_grad()
    out_video = model(batch_video)  # {"wm_loss": ...}
    loss_video = out_video["wm_loss"]
    accelerator.backward(loss_video)
    optimizer.step()
    lr_scheduler.step()
```

**Note:** This is **two optimizer steps per outer loop** — `max_steps=50k` means 100k actual weight updates. Adjust LR scheduler accordingly.

**Alternative:** Single combined backward with batch-type mask (harder to debug, not recommended for initial implementation).

### Step 8 — Inference Contract

`predict_action(images, instruction, state)` must **NOT** call encoder or predictor:

```python
@torch.inference_mode()
def predict_action(self, images, instruction, state=None):
    # 1. VLM forward (same as training)
    inputs = self.vlm.build_inputs(images, instruction, prompt_slots=...)
    out = self.vlm(**inputs, output_hidden_states=True)
    
    # 2. Extract ONLY policy tokens
    policy_tokens = out.hidden_states[-1][policy_indices].view(B, -1, D)
    
    # 3. Policy head inference (no WM)
    actions = self.policy_head.predict(policy_tokens, state)
    
    return {"normalized_actions": actions.cpu().numpy()}
```

**Verification:**
- Add assertion: `assert not (self.vj_encoder.training or self.vj_predictor.training)`
- Unit test: mock encoder/predictor with call counters → should be zero
- Benchmark: inference latency should match baseline VLA ± 5%

## LR and Freezing Defaults

```yaml
learning_rate:
  base: 3e-5           # predictor + misc trainable modules
  vlm: 1e-5            # VLM backbone (lower to preserve pretrained features)
  policy_head: 1e-4    # policy head (higher for faster adaptation)

freeze_modules: ""     # e.g. "vj_encoder" if not hard-frozen in code
```

**Hard-freeze encoder in forward:**

```python
with torch.no_grad():
    video_embeddings = self.vj_encoder.get_vision_features(videos)
```

This ensures encoder never receives gradients regardless of config.

## Ablation Checklist (Research Quality)

Document these in papers / tech reports:

- [ ] **A0:** WM off (pure VLA baseline) — establishes performance floor
- [ ] **A1:** WM on, frozen VLM — tests if WM helps without VLM adaptation
- [ ] **A2:** WM on, joint VLM finetune — full recipe (recommended)
- [ ] **A3:** Robot-only vs robot+video co-train — measures video data value
- [ ] **A4:** Raw action conditioning vs VLM token conditioning — validates token bridge
- [ ] **A5:** λ_wm sweep (0.0, 0.05, 0.1, 0.5, 1.0) — sensitivity analysis
- [ ] **A6:** Inference with vs without WM — should be identical (sanity check)

**Primary metric:** Downstream task success rate (LIBERO, SimplerEnv, etc.), NOT wm_loss.

## Anti-Patterns

| Anti-pattern | Why it fails | Fix |
|--------------|--------------|-----|
| WM in inference loop | Latency overhead, no trained dependency | Remove from `predict_action()` |
| Same tokens for WM and policy | Conflicting gradients; entangled representations | Use separate token types |
| Train encoder end-to-end early | Unstable targets, catastrophic forgetting | Freeze encoder initially |
| Pixel MSE as WM loss | Dominates capacity; fights VLM features | Use latent L1 / cosine |
| No causal mask in predictor | Future leakage → inflated wm_loss | Build frame-causal attention mask |
| Forgetting `tubelet_size` | Shape mismatch in predictor | Always compute `T' = T // tubelet_size` |
| Single optimizer step for both losses | Unbalanced gradient magnitudes | Use two separate backward passes |

## Reference Implementation (This Repo)

| Artifact | Path | Key lines |
|----------|------|----------|
| Unified forward | `starVLA/model/framework/VLA_JEPA.py` | 131-275 |
| AC predictor | `starVLA/model/modules/world_model/vj2_predictor.py` | 138-196 |
| Attention blocks | `starVLA/model/modules/world_model/vj2_modules.py` | 437-502 (ACBlock) |
| Co-train trainer | `starVLA/training/train_vlajepa_cotrain.py` | 379-412 |
| Integration doc (CN) | `docs/world_model_integration.md` | Full technical spec |

For extended patterns, loss variants, and paper framing, see [reference.md](reference.md).

## Output Expectations

When implementing or reviewing under this skill, produce:

1. **Architecture diagram** (4 modules + tensor shapes at each connection)
2. **Token table** (names, counts, consumers, gradient sources)
3. **Loss table** (per dataset type, with λ values)
4. **Train vs inference** explicit diff (code snippet or pseudocode)
5. **Gradient path** note (what supervises VLM, what stays frozen)
6. **Ablation plan** (at least A0, A2, A5 from checklist)

Keep code changes minimal: one framework class, one predictor module, dataloader fields, trainer loss sum.

## Quick Start Checklist

For rapid prototyping:

```bash
# 1. Verify encoder checkpoint
python -c "from transformers import AutoModel; AutoModel.from_pretrained('facebook/vjepa2-vitl-fpc64-256')"

# 2. Test token registration
python -c "from transformers import AutoTokenizer; t = AutoTokenizer.from_pretrained('Qwen/Qwen3-VL-2B'); t.add_tokens(['<|wm_0|>']); print(len(t))"

# 3. Validate data schema
python -c "from your_dataloader import get_dataset; d = get_dataset(...); print(d[0].keys())"

# 4. Dry-run forward (no backward)
python your_framework.py --config debug.yaml --max_steps 1

# 5. Check inference path
python -c "from your_framework import Model; m = Model.from_pretrained(...); m.predict_action(...)"
```
