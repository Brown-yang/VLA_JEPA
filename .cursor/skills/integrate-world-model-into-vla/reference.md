# Reference: Latent World Model + VLA Integration

Extended research notes for [SKILL.md](SKILL.md). Read when implementing non-trivial variants or writing paper methodology sections.

---

## 1. Problem Formulation

**Baseline VLA** learns \(\pi_\theta(a_{t:t+H} \mid o_t, \ell)\) where \(o_t\) is an image observation and \(\ell\) is language.

**World-model-augmented VLA** adds auxiliary latent dynamics:

\[
\mathcal{L} = \mathcal{L}_{\text{policy}} + \lambda_{\text{wm}} \mathcal{L}_{\text{wm}}
\]

where

\[
\mathcal{L}_{\text{wm}} = \mathbb{E}\left[\left\| f_\psi(z_{1:T-1}, h_{\text{wm}}) - z_T \right\|_1 \right]
\]

- \(z_{1:T} = E_{\text{frozen}}(\text{video}_{1:T})\): latent states from a frozen encoder \(E\)
- \(h_{\text{wm}} = \text{Extract}_{\text{VLM}}(\text{prompt with WM tokens})\): condition from VLM hidden states
- \(f_\psi\): trainable action-conditioned predictor

Policy loss \(\mathcal{L}_{\text{policy}}\) uses a **separate** VLM extraction \(h_{\text{pol}}\) (policy tokens), preserving decoupled roles.

---

## 2. Design Space

### 2.1 Where to place the world model

| Placement | Pros | Cons |
|-----------|------|------|
| **Parallel branch (recommended)** | Clean inference; modular ablation | Requires dual data (image+video) |
| Serial: VLM → WM → policy | Theoretically compositional | Inference coupling; error propagation |
| WM as auxiliary VLM layers | Single forward | Hard to freeze encoder; conflates losses |

VLA-JEPA uses **parallel branch + shared VLM forward**.

### 2.2 Conditioning signal

| Signal | Alignment with language | Compute |
|--------|-------------------------|---------|
| VLM hidden states at special tokens | High | Medium |
| Pooled VLM CLS | Medium | Low |
| Raw action vectors | Low (bypasses VLM) | Low |
| Separate small transformer on images | Medium | High |

**Research recommendation:** VLM hidden states at **slot-filled special tokens** under a CoT template.

### 2.3 Prediction target

| Target | Loss | Notes |
|--------|------|-------|
| Next-frame latents (teacher forcing) | L1 / cosine | VLA-JEPA default |
| Multi-step rollout | Accumulated L1 | Exposure bias risk |
| Latent contrastive (JEPA) | InfoNCE | Needs negative sampling |
| Pixel reconstruction | MSE | Avoid for VLA fusion |

### 2.4 Encoder choices

- **V-JEPA2**: Spatiotemporal ViT, strong video prior, `get_vision_features()` API.
- **Alternatives**: VideoMAE encoder, R3M, VC-1 — keep API `(B, T, C, H, W) → (B, N, D)`.
- Always **freeze** during initial integration; unfreeze only in late-stage ablations.

---

## 3. Token Bridge Pattern (Detailed)

### 3.1 Two-stream extraction

After one VLM forward with `output_hidden_states=True`:

```python
H = outputs.hidden_states[-1]  # [B, L, D_vlm]

h_wm  = H[is_wm_token].view(B, N_wm, D_vlm)
h_pol = H[is_pol_token].view(B, N_pol, D_vlm)
```

### 3.2 Token budget rules

Let \(T' = T / \text{tubelet\_size}\) be latent time steps.

- WM tokens per step: `num_wm_tokens_per_step` (e.g. 8)
- WM prompt length: \((T' - 1) \times \text{num\_wm\_tokens\_per\_step}\)
- Policy tokens per instruction: fixed (e.g. 32), independent of \(T\)

Mismatch between prompt token count and predictor `num_add_tokens` breaks attention masks.

### 3.3 Vocabulary extension

```python
for i in range(max_wm_tokens):
    tokenizer.add_tokens([f"<|wm_{i}|>"], special_tokens=True)
tokenizer.add_tokens(["<|policy_cond|>"], special_tokens=True)
model.resize_token_embeddings(len(tokenizer))
```

Initialize new rows with mean of existing embeddings (optional stability trick).

---

## 4. Predictor Internals (AC Transformer)

Canonical stack (from V-JEPA AC predictor):

1. **Embed latents** → predictor dimension
2. **Encode conditions** → same dimension per WM token
3. **Interleave** per frame: `[wm_t | spatial_t]`
4. **Causal mask** over frames (block attention to future time)
5. **3D RoPE** on frame / height / width for spatial tokens; temporal RoPE on WM tokens
6. **Output** spatial tokens only → project back to \(D_{\text{latent}}\)

Key hyperparameters: `depth`, `num_heads`, `num_add_tokens`, `is_frame_causal=True`.

---

## 5. Multi-View and Multi-Resolution

### Dual resolution

| Stream | Typical size | Consumer |
|--------|--------------|----------|
| `image` | 224×224 | VLM |
| `video` | 256×256 | WM encoder |

Different resolutions are intentional — do not force a single resize without ablation.

### Multi-view

Encode each view: `[B*V, T, C, H, W] → features`, then concat along feature dim:

```python
z = torch.cat(torch.chunk(z, V, dim=0), dim=2)  # [B, N, V*D]
```

Predictor `embed_dim` must equal `encoder.hidden_size * num_views`.

---

## 6. Training Schedules

### Phase A — Robot + video co-train (pretrain)

- Dataloaders: LeRobot + egocentric video (SSv2-style)
- Loss: robot `(L_pol + λ L_wm)`, video `(L_wm)`
- Steps: 50k+ with cosine LR, warmup 5k

### Phase B — Robot fine-tune (downstream)

- Single robot mixture (LIBERO, Bridge, etc.)
- Both losses on every batch
- May load Phase A checkpoint partial

### Gradient flow summary

```
L_wm  → predictor → wm_condition_tokens → VLM
L_pol → policy_head → policy_condition_tokens → VLM
video → encoder (stopped)
```

---

## 7. Evaluation Protocol

### Training metrics

- `wm_loss` (latent L1)
- `action_loss` / policy MSE on held-out chunks
- Optional: linear probe on `h_wm` for future frame retrieval

### Downstream (deployment metrics)

- **Must use WM-free inference**
- Sim benchmarks: LIBERO, SimplerEnv, etc.
- Report success rate vs pure VLA at equal inference cost

### Fair comparison

| Method | Inference FLOPs | Extra training data |
|--------|-----------------|---------------------|
| Baseline VLA | 1× VLM + policy | Robot only |
| VLA + WM (this skill) | **Same** | Robot + optional video |

---

## 8. Paper / Report Writing Snippets

**Method (one paragraph):**

> We augment a vision-language-action model with a frozen latent video encoder and a lightweight action-conditioned predictor. A shared VLM processes the current observation and instruction, producing two sets of special tokens: world-model tokens that condition latent future-state prediction, and policy tokens that drive a flow-matching action head. The world model is trained with teacher-forced latent regression and provides auxiliary supervision only; it is discarded at inference time.

**Claim boundaries:**

- Say: "dynamics-aware representation learning", "latent future consistency"
- Avoid: "model-based planning at test time" unless rollout policy is actually used

---

## 9. Porting to Other Codebases

Minimum files to add/change:

| File | Responsibility |
|------|----------------|
| `framework/world_model_vla.py` | `__init__`, `forward`, `predict_action` |
| `modules/world_model/predictor.py` | AC transformer |
| `dataloader/*.py` | Add `video` field, horizons |
| `training/train_cotrain.py` | Dual dataloader, dual backward |
| `config/*.yaml` | `vj2_model`, `CoT_prompt`, `λ_wm` |

Registry pattern: `@FRAMEWORK_REGISTRY.register("WorldModelVLA")`.

---

## 10. Canonical Code Map (VLA-JEPA)

| Concept | Implementation |
|---------|----------------|
| Framework class | `VLA_JEPA` in `VLA_JEPA.py` |
| WM tokens | `<\|action_{i}\|>` |
| Policy tokens | `<\|embodied_action\|>` |
| Encoder | `AutoModel.from_pretrained(vjepa2-...)` |
| Predictor | `VisionTransformerPredictorAC` |
| λ_wm | `0.1` in `forward()` return |
| Co-train | `train_vlajepa_cotrain.py` |

---

## 11. FAQ

**Q: Can I use a single special token for both WM and policy?**  
A: Not recommended. Gradients compete; ablations typically show degraded policy performance.

**Q: Must WM and policy share the same VLM forward?**  
A: Recommended for efficiency and shared visual grounding. Two forwards doubles VLM cost.

**Q: What if I only have images, no video clips?**  
A: Duplicate frames or use short sliding windows from trajectory buffers; quality degrades vs true video.

**Q: Should wm_loss backprop into the encoder?**  
A: Start with frozen encoder. Unfreezing is an advanced ablation, not the default recipe.
