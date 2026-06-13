# Examples: World Model + VLA Integration

Concrete scenarios for applying [SKILL.md](SKILL.md).

---

## Example 1 — Review a New Integration PR

**User request:** "Check if our world model VLA branch is correct."

**Agent actions:**

1. Verify 4-module decomposition exists (VLM, frozen encoder, predictor, policy head).
2. Confirm two token types with separate `extract()` paths.
3. Confirm `predict_action()` does not import/call encoder or predictor.
4. Check robot batch returns both losses; video batch returns `wm_loss` only.
5. Flag if raw actions are passed directly to predictor (anti-pattern).

**Sample review comment:**

> 🔴 **Critical:** `predict_action` calls `vj_predictor` at line 142 — violates train-only WM contract; remove for deployment parity with baseline VLA.

---

## Example 2 — Scaffold a New Framework Class

**User request:** "Add world model to our QwenVLA baseline."

**Minimal `forward` skeleton:**

```python
def forward(self, examples):
    images, videos, langs = unpack(examples)
    has_action = "action" in examples[0]

  # 1. VLM
    inputs = self.vlm.build_inputs(images, langs, prompt_slots=...)
    out = self.vlm(**inputs, output_hidden_states=True)
    h_wm = extract_tokens(out.hidden_states[-1], self.wm_token_ids)
    h_pol = extract_tokens(out.hidden_states[-1], self.pol_token_ids)

  # 2. Frozen encoder
    with torch.no_grad():
        z = self.latent_encoder(videos)

  # 3. WM loss
    z_in, z_gt = split_temporal(z)
    z_pred = self.predictor(z_in, h_wm)
    wm_loss = F.l1_loss(z_pred, z_gt)

    if not has_action:
        return {"wm_loss": wm_loss}

  # 4. Policy
    pol_loss = self.policy_head(h_pol, actions, state)
    return {"action_loss": pol_loss, "wm_loss": self.lambda_wm * wm_loss}
```

---

## Example 3 — Write Method Section for a Paper

**Input:** Project uses V-JEPA2 + Qwen3-VL + flow-matching head, co-trained on Droid + SSv2.

**Output structure:**

1. **Baseline VLA** — single paragraph
2. **Latent world model branch** — encoder frozen, predictor architecture, teacher forcing
3. **Shared VLM tokenization** — CoT prompt, dual token sets (no architecture diagram duplication)
4. **Training objective** — equation for \(\mathcal{L}\), \(\lambda=0.1\), co-train data mix
5. **Inference** — explicitly state WM is dropped

---

## Example 4 — Config YAML for Co-Training

```yaml
framework:
  name: WorldModelVLA
  latent_encoder:
    checkpoint: path/to/vjepa2
  predictor:
    depth: 12
    num_heads: 8
    num_frames: 8
    num_wm_tokens_per_step: 8
  vlm:
    base: path/to/qwen3-vl
  policy_head:
    type: flow_matching
    action_horizon: 7

datasets:
  vla_data:
    CoT_prompt: "Task: {instruction}. Dynamics {wm_slots}. Actions {pol_slots}."
  video_data:
    CoT_prompt: "Task: {instruction}. Dynamics {wm_slots}."

trainer:
  lambda_wm: 0.1
  learning_rate:
    base: 3.0e-5
    vlm: 1.0e-5
    policy_head: 1.0e-4
```

---

## Example 5 — Ablation Experiment Matrix

| ID | WM | Co-train video | λ_wm | Expected use |
|----|----|----------------|------|--------------|
| A0 | ✗ | ✗ | — | Baseline VLA |
| A1 | ✓ | ✗ | 0.1 | Robot-only WM |
| A2 | ✓ | ✓ | 0.1 | Full recipe (VLA-JEPA) |
| A3 | ✓ | ✓ | 0.0 | Sanity (should ≈ A0) |
| A4 | ✓ | ✓ | 1.0 | Over-weighted dynamics |

Report sim success rate (not wm_loss alone) as primary metric.
