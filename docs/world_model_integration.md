# VLA-JEPA：世界模型融入 VLA 的技术说明

本文档说明 VLA-JEPA 如何将 **V-JEPA2 潜空间世界模型（Latent World Model）** 融入标准 **Vision-Language-Action（VLA）** 流水线，涵盖架构、数据流、训练目标与推理行为。对应代码入口为 `starVLA/model/framework/VLA_JEPA.py`。

---

## 1. 设计动机

传统 VLA 通常只做：

```
(图像, 语言指令) → 动作序列
```

VLA-JEPA 在此基础上增加一条 **动力学约束**：

```
(历史视频潜表征, VLM 动作表征) → 未来视频潜表征
```

核心思想：让 Qwen-VL 在 prompt 中生成的 **动作相关 token** 不仅能驱动动作头（Action Head），还要能 **在 V-JEPA 潜空间中预测“世界如何演化”**。这样动作表征与可预测的未来动态对齐，形成论文中的 **Latent World Model** 监督。

---

## 2. 整体架构

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         VLA_JEPA (统一前向)                              │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌──────────────┐     action_tokens          ┌─────────────────────┐   │
│  │  Qwen3-VL    │ ─────────────────────────► │ VisionTransformer   │   │
│  │  (可训练)    │     (世界模型条件)          │ PredictorAC         │   │
│  └──────┬───────┘                            │ (vj_predictor,可训练)│   │
│         │                                    └──────────▲──────────┘   │
│         │ embodied_action_tokens                        │               │
│         ▼                                               │ input_states  │
│  ┌──────────────┐                            ┌──────────┴──────────┐   │
│  │ Flow Matching│                            │ V-JEPA2 Encoder     │   │
│  │ Action Head  │                            │ (vj_encoder, 冻结)  │   │
│  └──────────────┘                            └──────────▲──────────┘   │
│         ▲                                               │               │
│         │ 动作标签                                       │ 视频 clip      │
│         │                                               │               │
└─────────┴───────────────────────────────────────────────┴───────────────┘
```

### 2.1 四大组件

| 组件 | 类/模块 | 预训练来源 | 训练时是否更新 |
|------|---------|------------|----------------|
| VLM 骨干 | `qwen_vl_interface` | Qwen3-VL-2B | 是（较低学习率） |
| 世界模型编码器 | `vj_encoder` | `facebook/vjepa2-vitl-fpc64-256` | **否**（`torch.no_grad()`） |
| 世界模型预测器 | `vj_predictor` | 随机初始化 | 是 |
| 动作头 | `action_model` | Flow Matching (GR00T 风格) | 是 |

世界模型相关实现位于：

- `starVLA/model/modules/world_model/vj2_predictor.py` — 预测器主体
- `starVLA/model/modules/world_model/vj2_modules.py` — ACBlock、因果 RoPE 注意力
- `starVLA/model/modules/world_model/vj2_tensors.py` — 权重初始化工具

---

## 3. 关键桥梁：双类特殊 Token

世界模型与动作头 **共享同一个 Qwen-VL 前向**，但通过 **不同特殊 token** 分流 hidden states：

| Token 类型 | 示例 | 数量（默认配置） | 用途 |
|------------|------|------------------|------|
| **Action tokens** | `<|action_0|>` … `<|action_N|>` | 每时间步 8 个 × (T−1) 步 | 送入 `vj_predictor` 作为世界模型条件 |
| **Embodied action token** | `<|embodied_action|>` | 每条指令 32 个 | 送入 `action_model` 预测机器人动作 |

### 3.1 Prompt 模板（CoT 风格）

**机器人数据**（`datasets.vla_data.CoT_prompt`）：

```
Your task is {instruction}. Infer the temporal dynamics from frames {actions} 
and produce the corresponding policy actions {e_actions}.
```

- `{actions}` → 替换为连续 `<|action_i|>` 占位（`replace_prompt`）
- `{e_actions}` → 替换为连续 `<|embodied_action|>`（`embodied_replace_prompt`）

**人类视频数据**（`datasets.video_data.CoT_prompt`）：

```
Your task is {instruction}. Infer the temporal dynamics of future frames {actions}.
```

- 仅含 `{actions}`，无真实机器人动作标签，只训练世界模型分支。

Token 在 `VLA_JEPA.__init__` 中通过 `expand_tokenizer()` 注册，并 `resize_token_embeddings` 扩展 Qwen 词表。

---

## 4. 前向数据流（训练）

以下对应 `VLA_JEPA.forward()` 的四个步骤。

### Step 0：Batch 输入格式

每个 sample 为字典：

```python
{
    "image":  [PIL.Image, ...],           # 多视角当前帧，供 Qwen-VL，通常 224px
    "video":  np.ndarray [V, T, H, W, 3],  # 多视角视频 clip，供 V-JEPA，通常 256px
    "lang":   str,                        # 任务指令
    "action": np.ndarray [T_act, D],    # 机器人动作（仅 VLA 数据）
    "state":  np.ndarray [1, D_state],    # 可选 proprio
}
```

- **双分辨率**：VLM 用 `resolution_size`（224），世界模型用 `video_resolution_size`（256）。
- **双视角**：`V=2` 时，encoder 输出在特征维拼接（`embed_dim = hidden_size * 2`）。

### Step 1：Qwen-VL 编码 → 提取两类 token

```python
qwenvl_outputs = self.qwen_vl_interface(**qwen_inputs, output_hidden_states=True)
last_hidden = qwenvl_outputs.hidden_states[-1]  # [B, L, H]

action_tokens = last_hidden[action_indices].view(B, -1, H)           # → 世界模型
embodied_action_tokens = last_hidden[embodied_action_indices].view(B, -1, H)  # → 动作头
```

**要点**：世界模型不直接使用原始动作向量，而是使用 **VLM 在 CoT prompt 条件下生成的 action token 隐状态**，实现 VLM 与世界模型的表征对齐。

### Step 2：V-JEPA2 编码器（冻结）

```python
with torch.no_grad():
    video_embeddings = self.vj_encoder.get_vision_features(pixel_values_videos=...)
    # 多视角: concat along feature dim → [B, T' * tokens_per_frame, V * embed_dim]
```

- `T' = T // tubelet_size`（时间 tubelet 下采样）
- 编码器权重来自 HuggingFace `vjepa2-vitl-fpc64-256`，全程不反传梯度。

### Step 3：世界模型预测器 → wm_loss

```python
input_states = video_embeddings[:, : (T'-1) * tokens_per_frame, :]  # 前 T'-1 帧
gt_states      = video_embeddings[:, (T'-1) * tokens_per_frame :, :]  # 最后一帧

predicted_states = self.vj_predictor(input_states, action_tokens)

wm_loss = L1(predicted_states, gt_states)
```

**VisionTransformerPredictorAC** 内部逻辑：

1. `predictor_embed`：潜特征映射到 predictor 维度
2. `action_encoder`：将 Qwen 的 `action_tokens` 映射到同维度
3. 按时间步将 **action tokens 与 spatial tokens 交错拼接**
4. 多层 `ACBlock`（Action-Conditioned + 帧级因果 mask + 3D RoPE）
5. 去掉 action 位置，只保留 frame tokens，`predictor_proj` 映射回 encoder 维度

预测目标是 **teacher forcing**：用前 `T'-1` 帧潜状态 + 条件，预测第 `T'` 帧潜状态。

### Step 4：动作头 → action_loss（仅机器人数据）

```python
action_loss = self.action_model(embodied_action_tokens, actions_target, state)
return {"action_loss": action_loss, "wm_loss": wm_loss * 0.1}
```

- `actions_target`：取轨迹末尾 `future_action_window_size + 1` 步
- Flow Matching 头以 `embodied_action_tokens` 为条件，回归连续动作
- **`wm_loss` 权重固定为 0.1**（在 `forward` 返回值中缩放）

### 纯视频数据分支

若 batch 中无 `"action"` 字段：

```python
return {"wm_loss": teacher_forcing_wm_loss}  # 仅世界模型损失
```

用于 SSv2 等人类视频联合预训练（`train_vlajepa_cotrain.py`）。

---

## 5. 推理时的行为（重要）

`predict_action()` **不调用世界模型**：

```python
# 仅: Qwen-VL → embodied_action_tokens → action_model.predict_action()
return {"normalized_actions": ...}
```

世界模型仅在 **训练阶段** 提供辅助监督；部署与 LIBERO/SimplerEnv 评测走标准 VLA 推理路径。这降低了推理延迟，同时保留训练时的动力学正则。

---

## 6. 训练策略

### 6.1 联合训练（Co-train）

脚本：`scripts/vlajepa_cotrain.sh` → `train_vlajepa_cotrain.py`

每个 optimization step 内 **顺序执行两次 backward**：

| 步骤 | 数据 | 损失 |
|------|------|------|
| 1 | `batch_vla`（机器人，如 Droid） | `action_loss + 0.1 * wm_loss` |
| 2 | `batch_vlm`（人类视频，如 SSv2） | `wm_loss` |

两个 DataLoader 交替取 batch，共享同一套模型参数。

### 6.2 机器人微调（Fine-tune）

脚本：`scripts/vlajepa_robot_ft.sh` → `train_vlajepa_video.py`

仅使用机器人 LeRobot 数据，典型目标为 LIBERO 等下游任务。

### 6.3 学习率分组（示例）

来自 `scripts/config/vlajepa_cotrain.yaml`：

```yaml
learning_rate:
  base: 3.0e-05          # vj_predictor 等默认模块
  qwen_vl_interface: 1.0e-05
  action_model: 1.0e-04
```

可通过 `trainer.freeze_modules` 冻结指定子模块（逗号分隔模块路径）。

### 6.4 梯度流向小结

```
                    ┌─ wm_loss ──► vj_predictor (可训练)
                    │              action_tokens ◄── Qwen-VL (可训练，经 action_indices 回传)
vj_encoder (冻结) ───┤
                    └─ action_loss ──► action_model (可训练)
                                       embodied_action_tokens ◄── Qwen-VL (可训练)
```

`vj_encoder` 不参与优化；世界模型对 VLM 的梯度通过 **action_tokens 位置的 hidden states** 回传。

---

## 7. 数据层如何支撑世界模型

### 7.1 机器人数据（LeRobot）

`build_dataloader(..., dataset_py="lerobot_datasets")`：

- `video_horizon` = `framework.vj2_model.num_frames`（默认 8）
- `action_horizon` = `framework.action_model.action_horizon`（默认 7）
- 同时返回当前帧 `image` 与视频 clip `video`

### 7.2 人类视频（SSv2 等）

`build_dataloader(..., dataset_py="video_datasets")`：

- 从视频目录 + CSV 文本描述加载
- `collate_fn` 构造无 `action` 字段的 sample，仅训练 `wm_loss`
- 单视角视频会 **复制为双视角** 以匹配 encoder 的多视角设定

---

## 8. 配置参数速查

`framework.vj2_model` 段（`scripts/config/vlajepa_cotrain.yaml`）：

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `base_encoder` | vjepa2 路径 | 冻结编码器权重 |
| `depth` | 12 | 预测器 Transformer 层数 |
| `num_heads` | 8 | 预测器注意力头数 |
| `num_frames` | 8 | 输入视频帧数（需被 tubelet_size 整除） |
| `num_action_tokens_per_timestep` | 8 | 每时间步插入的 action token 数 |
| `special_action_token` | `<\|action_{}\|>` | 世界模型条件 token 模板 |
| `embodied_action_token` | `<\|embodied_action\|>` | 动作头条件 token |
| `num_embodied_action_tokens_per_instruction` | 32 | 每条指令的 embodied token 数 |

---

## 9. 与纯 VLA（如 starVLA baseline）的差异

| 维度 | 纯 VLA | VLA-JEPA |
|------|--------|----------|
| 输入 | 图像 + 语言 | 图像 + 语言 + **视频 clip** |
| VLM 输出用途 | 直接接动作头 | 分流为 **世界模型条件** + **动作头条件** |
| 额外模块 | 无 | V-JEPA encoder + AC Predictor |
| 训练损失 | `action_loss` | `action_loss + 0.1 * wm_loss`（机器人）；可仅用 `wm_loss`（视频） |
| 推理 | VLM → 动作头 | **相同**（世界模型不参与） |
| 数据 | 机器人轨迹 | 机器人 + 可选人类视频联合训练 |

---

## 10. 代码索引

| 功能 | 文件路径 |
|------|----------|
| 模型组装与前向 | `starVLA/model/framework/VLA_JEPA.py` |
| 世界模型预测器 | `starVLA/model/modules/world_model/vj2_predictor.py` |
| 注意力与 ACBlock | `starVLA/model/modules/world_model/vj2_modules.py` |
| 联合训练循环 | `starVLA/training/train_vlajepa_cotrain.py` |
| 机器人微调 | `starVLA/training/train_vlajepa_video.py` |
| DataLoader 工厂 | `starVLA/dataloader/__init__.py` |
| 训练配置 | `scripts/config/vlajepa_cotrain.yaml` |
| LIBERO 评测接口 | `examples/LIBERO/model2libero_interface.py` |

---

## 11. 一句话总结

**VLA-JEPA 将世界模型融入 VLA 的方式是：在共享的 Qwen-VL 表征空间中定义“动作 token”，用其条件化 V-JEPA 潜空间预测器去拟合未来帧潜特征（wm_loss），同时用独立的 embodied token 驱动动作头（action_loss）；编码器冻结、预测器与 VLM 联合训练，推理时丢弃世界模型，仅保留增强后的 VLA 策略。**

---

*文档版本：基于仓库当前 `VLA_JEPA.py` 实现整理。若配置或权重系数有更新，以代码为准。*
