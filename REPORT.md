# Scalable Diffusion Models with Transformers — CS584 S26 Final Project Report

**Course:** CS584 Machine Learning, Illinois Institute of Technology, Spring 2026  
**Team:** Kadhiravan Gopal (A20603022) · Nithiyashree Gnanavelu (A20609622)  
**Paper:** Peebles & Xie, *Scalable Diffusion Models with Transformers*, ICCV 2023 · arXiv:2212.09748  
**Submission Date:** April 20, 2026

---

## Abstract

We implement and evaluate the Diffusion Transformer (DiT) architecture proposed by Peebles & Xie (2023), which replaces the conventional U-Net backbone in diffusion models with a Vision Transformer operating on latent patches. Starting from a DDPM baseline on BDD100K driving scenes, we progressively build toward a paper-exact implementation incorporating VAE latent-space diffusion, fixed 2D sinusoidal positional embeddings, class conditioning, and Classifier-Free Guidance (CFG). We validate architectural correctness on MNIST (all 10 digit classes clearly recognizable) and demonstrate class-conditional latent DiT on CIFAR-10 (correct color distributions per class). We analyze the gap between our results and the paper's FID of 2.27, attributing it primarily to dataset scale (70K vs 1.28M images), compute budget (500 epochs vs 7M steps), and resolution (32×32 vs 256×256 latents). Our MNIST results confirm the architecture is correctly implemented; CIFAR-10 results demonstrate learned class-conditional distributions in latent space.

---

## 1. Introduction

Denoising Diffusion Probabilistic Models (DDPMs) have become the dominant paradigm for image generation, typically using U-Net backbones with convolutional inductive biases. Peebles & Xie (2023) proposed replacing the U-Net with a pure transformer operating on latent image patches, demonstrating that transformer scaling laws apply to diffusion models: larger models with more GFLOPs consistently achieve lower FID scores.

Key contributions of the paper:
- Patch-based tokenization of VAE latents as transformer input sequences
- Adaptive Layer Norm Zero (AdaLN-Zero) for timestep and class conditioning
- Fixed 2D sinusoidal positional embeddings following ViT conventions
- DiT-XL/2 achieves FID 2.27 on class-conditional ImageNet 256×256

We implement this architecture from scratch in PyTorch and evaluate it under significant resource constraints compared to the original paper.

---

## 2. Background

### 2.1 DDPM (Ho et al., 2020)

The forward diffusion process adds Gaussian noise to a clean image over T timesteps:

```
q(xₜ | x₀) = N(xₜ; √ᾱₜ x₀, (1 - ᾱₜ)I)
```

A neural network learns to predict the added noise ε given the noisy image xₜ and timestep t:

```
L = E[||ε - εθ(xₜ, t)||²]
```

Generation proceeds by iteratively denoising from pure Gaussian noise xT toward a clean image x₀.

### 2.2 Latent Diffusion (Rombach et al., 2022)

Rather than diffusing in pixel space, latent diffusion models encode images to a compressed latent space using a frozen VAE, run diffusion in that compact space, then decode back to pixels. This dramatically reduces the number of tokens the transformer must process.

For a 256×256 image, the SD VAE (stabilityai/sd-vae-ft-mse) produces a 32×32×4 latent — a 64× spatial compression. Latents are scaled by 0.18215 to normalize variance.

### 2.3 DiT Architecture

DiT tokenizes the VAE latent into non-overlapping patches of size p×p, producing (H/p)×(W/p) tokens. Each token is processed by N transformer blocks using AdaLN-Zero conditioning, where the timestep (and optionally class label) modulates layer normalization parameters via a learned MLP.

AdaLN-Zero initializes the final modulation layer to zero, so at initialization each DiT block acts as an identity function — this stabilizes early training.

---

## 3. Implementation

### 3.1 Evolution of the Implementation

Our implementation evolved through five distinct phases, each addressing limitations discovered in the previous phase.

**Phase 1: DDPM + U-Net Baseline**

We first implemented vanilla DDPM with a U-Net backbone on BDD100K 64×64 driving scenes. The U-Net uses residual blocks, group normalization, sinusoidal timestep embeddings, and self-attention at the bottleneck. Training for 200 epochs produced FID ≈ 479 — effectively pure noise. Root cause: the U-Net lacked the capacity to model the complex multimodal distribution of driving scenes without class conditioning.

**Phase 2: Pixel-Space DiT on BDD100K**

We replaced the U-Net with DiT-S (depth=12, hidden=384, heads=6). At 64×64 with patch=2, this produces 1024 tokens — causing out-of-memory errors on both the RTX 5070 Ti and A100. Reducing to patch=4 (256 tokens) trained successfully but still produced FID ≈ 479. Conclusion: pixel-space diffusion is fundamentally insufficient for complex scenes; the VAE latent bottleneck is essential.

**Phase 3: Latent DiT on BDD100K**

We added the SD VAE encoder/decoder. The pipeline became: 64×64 RGB → VAE → 8×8×4 latent → 64 tokens → DiT-S. Training 564 epochs on Colab A100 produced real structure at epoch 322 — night driving color distribution, traffic light patterns, and rough scene geometry were visible. Training continued to overfit after epoch 322 due to the 70K vs 1.28M dataset size gap.

**Phase 4: Class-conditional DiT on MNIST**

To validate that the architecture is correctly implemented independent of dataset constraints, we added class label conditioning (digit 0–9) to the DiT. The label embedding is projected to the same dimension as the timestep embedding and summed before AdaLN-Zero. Training for 310 epochs on the RTX 5070 Ti produced clearly recognizable digits for all 10 classes, confirming the architecture is correct.

**Phase 5: Paper-exact Latent DiT on CIFAR-10**

We implemented all remaining paper-exact components: fixed 2D sinusoidal positional embeddings (replacing learnable parameters), VAE latent space, DiT-S/2 configuration, and CFG training with 10% null label dropout. CIFAR-10 32×32 images are upsampled to 256×256 before VAE encoding, producing 32×32×4 latents and 256 tokens at patch=2.

### 3.2 Architecture Details

**DiT Block:**
```
Input x (B, N, D)
     ↓
AdaLN-Zero → scale, shift, gate (from t_emb + label_emb)
     ↓
LayerNorm → scaled/shifted → Multi-head Self-Attention → gated residual
     ↓
LayerNorm → scaled/shifted → FFN (GELU) → gated residual
     ↓
Output x (B, N, D)
```

**Conditioning:**
```
t → sinusoidal embed → MLP → t_emb (D×4)
label → nn.Embedding(num_classes+1, D×4) → l_emb (D×4)
cond = t_emb + l_emb
```

The +1 in the embedding table is the null class index used for CFG training — during training, 10% of labels are replaced with the null class, teaching the model both conditioned and unconditioned generation.

**Fixed 2D Sinusoidal Positional Embedding:**

Following the original ViT and DiT paper, positional embeddings are computed as fixed sin/cos encodings over 2D grid coordinates, registered as a non-trainable buffer:

```python
def get_2d_sincos_pos_embed(embed_dim, grid_size):
    # Separate sin/cos encoding for H and W axes
    # Concatenated to form full embed_dim embedding per token
    # Registered as buffer — never updated during training
```

**Model Configurations:**

| Config | Depth | Hidden | Heads | Params |
|--------|-------|--------|-------|--------|
| DiT-S | 12 | 384 | 6 | 33M |
| DiT-B | 12 | 768 | 12 | 130M |
| DiT-L | 24 | 1024 | 16 | 458M |
| DiT-XL | 28 | 1152 | 16 | 675M |

We use DiT-S throughout for compute feasibility.

### 3.3 Training Setup

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW, lr=1e-4, weight_decay=0 |
| LR Schedule | Cosine annealing |
| EMA Decay | 0.9999 |
| Noise Schedule | Cosine (Nichol & Dhariwal, 2021) |
| Timesteps T | 1000 |
| CFG Dropout | 10% null labels |
| Batch Size | 128 (latent training) |
| Precision | float16 + GradScaler |

**Latent pre-encoding:** All training images are encoded to latents once before training begins and cached to disk. This eliminates the VAE forward pass from the training loop entirely, reducing epoch time from ~215s to ~20s.

**EMA:** We maintain an exponential moving average of model weights with decay 0.9999. All inference uses EMA weights, not raw training weights.

### 3.4 Inference

**DDIM Sampling:** Rather than the full 1000-step DDPM chain, we use DDIM (Song et al., 2021) which allows deterministic sampling in far fewer steps. We use 50 steps for standard inference.

**Classifier-Free Guidance:** At inference, the model is evaluated twice per step — once with the class label, once with the null label — and the outputs are combined:

```
ε_guided = ε_uncond + s × (ε_cond - ε_uncond)
```

where s is the guidance scale. Higher s produces sharper, more class-consistent images at the cost of diversity. We find s=7.0 works well for CIFAR-10.

---

## 4. Results

### 4.1 DDPM + U-Net Baseline

**Dataset:** BDD100K, 70K images, 64×64  
**FID:** 479 (effectively noise)  
**Conclusion:** U-Net at this scale cannot model complex unconditioned driving scene distributions.

### 4.2 Pixel-Space DiT on BDD100K

**Configuration:** DiT-S, patch=4, 256 tokens, pixel space  
**FID:** 479 (same as U-Net)  
**Conclusion:** Pixel-space diffusion at 64×64 is insufficient regardless of backbone architecture. The VAE bottleneck is necessary.

### 4.3 Latent DiT on BDD100K (Best Result: Epoch 322)

**Configuration:** DiT-S, patch=1, 64 tokens, 8×8×4 latent space  
**Training:** 564 epochs on A100, best at epoch 322  
**Result:** Generated samples show night driving color distribution, traffic light patterns, and rough scene structure. Overfitting occurs after epoch 322 due to 18× dataset size gap vs paper.

The generated images demonstrate that:
- The model learned the BDD100K color distribution (dark backgrounds, cyan/blue tones from artificial lighting)
- Some samples show distinct bright point sources resembling traffic lights
- Rough horizontal structure resembling roads is visible in some samples

### 4.4 Class-conditional DiT on MNIST (Architecture Validation)

**Configuration:** ConditionalDiT, patch=2, 196 tokens, 28×28 pixel space  
**Hidden:** 384, Depth: 8, Heads: 6, ~47M params  
**Training:** 310 epochs on RTX 5070 Ti Laptop GPU  
**Inference:** DDIM 50 steps + CFG scale 3.0  
**Result:** All 10 digit classes (0–9) clearly recognizable ✅

This experiment confirms the DiT architecture, AdaLN-Zero conditioning, and CFG training are all correctly implemented. The denoising progressions show coherent structure forming from noise.

### 4.5 Paper-exact Latent DiT on CIFAR-10

**Configuration:** DiT-S/2, depth=12, hidden=384, patch=2, 256 tokens  
**Pipeline:** 32×32 → 256×256 → VAE → 32×32×4 latent → 256 tokens  
**Positional embed:** Fixed 2D sinusoidal (paper-exact)  
**Training:** 500 epochs on RTX 5070 Ti, best loss 0.2932  
**Inference:** DDIM 50 steps + CFG scale 7.0

**Results:**
- Airplane columns: consistent sky-blue color distribution ✅
- Bird/frog columns: green tones matching natural environments ✅
- Dog columns: warm flesh/brown tones consistent with fur ✅
- Ship columns: blue water + white hull tones ✅
- Object shapes: blurry but class-distinct at current training stage

**CFG Ablation:** CFG=1.0 (no guidance) produces near-identical images across all classes. CFG=3.0 shows clear color separation. CFG=5.0 produces strongest class discrimination. This demonstrates CFG is correctly implemented and functioning.

**Denoising progressions** show the expected behavior: at early timesteps (t=980) the latent contains chaotic structure; by t=380 class-appropriate colors emerge; at t=0 the image is a coherent sample in the class distribution. This confirms the DDIM sampling and VAE decode pipeline are correct.

---

## 5. Gap Analysis vs Paper

### 5.1 Critical Gaps (High Impact)

| Gap | Paper | Ours | Impact |
|-----|-------|------|--------|
| Dataset size | ImageNet, 1.28M | BDD100K, 70K / CIFAR-10, 50K | Very high |
| Training steps | 7M steps | ~500 epochs (~400K steps) | Very high |
| Model size | DiT-XL, 675M params | DiT-S, 67M params | High |
| Resolution | 256×256 → 32×32 latent (256 tokens) | 256×256 → 32×32 latent (256 tokens) | Matched |
| Class conditioning | 1000 ImageNet classes | 10 CIFAR-10 classes | Low |

### 5.2 Architecture Deviations Corrected During Project

| Component | Original Code | Fixed To (Paper-exact) |
|-----------|--------------|----------------------|
| Positional embedding | Learnable `nn.Parameter` | Fixed 2D sinusoidal `register_buffer` |
| Precision | bfloat16 (unstable on laptop) | float16 + GradScaler |
| VAE scaling | Missing | 0.18215 scaling factor |

### 5.3 What Is Correctly Implemented

- AdaLN-Zero with zero-init output projections ✅
- Patch embedding and unpatchify ✅
- MSE noise prediction loss ✅
- Cosine noise schedule ✅
- EMA decay 0.9999 ✅
- VAE encode/decode pipeline ✅
- CFG training via 10% null label dropout ✅
- DDIM inference ✅
- Fixed 2D sinusoidal positional embeddings ✅

---

## 6. Discussion

### 6.1 Why BDD100K Results Are Limited

The DiT paper trains on ImageNet with 1.28M images and 1000 class labels. We used BDD100K with 70K images and no class labels. This 18× data scale gap combined with unconditional training means the model must learn the entire BDD100K distribution without any guidance signal. The model correctly learned the color distribution (night driving, artificial lighting) but lacked the data variety and guidance signal needed to learn object structure.

### 6.2 Why MNIST Works

MNIST is fundamentally a simpler task: 60K images, 10 well-separated digit classes, grayscale 28×28 images. The class conditioning provides a clear signal ("generate a 7") and the dataset is large enough relative to model size that generalization occurs. The digit structures are also simpler than photographic objects.

### 6.3 CIFAR-10 at Current Training Stage

At loss 0.2932, the model has learned class-conditional color and texture distributions but has not yet converged to produce recognizable object shapes. The DiT paper trains for 7M steps; we trained for approximately 400K steps (18× fewer). Extrapolating from the loss curve, reaching loss ~0.20 (where object shapes become visible) requires approximately 1000-1500 epochs, or roughly 15-20 hours of continued training on the RTX 5070 Ti.

### 6.4 Token Count and Spatial Resolution

Our most important insight from this project: **the number of tokens directly determines the spatial resolution of generated images.** With 16 tokens (8×8 latent), each token represents a 32×32 pixel area in the final image — impossible to represent object details. With 256 tokens (32×32 latent), each token represents a 8×8 pixel area — sufficient for coarse object shapes but not fine details. The paper's 256 tokens at 256×256 resolution gives 1-pixel-per-subpatch resolution in the latent.

---

## 7. Future Work

1. **Continue CIFAR-10 training** to 1500 epochs — expected to show recognizable object shapes at loss ~0.20
2. **Add data augmentation** to BDD100K — random crops, color jitter, horizontal flip help with 70K dataset
3. **Implement BDD100K class conditioning** — BDD100K includes weather labels (clear, rainy, foggy), time-of-day labels (daytime, nighttime), and scene labels (residential, highway). These could serve as conditioning signals analogous to ImageNet classes
4. **Scale to DiT-B** — 130M params, 4× more capacity than DiT-S, still feasible on 12GB VRAM
5. **FID evaluation** — compute FID scores for MNIST and CIFAR-10 results using pytorch-fid
6. **DDIM optimization** — investigate the observed divergence at high step counts; likely requires better noise schedule alignment with DDIM assumptions

---

## 8. Conclusion

We successfully implemented the core DiT architecture from Peebles & Xie (2023), validated it on MNIST (all 10 classes clearly generated), and demonstrated class-conditional latent diffusion on CIFAR-10 with correct color distributions. The primary gap between our results and the paper's FID of 2.27 is dataset scale and compute budget, not architectural correctness. The MNIST experiment provides definitive evidence that the architecture — AdaLN-Zero, patch tokenization, CFG training, DDIM inference — is correctly implemented. The CIFAR-10 experiment shows the paper-exact pipeline (VAE latent space, fixed sinusoidal positional embeddings, DiT-S/2 configuration) working correctly, with image quality constrained by training budget rather than implementation errors.

---

## References

1. Peebles, W., & Xie, S. (2023). Scalable Diffusion Models with Transformers. *ICCV 2023*. arXiv:2212.09748
2. Ho, J., Jain, A., & Abbeel, P. (2020). Denoising Diffusion Probabilistic Models. *NeurIPS 2020*. arXiv:2006.11239
3. Rombach, R., et al. (2022). High-Resolution Image Synthesis with Latent Diffusion Models. *CVPR 2022*. arXiv:2112.10752
4. Song, J., et al. (2021). Denoising Diffusion Implicit Models. *ICLR 2021*. arXiv:2010.02502
5. Ho, J., & Salimans, T. (2022). Classifier-Free Diffusion Guidance. arXiv:2207.12598
6. Nichol, A., & Dhariwal, P. (2021). Improved Denoising Diffusion Probabilistic Models. *ICML 2021*. arXiv:2102.09672
7. Dosovitskiy, A., et al. (2021). An Image is Worth 16×16 Words. *ICLR 2021*. arXiv:2010.11929
8. Yu, F., et al. (2020). BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning. *CVPR 2020*.
9. Krizhevsky, A. (2009). Learning Multiple Layers of Features from Tiny Images. *Technical Report*.
10. LeCun, Y., et al. (1998). Gradient-Based Learning Applied to Document Recognition. *Proceedings of the IEEE*.
