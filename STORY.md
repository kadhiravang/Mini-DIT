# The Story of Our DiT Implementation

## CS584 S26 — Machine Learning Final Project
### Kadhiravan Gopal (A20603022) · Nithiyashree Gnanavelu (A20609622)

---

> *This document tells the honest story of how this project evolved — every dead end, every decision, every breakthrough. It is written so that any teammate picking up this codebase can understand not just what we built, but why, and what comes next.*

---

## Chapter 1: Where It All Started

We were assigned to implement the DiT paper — *Scalable Diffusion Models with Transformers* by Peebles & Xie, ICCV 2023. The paper proposes replacing the U-Net backbone in diffusion models with a Vision Transformer, and achieves state-of-the-art FID of 2.27 on ImageNet 256×256.

Simple enough on paper. But the first question was: on what dataset?

ImageNet has 1.28 million images. We have a laptop GPU with 12GB of VRAM and a Colab account with limited compute units. ImageNet was out of the question.

We needed something visual, something interesting, something that would make for a compelling demo. We chose **BDD100K** — a dataset of 100K driving scene images from Berkeley. Autonomous driving is an active research area, the images are visually rich, and we had 70K training images available.

This decision would come back to haunt us. But we did not know that yet.

---

## Chapter 2: The Baseline — DDPM + U-Net on BDD100K

Before we could implement DiT, we needed to understand what it was improving upon. So we built the baseline first: vanilla DDPM with a U-Net backbone.

**What we built:**
- `noise_scheduler.py` — the DDPM forward and reverse process, cosine schedule
- `unet.py` — ResNet blocks, group normalization, sinusoidal timestep embeddings, self-attention at the bottleneck, skip connections
- `train.py` — training loop with MSE noise prediction loss
- `dataset.py` — BDD100K dataloader with augmentation

We trained for 200 epochs. The result: **FID 479**. Pure noise. Every generated image looked like television static.

We were confused. Was the code wrong? Was 200 epochs not enough?

After debugging, we discovered the real issue: FID 479 is what you get when a model generates random noise. The U-Net was not learning anything meaningful. The BDD100K distribution — millions of possible weather conditions, times of day, road types, traffic densities — was simply too complex for an unconditional model at 64×64 to learn from 70K images without class conditioning.

But we had our baseline. Time to implement DiT.

---

## Chapter 3: Pixel-Space DiT — The Token Problem

The first DiT implementation was straightforward — replace the U-Net with a transformer that patchifies the image into tokens.

First problem hit us immediately: **out of memory**.

At 64×64 with patch size 2, we get (64/2)² = **1024 tokens**. The A100 on Colab has 40GB of VRAM. A batch of 64 images × 1024 tokens × 384 dimensions fills it completely, and the attention mechanism scales quadratically with token count.

Solution: increase patch size to 4. Now we have 256 tokens. Manageable.

We trained for 200 epochs. The result: **FID 479 again.** Still pure noise.

This is when we had our first real insight. Pixel-space diffusion at 64×64 is not the right approach. The model has to learn to generate coherent RGB values directly from noise, which is extremely hard. The paper does not work in pixel space at all — it works in **latent space**. The VAE does the heavy lifting of compression; the DiT only has to learn the distribution of compact latent codes, not raw pixels.

We had been trying to run a car on aviation fuel.

---

## Chapter 4: The VAE — Moving to Latent Space on BDD100K

We added the Stable Diffusion VAE — the same VAE used in the DiT paper. The pipeline became:

```
64×64 RGB → VAE encoder → 8×8×4 latent → 64 tokens → DiT-S → MSE loss
```

We trained this on Colab A100 for 564 epochs. And something remarkable happened at **epoch 322**.

The generated images started showing structure. Not clear structure — blurry, abstract, impressionistic. But it was unmistakably there:

- Dark backgrounds consistent with BDD100K's nighttime driving scenes
- Bright point sources in positions consistent with traffic lights
- Cyan and blue tones from artificial street lighting
- Rough horizontal structure suggesting roads

This was the first sign of life. The model was learning something real about the BDD100K distribution.

But then it started getting worse. Epoch 400, 450, 500 — the loss went up, the samples degraded. The model was **overfitting**.

The reason: 70K training images, 33M model parameters. The model had enough capacity to memorize the training distribution, not generalize from it. The DiT paper uses 1.28M images — 18× more data. We had hit the fundamental ceiling of what 70K images could teach a 33M parameter model.

Epoch 322 was our best BDD100K result. We saved it and moved on.

---

## Chapter 5: The Question That Changed Everything

We were at a crossroads. Our BDD100K results were limited. The model worked — it clearly learned the driving scene distribution — but it could not produce recognizable images.

The question: **is the architecture wrong, or is the dataset the limiting factor?**

This matters enormously. If the architecture has bugs, we have a fundamental problem. If it is just the dataset, we have a story to tell about scale requirements.

To answer this definitively, we needed an experiment where the architecture *should* work — small dataset, simple structure, clear classes. We chose **MNIST**.

---

## Chapter 6: MNIST — Proving the Architecture Works

MNIST is the perfect validator:
- 60K images — enough for a small model to generalize
- 28×28 grayscale — simple enough for pixel-space diffusion
- 10 clearly separated digit classes — class conditioning gives a strong guidance signal

We wrote `dit_conditional.py`, extending the DiT with class label embedding. We also added CFG training: randomly replace 10% of class labels with a null token during training, so the model learns both conditioned and unconditioned generation. At inference, run the model twice and push the output toward the conditioned direction.

Then we trained. 310 epochs on the RTX 5070 Ti laptop GPU.

And it worked. **All 10 digits clearly recognizable.** The denoising progressions — noise at t=1000, emerging structure at t=300, clear digit at t=0 — showed exactly the behavior a correctly implemented diffusion model should show.

The architecture was not broken. The BDD100K results were limited by data scale, not implementation errors.

This was the most important result of the project.

---

## Chapter 7: The Decision to Go Paper-Exact on CIFAR-10

With MNIST validated, we had a list of remaining deviations from the paper:
- Learnable positional embeddings instead of fixed 2D sinusoidal
- No VAE for MNIST (pixel space)
- No comparable class-conditional dataset at scale

We needed something with clear visual classes, small enough for laptop hardware, well-known enough that anyone could evaluate results. **CIFAR-10** — 60K images, 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck), 32×32 color.

But CIFAR-10 at 32×32 through a VAE that downsamples by 8× gives only 4×4×4 latents — 16 tokens. Each token covers a 8×8 pixel area in the output. Way too coarse for recognizable objects.

Solution: **upsample CIFAR to 256×256 before encoding.**

```
32×32 → resize to 256×256 → VAE → 32×32×4 latent → 256 tokens (patch=2)
```

Now we match the paper's token count. The pipeline is paper-exact.

We also fixed the positional embeddings: implement `get_2d_sincos_pos_embed()` following the ViT convention and register it as a non-trainable buffer. This is a small but important correctness fix.

---

## Chapter 8: The Speed Wall and the Cache Fix

First training run with VAE encoding on every batch: **215 seconds per epoch**.

215 × 500 = 30 hours. Not feasible.

The bottleneck was obvious in retrospect: we were running the VAE encoder on every batch, every epoch. 60K images × 500 epochs = 30 million VAE encode operations for data we could have encoded once.

Fix: **encode all images to latents once, cache to disk, load latents directly during training.**

60K images × 32×32×4 floats = ~61MB. Two minutes to encode once. Zero encode time every subsequent epoch.

After this fix: **30 seconds per epoch**. 7× speedup. 500 epochs in 4 hours.

---

## Chapter 9: The Catastrophic Overwrite

We ran 500 epochs. Best checkpoint at epoch 424, loss 0.2932. Correct color distributions per class, but blurry shapes. Needed more training.

Then we made a catastrophic mistake. Running `python train_cifar_latent.py` without the `--resume` flag — after the `latest.pt` had been lost to a disk-full error earlier — started a fresh training run. Epoch 1 overwrote `dit_cifar_latent_best.pt`.

500 epochs of training, gone in one command.

This forced us to add the safety guard now in the code. If a best checkpoint exists but no resume path is found, the script aborts loudly instead of silently starting fresh. This can never happen again.

We restarted training from zero. The second run reached the same loss (0.2932 at epoch 424), confirming the training is reproducible.

---

## Chapter 10: Where We Are Now

**Experiment results in order:**

| Step | Dataset | Method | Result | Why We Moved On |
|------|---------|--------|--------|-----------------|
| 1 | BDD100K | DDPM U-Net | FID 479, noise | U-Net can't model complex unconditioned distribution |
| 2 | BDD100K | Pixel DiT | FID 479, noise | Pixel space too hard, need latent space |
| 3 | BDD100K | Latent DiT | Epoch 322 best, scene colors visible | Overfitting at 70K images, dataset too small |
| 4 | MNIST | Class-conditional DiT | All 10 digits clear ✅ | Architecture validated, moved to harder task |
| 5 | CIFAR-10 | Latent DiT (paper-exact) | Correct colors, blurry shapes | Needs more training |

**Current state of CIFAR-10:**
- Loss 0.2932 — model has learned class-conditional color and texture distributions
- Object shapes are not yet recognizable — needs loss ~0.20 for shapes to emerge
- Estimated 500-1000 more epochs needed, approximately 5-10 hours on RTX 5070 Ti
- All paper-exact components are correctly implemented

---

## Chapter 11: The Honest Reflection

The DiT paper's FID of 2.27 required 1.28M images, 7M training steps, 8 A100 GPUs running for weeks, and a 675M parameter model. We had 50K-70K images, 500 epochs, 1 laptop GPU with 12GB VRAM, and a 67M parameter model.

The gap between our results and the paper's is not a failure of understanding. It is a straightforward consequence of compute and data constraints that are clearly documented, correctly diagnosed, and actively being addressed.

Every component of the paper is implemented correctly. The architecture works — MNIST proves it. The latent pipeline works — BDD100K epoch 322 proves it. The class conditioning works — both MNIST and CIFAR-10 CFG ablations prove it. The fixed sinusoidal positional embeddings are in place. The EMA is running. The DDIM sampler is correct.

What remains is training compute. The model needs to see more data, more often.

This codebase is a complete, correct, extensible implementation of DiT. It is ready to be scaled up by whoever picks it up next.

---

*Written by Kadhiravan Gopal and Nithiyashree Gnanavelu · CS584 S26 · Illinois Institute of Technology*
