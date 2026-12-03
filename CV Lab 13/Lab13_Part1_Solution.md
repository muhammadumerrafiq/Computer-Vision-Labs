# Lab 13: Vision Transformer (ViT) vs. CNN

**Part 1: Coding & Empirical Comparison** (PyTorch, Google Colab, NVIDIA Tesla T4)


## 1. Objective

To implement a standard CNN (Model A) and a Mini Vision Transformer (Model B), train both from scratch on a small 4-class CIFAR-10 subset, and compare them on the original test images and on a corrupted test set in which the spatial blocks of every image are randomly shuffled.


## 2. Personalization (Anti-Plagiarism Rule)

Registration No. **FA23-BAI-013**, so the last two digits give **d1 = 1** and **d2 = 3**. The random seed is random_seed = (d1 × 10) + d2 = (1 × 10) + 3 = **13**. This seed is used for the data subset, weight initialisation, batch order and the patch shuffling.


## 3. Experimental Setup

- **Dataset:** CIFAR-10 subset with 4 classes (airplane, automobile, bird, cat): **2,000 training images** (500 per class) and **500 test images** (125 per class), drawn with seed 13. Images are normalised with the CIFAR-10 channel mean and standard deviation; no data augmentation is used.
- **Model A (CNN):** 3 × [Conv2D (3×3, padding 1) → ReLU → MaxPool (2×2)] with 32, 64 and 128 filters (feature map 32 → 16 → 8 → 4), then Flatten (2,048 features) → Linear (4 classes).
- **Model B (Mini-ViT):** each 32×32 image is split into non-overlapping 4×4 patches (8 × 8 = **64 patches**), linearly embedded to **D = 32**, a learnable [CLS] token is prepended and learnable positional embeddings (65 × 32) are added. The encoder has **2 Transformer blocks** with **2 attention heads** (pre-LayerNorm, MLP hidden size 64, dropout 0.1). Classification uses the [CLS] token (LayerNorm → Linear to 4 classes).
- **Training:** 10 epochs, batch size 64, cross-entropy loss, AdamW with a OneCycle learning-rate schedule (peak 2e-3 for the CNN and 3e-3 for the ViT; weight decay 1e-4 and 5e-2), gradient clipping at 1.0 and fp16 mixed precision. Both models are trained on the original (unshuffled) training set only.
- **Corrupted test set:** every test image is divided into a 4 × 4 grid (16 blocks of 8×8 pixels) and the blocks are randomly permuted, with an independent permutation for each image. The pixel content is unchanged; only the block positions change (Figure 1).

![Figure 1: Original test images (top row) and their patch-shuffled versions (bottom row).](figures/fig1_shuffle_examples.png)

*Figure 1: Original test images (top row) and their patch-shuffled versions (bottom row).*


## 4. Results


| Evaluation Metric / Experimental Condition | Model A (CNN) | Model B (Mini-ViT) |
|---|---|---|
| Total Trainable Parameters | 101,444 | 20,964 |
| Training Time (10 Epochs) | 1.6 s | 2.5 s |
| Accuracy on Original Test Set (%) | 75.80 | 67.20 |
| Accuracy on Patch-Shuffled Test Set (%) | 50.20 | 64.80 |
| Accuracy Drop (Δ%) | 25.60 | 2.40 |

*Table 1: Required results table (seed = 13, chance level = 25%).*


| Additional measurement | Model A (CNN) | Model B (Mini-ViT) |
|---|---|---|
| Final-epoch training loss | 0.2740 | 0.7719 |
| Final-epoch training accuracy (%)* | 90.5 | 69.2 |
| Gap: training minus original-test accuracy (points) | 14.7 | 2.0 |
| Shuffled accuracy, mean ± std over 10 further random shuffles (%) | 49.08 ± 1.66 | 64.80 ± 0.69 |

*Table 2: Supporting measurements. *Running average over the last training epoch.*


![Figure 2: Training loss, original-test accuracy per epoch, and original vs. patch-shuffled accuracy (dashed line = chance).](figures/fig2_training_and_accuracy.png)

*Figure 2: Training loss, original-test accuracy per epoch, and original vs. patch-shuffled accuracy (dashed line = chance).*


## 5. Analysis and Observations

**Original test set.** The CNN reached 75.80% and the Mini-ViT 67.20%, so the CNN is better by 8.6 points. This agrees with the small-data expectation: the CNN has locality and weight sharing built in, while the ViT has to learn such structure from only 2,000 images. The two models also differ in size (the ViT has about five times fewer parameters), so capacity contributes as well. The CNN overfits (90.5% training vs. 75.8% test), while the ViT is still improving at epoch 10 (training loss 0.77, training accuracy 69.2%) and has not converged.

**Patch-shuffled test set.** The CNN dropped from 75.80% to 50.20% (a fall of 25.60 points), while the Mini-ViT dropped from 67.20% to 64.80% (a fall of only 2.40 points). Over 10 other random shuffles the CNN averaged 49.08 ± 1.66% and the ViT 64.80 ± 0.69%, so the result is not an accident of one shuffle. After shuffling, the ViT is about 14.6 points better than the CNN. Both models remain above the 25% chance level.

**Interpretation.** In this experiment the CNN, not the ViT, lost more accuracy when the spatial layout was destroyed. This is the opposite of the commonly quoted expectation that a ViT relies more on global spatial layout. Likely reasons (not separately tested here):

- The CNN ends in Flatten + Linear over a 4×4×128 feature map, so its decision depends on where features appear. Shuffling moves content to different positions and also creates artificial edges at the block seams, which the convolution filters see as new textures.
- With only 2,000 images and 10 epochs, the ViT probably learned mostly from the content of individual patches (colour and texture, for example blue sky for airplanes) and relatively little from position. Each 8×8 block contains four whole 4×4 patches, so every patch the ViT receives is unchanged and only their positions differ. Its behaviour is therefore close to a bag-of-patches classifier. Retraining with the positional embeddings fixed to zero would test this directly.
**Training time.** Both runs took only a few seconds because the dataset is tiny and kept on the GPU (the timer includes the per-epoch test evaluation). The ViT was slower (2.5 s vs. 1.6 s) despite having far fewer parameters, because self-attention over 65 tokens per image costs more computation per parameter than convolution on a small feature map. The parameter count alone therefore does not predict training cost.

**Limitations.** This is a single training run per model on 500 test images, so each accuracy has an uncertainty of roughly ±4 points. The 25.6-point CNN drop and the 14.6-point post-shuffle gap are well outside that range, but the 8.6-point original-accuracy gap is more moderate.


## 6. Conclusion

On clean images the CNN was the better small-data model (75.80% vs. 67.20%), as expected from its built-in locality and weight-sharing biases. On patch-shuffled images the CNN lost 25.60 points while the Mini-ViT lost only 2.40, so the ViT was clearly more robust to block shuffling in this setup. This suggests that the small ViT relied mainly on patch content rather than on learned spatial layout.

*Code: Lab13_ViT_vs_CNN.ipynb (Google Colab, T4 GPU, seed 13).*
