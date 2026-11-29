# COL780 Assignment 3 – Viva Preparation Guide

> This document explains every concept, design decision, and line of code in the assignment, and lists likely viva questions with detailed answers.

---

## Table of Contents

1. [The Big Picture – What Are We Doing?](#1-the-big-picture)
2. [The Dataset](#2-the-dataset)
3. [Common Infrastructure (Shared Across All Tasks)](#3-common-infrastructure)
4. [Task 1.1 – ResNet-18 Baseline](#4-task-11--resnet-18-baseline)
5. [Task 1.2 – ResNet-18 + Squeeze-and-Excitation Blocks](#5-task-12--resnet-18--squeeze-and-excitation-blocks)
6. [Task 2.1 – DeiT-3 Small Fine-tuning](#6-task-21--deit-3-small-fine-tuning)
7. [Task 2.2 – DeiT-3 with Dynamic Tanh (DyT)](#7-task-22--deit-3-with-dynamic-tanh-dyt)
8. [Focal Loss Ablation Study](#8-focal-loss-ablation-study)
9. [Bonus 3.1 – Grad-CAM](#9-bonus-31--grad-cam)
10. [Bonus 3.2 – Attention Maps](#10-bonus-32--attention-maps)
11. [Evaluation Metrics Deep Dive](#11-evaluation-metrics-deep-dive)
12. [Multi-GPU on Kaggle (DataParallel)](#12-multi-gpu-on-kaggle-dataparallel)
13. [Expected Viva Questions and Answers](#13-expected-viva-questions-and-answers)

---

## 1. The Big Picture

### What is the problem?

We have satellite images of land — forests, cities, highways, rivers, etc. — and we want a model to look at an image and correctly say which of 10 land-use categories it belongs to. This is a **10-class image classification** problem.

### Why does it matter?

Automatic land-use classification from satellite imagery is used in agriculture (detecting crop types), urban planning (tracking city growth), environmental monitoring (deforestation), and disaster response. Manually labelling satellite images is expensive and slow, so deep learning models that do this automatically are very valuable.

### What approaches do we try?

We try two fundamentally different types of deep learning architectures:

- **CNNs (Convolutional Neural Networks)**: Process images by scanning local regions with filters. They are great at picking up spatial patterns like edges, textures, and shapes. We use ResNet-18.
- **Vision Transformers (ViT)**: Process the image as a sequence of patches and use self-attention to find relationships between any two patches, no matter how far apart. We use DeiT-3 Small.

Within each family, we also test an enhancement:
- For CNNs: Add Squeeze-and-Excitation (SE) blocks that help the network focus on the most important feature channels.
- For ViTs: Replace Layer Normalization with a simpler operation called Dynamic Tanh (DyT), based on a CVPR 2025 paper.

---

## 2. The Dataset

### What is the data?

- **Source**: Sentinel-2 satellite mission (a European Space Agency program)
- **Content**: Multispectral image chips of land areas. We only use the **RGB channels** (ignoring the other spectral bands).
- **Classes (10 total)**:

| Label | Class Name |
|-------|-----------|
| 0 | AnnualCrop |
| 1 | Forest |
| 2 | HerbaceousVegetation (HerbVeg) |
| 3 | Highway |
| 4 | Industrial |
| 5 | Pasture |
| 6 | PermanentCrop (PermCrop) |
| 7 | Residential |
| 8 | River |
| 9 | SeaLake |

### How is the data split?

The dataset comes pre-split into `train.csv`, `validation.csv`, and `test.csv` files. Each CSV lists image filenames and their corresponding integer labels (0–9).

### How is the data loaded?

The `CropData` class (a PyTorch `Dataset`) does the following for each image:
1. Reads the filename and label from the CSV.
2. Loads the image from disk using OpenCV (`cv2.imread`).
3. Converts from BGR (OpenCV's default) to RGB.
4. Applies a transform pipeline: resize → convert to tensor → normalize.

The **normalization** uses ImageNet statistics (mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`). This is done because our pretrained models were trained on ImageNet, so the input distributions should match.

**CNN tasks resize to 224×224** (standard for ResNet).
**ViT tasks resize to 384×384** (required by `deit3_small_patch16_384`).

---

## 3. Common Infrastructure

This section covers code used by all tasks.

### 3.1 Seed Fixing (`_sync_seed`)

```python
def _sync_seed(v):
    random.seed(v); np.random.seed(v)
    torch.manual_seed(v); torch.cuda.manual_seed_all(v)
```

**Why?** Deep learning has many sources of randomness: weight initialization, data shuffling, dropout, etc. By fixing a seed, we make experiments **reproducible** — running the same code again gives the same results, so comparisons are fair.

### 3.2 DataLoaders (`_build_split_loaders`)

```python
DataLoader(_ds(train_csv), batch_size=batch, shuffle=True, num_workers=workers, pin_memory=True)
```

Key settings:
- `shuffle=True` for training: prevents the model from memorizing the order of examples.
- `shuffle=False` for val/test: order doesn't matter for evaluation, and consistency is easier to debug.
- `num_workers`: parallel processes that load data while the GPU is training — prevents the GPU from sitting idle waiting for data.
- `pin_memory=True`: pins loaded batches in CPU memory so they can be transferred to GPU faster.

### 3.3 Loss Functions

**CrossEntropyLoss** (standard for multiclass):

Internally combines `log_softmax` + negative log-likelihood. For a correct class `c`:

```
Loss = -log(softmax(logits)[c])
```
ie negative log of softmax of max probability. softmax(logits)[c] high means high confidence, then small loss.
This penalizes the model heavily when it is very confident about the wrong class.

**FocalLoss** (ablation):

```python
Loss = -alpha * (1 - p_correct)^gamma * log(p_correct)
```
just a weight over previous term, here (1-p_correct) just enforce the inverse of confidence once more.
The extra term `(1 - p_correct)^gamma` **down-weights easy examples** (where `p_correct` is already high, making the term close to 0) and **up-weights hard examples** (where `p_correct` is low). This helps when some classes are harder to learn.

In our ablation: `alpha=0.5, gamma=1.5`.

### 3.4 Training Loop (`_train_model`)

The training loop does the following every epoch:

1. **Train phase**: For each batch — forward pass → compute loss → backward pass → update weights using the optimizer. Uses **mixed precision** (`torch.amp.autocast` + `GradScaler`) to speed up training on CUDA.
ie computer uses 32bit or 16bit floating point numbers, with mixed precision the gpu uses mix of both.
gradescaler scale loss in backpropogation to make sure the small 16bit values doesn't become too close to zero.
2. **Validation phase**: After all training batches, run inference on the validation set and compute metrics.
3. **Early stopping by best AUC**: Track which epoch had the highest validation AUC-ROC. At the end of all epochs, restore the model weights from that best epoch.
4. **Final test**: Evaluate the best model on the test set and return metrics.

### 3.5 Mixed Precision Training

```python
scaler = torch.amp.GradScaler("cuda")
with torch.amp.autocast("cuda"):
    loss = loss_fn(model(images), targets)
scaler.scale(loss).backward()
scaler.step(optimizer); scaler.update()
```

GPUs can do arithmetic much faster in **16-bit floats** (float16) than 32-bit. `autocast` automatically decides which operations to run in float16. `GradScaler` compensates for the reduced numerical range during backpropagation (gradients can become too small in float16, so we scale them up before backward and scale them back down before the optimizer step).

**Result**: ~2× speedup and ~2× memory reduction with essentially no accuracy loss.

### 3.6 Metrics

All three metrics are computed using `sklearn`:

- **Accuracy**: `(correct predictions) / (total predictions)`
- **Macro F1-score**: F1 is the harmonic mean of precision and recall. "Macro" means compute F1 for each class separately, then average, giving equal weight to all classes regardless of how many samples they have.
precision = tp/(tp+fp)
recall = tp/(tp+fn)
- **Macro ROC-AUC**: Area under the ROC curve. "OVR" (one-vs-rest) means for each class, treat it as a binary problem (is it this class or not?). A score of 1.0 is perfect, 0.5 is random. The macro average gives equal weight to each class.

ROC stands for Receiver Operating Characteristic.

It plots: X-axis: False Positive Rate (FPR) and Y-axis: True Positive Rate (TPR), which is the same as Recall.

Formulas:

TPR=TP/(TP+FN)
FPR=FP/ (FP+TN)

---

## 4. Task 1.1 – ResNet-18 Baseline

### What is ResNet-18?

ResNet-18 is a **Convolutional Neural Network** introduced by He et al. (2016). The key innovation is the **residual (skip) connection**:

```
output = F(x) + x
```

Instead of learning `F(x)` directly, the network learns the residual `F(x) - x` (i.e., just what needs to change). This has two major benefits:
- **Solves vanishing gradients**: Gradients can flow directly through the skip connection, so very deep networks can be trained.
- **Identity initialization**: At the start, if weights are near zero, `F(x) ≈ 0` and the layer outputs ≈ `x`. This is a good initialization — the network can start from identity mappings and gradually learn useful transformations.

"18" refers to the number of layers with learnable weights. The architecture has:
- An initial 7×7 convolution + max pooling
- 4 groups of 2 residual blocks each (layer1, layer2, layer3, layer4)
- Global average pooling
- A fully connected (FC) head

### What is Transfer Learning / Fine-tuning?

ResNet-18 was pretrained on ImageNet (1.2 million images, 1000 classes). Its early layers learned general features (edges, textures, corners) that are useful for almost any image task. Instead of training from scratch (which would require more data and time), we:

1. Load the pretrained weights (`ResNet18_Weights.IMAGENET1K_V1`).
2. **Replace the final FC layer** from (512 → 1000) to (512 → 10), since we have 10 classes, not 1000.
3. Train with a small learning rate (1e-4) so the pretrained weights are gently adjusted, not destroyed.

```python
m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
m.fc = nn.Linear(m.fc.in_features, 10)  # in_features = 512
```

### Why use a pretrained model instead of training from scratch?

Our satellite dataset is relatively small compared to ImageNet. Training from scratch on a small dataset often leads to **overfitting** (the model memorizes training data instead of learning generalizable patterns). Pretrained models already know about edges, textures, shapes — we just teach them to recognize satellite land-use patterns on top of that existing knowledge.

### What does the model output?

The model outputs **logits** — raw, unnormalized scores, one per class. These are NOT probabilities. To get probabilities, we apply `softmax`. During training, `CrossEntropyLoss` handles the conversion internally. During evaluation, we apply `torch.softmax` to get probabilities for AUC computation.

### Training settings (fixed by the assignment)

| Setting | Value |
|---------|-------|
| Optimizer | Adam, lr = 1e-4 |
| Batch size | 32 (per GPU) |
| Epochs | 10 |
| Loss | CrossEntropyLoss |
| Input size | 224×224 |

### Early stopping

We don't stop training early in the traditional sense. Instead, we train for all 10 epochs, track the epoch with the **best validation AUC-ROC**, and at the end restore those weights. This is sometimes called "model selection by validation AUC."

---

## 5. Task 1.2 – ResNet-18 + Squeeze-and-Excitation Blocks

### What is the problem SE blocks solve?

In a standard CNN, all feature channels are treated equally. But not all channels are equally important for recognizing a particular class. For example, when classifying "Forest," channels detecting green-leaf textures should be weighted higher than channels detecting straight edges (which matter more for "Highway"). SE blocks let the network **dynamically reweight channels based on the input**.

### How does an SE block work?

An SE block has two steps:

**Step 1 – Squeeze (Global Average Pooling)**:
```
Input: [B, C, H, W]  →  Output: [B, C, 1, 1]
```
We average across all spatial positions (H×W). Each channel is now described by a single number — its average activation strength across the whole feature map. This is the "global context."

**Step 2 – Excitation (Channel Reweighting)**:
The channel descriptor goes through a small bottleneck network:
```
[B, C, 1, 1]  →  Conv(C → C/r)  →  ReLU  →  Conv(C/r → C)  →  Sigmoid  →  [B, C, 1, 1]
```
- The bottleneck (ratio `r=16`) reduces parameters.
- The Sigmoid outputs values between 0 and 1 — these are the **attention weights** for each channel.
- These weights are multiplied element-wise with the original feature map.

**Result**: Channels deemed important by the input get amplified; unimportant channels get suppressed.

### Where are SE blocks inserted?

After each of the 4 residual stages in ResNet-18:

```python
x = self.pulse1(self.layer1(x))   # after layer1: 64 channels
x = self.pulse2(self.layer2(x))   # after layer2: 128 channels
x = self.pulse3(self.layer3(x))   # after layer3: 256 channels
x = self.pulse4(self.layer4(x))   # after layer4: 512 channels
```

The SE blocks are named `_ChannelPulse` in the code.

### Implementation detail: why use `nn.Conv2d(c, sq, 1)` instead of `nn.Linear`?

A 1×1 convolution on a [B, C, 1, 1] tensor is mathematically equivalent to a linear layer, but stays in the "image" format. This avoids reshaping operations and is a common convention in channel-attention code.

### Does SE add many parameters?

Very few. For a channel of size `C` with ratio `r=16`:
- Bottleneck params: `C * (C/r) + (C/r) * C = 2 * C²/r`
- For C=512: `2 * 512² / 16 = 32,768` params
- Total ResNet-18 params: ~11 million
- SE adds < 0.5% extra parameters but can meaningfully improve performance.

### Expected performance comparison

SE blocks should produce similar or slightly better results than plain ResNet-18, since the channel attention helps the model focus on relevant features. In the original Colab results, both scored ~98.4% accuracy on the test set — these are high accuracy numbers because the dataset is relatively clean and balanced.

---

## 6. Task 2.1 – DeiT-3 Small Fine-tuning

### What is a Vision Transformer (ViT)?

The original Vision Transformer (Dosovitskiy et al., 2020) treats an image as a sequence of **patches**. For `deit3_small_patch16_384`:
- Input: 384×384 image
- Each patch: 16×16 pixels
- Number of patches: (384/16) × (384/16) = **24 × 24 = 576 patches**
- Each patch is flattened and linearly projected to a vector of dimension D (the embedding size)

A special **[CLS] token** is prepended to the sequence, giving 577 tokens total. The transformer processes all tokens together using self-attention.

### What is self-attention?

For each token, self-attention asks: "how much should I weight information from every other token?"

```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
```

- Q (Query), K (Key), V (Value) are linear projections of each token.
- The dot product `QK^T` measures similarity between each query and all keys.
- Softmax converts similarities to weights (sum to 1).
- The output is a weighted sum of values.

This lets every patch directly attend to every other patch, regardless of spatial distance — unlike CNNs where distant patches must pass through many layers to "communicate."

### What is DeiT-3?

DeiT-3 (Data-efficient image Transformers, version 3) by Touvron et al. (2022) improved on the original ViT by:
- Using a better training recipe (better regularization, augmentation)
- Incorporating teacher-student distillation in some variants
- Generally achieving better accuracy with the same or fewer parameters

We use `deit3_small_patch16_384` — the "small" variant, patch size 16, input 384×384, pretrained on ImageNet-1K.

### How is DeiT-3 adapted for our task?

Similar to ResNet-18, we replace the final classification head:

```python
m = timm.create_model("deit3_small_patch16_384.fb_in1k",
                       pretrained=True, num_classes=10)
```

The `timm` library handles the head replacement via `num_classes=10`. Internally it replaces the linear projection that maps the [CLS] token embedding to class logits.

### Why is the [CLS] token used for classification?

The [CLS] token has no spatial content of its own — it's initialized randomly and updated purely through attention. Over many transformer blocks, it aggregates information from all patch tokens via attention. By the last block, it contains a global summary of the image, making it ideal for classification.

### Why 384×384 instead of 224×224?

DeiT-3-small-patch16-384 was pretrained with 384×384 inputs. Using the correct input resolution ensures the positional embeddings (which encode the spatial position of each patch) match the pretrained values. Using 224×224 would require interpolating positional embeddings, which can hurt accuracy.

### CNN vs ViT: fundamental differences

| Aspect | CNN (ResNet-18) | ViT (DeiT-3) |
|--------|-----------------|--------------|
| Inductive bias | Strong (local, translation-equivariant) | Weak (global, learned from data) |
| Attention range | Local (kernel size) | Global (all patches attend to all) |
| Data efficiency | Better with small datasets | Needs more data (mitigated by pretraining) |
| Computational cost | O(n) in image size | O(n²) in sequence length |
| Feature locality | Local → global hierarchy | Global from layer 1 |

For satellite imagery, both CNNs and ViTs perform well because pretrained models already have strong representations.

---

## 7. Task 2.2 – DeiT-3 with Dynamic Tanh (DyT)

### What is Layer Normalization, and why do Transformers use it?

Layer Normalization normalizes activations across the feature dimension of a single token:

```
LayerNorm(x) = (x - mean(x)) / (std(x) + ε) * γ + β
```

Where γ and β are learned scale and shift parameters. It stabilizes training by:
- Preventing activations from becoming too large or too small (exploding/vanishing activations)
- Making the optimization landscape smoother
- Reducing sensitivity to learning rate

Standard Transformers apply LayerNorm before or after each self-attention and feed-forward sub-block.

### What is the observation behind DyT?

Zhu et al. (CVPR 2025) observed that if you plot the input-output mapping of a trained LayerNorm, it often looks like an **S-shaped curve** — similar to the tanh function. This makes intuitive sense: LayerNorm clips extreme values (the normalization brings outliers toward the mean), and tanh also compresses extreme values.

**The insight**: maybe we can replace the complex layernorm (which computes statistics over the batch) with the much simpler tanh operation.

### The DyT formula

```
DyT(x) = tanh(α * x)
```

- `x`: the input vector
- `α`: a **learnable parameter** (one value per feature dimension, initialized to 0.5)
- `tanh`: the hyperbolic tangent function — outputs between -1 and 1

The learnable `α` lets the model control how much to "compress" values:
- Large `α`: steep S-curve → aggressive compression of extremes
- Small `α`: gentle curve → near-linear behavior
- `α=0`: output is always 0 (degenerate)

### Implementation in the code

```python
class _DynamicTanh(nn.Module):
    def __init__(self, normalized_shape, init_alpha=0.5):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.alpha = nn.Parameter(torch.full(tuple(normalized_shape), init_alpha))

    def forward(self, x):
        return torch.tanh(self.alpha * x)
```

`alpha` has the same shape as the feature dimension (matching `normalized_shape` from the LayerNorm it replaces). This is element-wise, so each feature dimension has its own learnable `alpha`.

### How is the replacement done?

The function `_replace_layernorms` recursively walks the model's module tree and swaps every `nn.LayerNorm` for a `_DynamicTanh`:

```python
def _replace_layernorms(module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.LayerNorm):
            setattr(module, name, _DynamicTanh(child.normalized_shape))
        else:
            _replace_layernorms(child)
```

This is called after loading the pretrained model (so we start with pretrained attention/FFN weights, but replace the norms):

```python
m = timm.create_model("deit3_small_patch16_384.fb_in1k", pretrained=True, num_classes=10)
_replace_layernorms(m)
```

### What are the claimed advantages of DyT?

Per the paper:
1. **Simpler**: No need to compute mean and standard deviation over activations — just element-wise multiply and tanh.
2. **Faster**: No global reduction operations, which are slow on distributed hardware.
3. **Comparable accuracy**: Empirically matches or beats LayerNorm on vision and language tasks.

### Important: Does DyT use pretrained LayerNorm weights?

**No.** When we replace LayerNorm with DyT, we discard the learned `γ` and `β` parameters of LayerNorm. The DyT `alpha` parameters are freshly initialized to 0.5. The pretrained attention and FFN weights are preserved, so we still benefit from pretraining — we just re-learn the normalization behavior through fine-tuning.

---

## 8. Focal Loss Ablation Study

### What is an ablation study?

An ablation study removes or replaces one component of a system to measure its effect on performance. Here, we replace CrossEntropyLoss with FocalLoss and measure if performance changes. The word "ablation" comes from surgery (removing tissue to study function).

### Why Focal Loss?

Focal Loss (Lin et al., RetinaNet, 2017) was originally designed for **object detection** where the vast majority of image regions are background (easy negatives). The model quickly learns to classify background correctly, and the gradient is dominated by these easy examples, leaving little room for hard cases to be learned well.

In our land-use classification, the dataset is relatively balanced, but some classes (e.g., Pasture vs. HerbaceousVegetation, AnnualCrop vs. PermanentCrop) may be visually similar, making some examples harder than others. Focal Loss helps the model focus training on these hard examples.

### Hyperparameter choices for ablation: alpha=0.5, gamma=1.5

- `gamma=1.5`: Moderate down-weighting of easy examples. The original paper used gamma=2.0 for detection. For classification with a balanced dataset, a smaller gamma is appropriate — we don't want to completely ignore easy examples.
- `alpha=0.5`: A slight scaling down of the loss magnitude compared to CE (which effectively has alpha=1.0). This prevents the focal term from dominating and destabilizing early training.

These were tuned on the validation AUC-ROC score (as specified by the assignment).

---

## 9. Bonus 3.1 – Grad-CAM

### What is Grad-CAM?

Grad-CAM (Gradient-weighted Class Activation Mapping, Selvaraju et al., 2017) is a technique to **visualize which regions of an image the CNN is "looking at"** when making a prediction. It produces a heatmap — red regions are most influential for the predicted class.

### How does it work? (Step by step)

1. **Forward pass**: Run the image through the model up to the last convolutional layer (in ResNet-18, that's `layer4`). The output is a feature map of shape `[1, 512, H', W']`.

2. **Backward pass**: Compute the gradient of the score for the target class with respect to the feature map.
   ```python
   out[0, class_idx].backward()  # gradients flow back to layer4
   ```

3. **Global average pool the gradients**: For each channel k, compute the importance weight `w_k = (1/Z) * sum_{i,j} (∂score / ∂A^k_{ij})`. This tells us how much each channel contributed to the class score.

4. **Weighted sum of feature maps**: `CAM = ReLU(sum_k w_k * A^k)`. The ReLU removes negative contributions (regions that suppress the class).

5. **Upsample and overlay**: Resize the CAM (low resolution, e.g., 7×7 for ResNet-18's last layer) to the original image size and apply a color map.

### Why use `layer4` (the last conv layer)?

The last convolutional layer has the best trade-off: it retains spatial information (where things are in the image) while encoding high-level semantics (what those things are). Earlier layers have less semantic meaning; the FC layer has no spatial information at all.

### Key code detail: why run on a single GPU?

```python
single_model = _unwrap(model).to("cuda:0")
```

`DataParallel` splits the batch across GPUs. Hooks registered on a DataParallel-wrapped model fire independently on each GPU's shard, making the backward hook capturing incomplete or duplicated. By extracting the underlying module and running it on a single GPU (with batch size 1), the hooks work correctly.

### What do Grad-CAM results typically show for land-use classes?

- **Forest**: Attention on dense, homogeneous textured regions (tree canopy)
- **Highway**: Attention on thin, elongated bright structures
- **River**: Attention on winding, reflective blue/dark regions
- **Residential**: Attention on the regular grid of rooftops and streets
- **SeaLake**: Attention on large, uniform water bodies

If the Grad-CAM is diffuse or on irrelevant regions, it indicates the model might be using texture shortcuts rather than semantically meaningful regions.

---

## 10. Bonus 3.2 – Attention Maps

### What are attention maps in ViTs?

In a ViT, the self-attention layer computes how much each patch should "pay attention to" every other patch. The attention weights form a matrix of shape `[num_heads, num_tokens, num_tokens]` where `num_tokens = num_patches + 1` (the +1 is the [CLS] token).

### Why visualize [CLS]-to-patch attention?

The [CLS] token's final representation is used for classification. Its attention row (first row of the attention matrix) tells us which patches the [CLS] token attended to most — i.e., which regions of the image were deemed most important for the classification decision.

### How is it extracted in the code?

We monkey-patch the forward method of the last transformer block's attention module:

```python
def patched_forward(x):
    B, N, C = x.shape
    qkv = last_block.attn.qkv(x)
    # ... reshape to Q, K, V ...
    attn = (q @ k.transpose(-2, -1)) * scale
    attn = attn.softmax(dim=-1)
    captured["attn"] = attn.detach().cpu()  # save the attention weights
    # ... continue with normal computation ...
```

After the forward pass, we restore the original forward method.

### Why the last block?

By the last transformer block, the [CLS] token has accumulated information from all previous blocks. Its attention pattern in the final block best reflects what the model is using for the final classification decision.

### How is the map visualized?

1. Average attention across all heads: `avg = attn_weights.mean(0)`  → `[N, N]`
2. Extract the CLS row (row 0), excluding the CLS-to-CLS entry: `cls_attn = avg[0, 1:]`  → `[576]`
3. Reshape to a 24×24 grid (since 384/16 = 24 patches per side)
4. Normalize to [0, 1], upsample to image size, apply VIRIDIS colormap

### Attention map vs. Grad-CAM: key difference

- **Grad-CAM** is gradient-based — it requires a backward pass and tells you what the model used for a specific prediction.
- **Attention maps** are forward-pass only — they show attention weights, but high attention doesn't always mean high contribution to the final output. (A patch could be attended to heavily but its value might still not change the output much.)

Grad-CAM is generally considered more faithful to the model's decision. Attention maps are easier to extract and still informative.

---

## 11. Evaluation Metrics Deep Dive

### Accuracy

```
Accuracy = (Number of correctly classified samples) / (Total samples)
```

Simple and intuitive, but can be misleading if classes are imbalanced. If 90% of samples are class A, a model that always predicts A gets 90% accuracy while being useless for the other 9 classes.

### Macro F1-Score

For each class c:
- **Precision_c** = TP_c / (TP_c + FP_c): "Of all samples predicted as class c, how many were actually class c?"
- **Recall_c** = TP_c / (TP_c + FN_c): "Of all actual class c samples, how many were correctly predicted?"
- **F1_c** = 2 * (Precision_c * Recall_c) / (Precision_c + Recall_c): harmonic mean of precision and recall

**Macro F1** = average of F1_c across all 10 classes. Gives equal importance to rare and common classes.

### Macro ROC-AUC (One-vs-Rest)

For each class c, create a binary problem: "is this sample class c, or not?" Compute the ROC curve (True Positive Rate vs. False Positive Rate at all thresholds). The AUC is the area under this curve.

- AUC = 1.0: perfect classifier
- AUC = 0.5: random classifier
- AUC < 0.5: worse than random (rare in practice)

**Macro ROC-AUC** = average of AUC_c across all 10 classes.

The assignment specifies `multiclass='ovr', average='macro'` in `sklearn.metrics.roc_auc_score`.

### Why use AUC for early stopping?

AUC measures the model's **ranking ability** — can it assign higher scores to correct classes? It is threshold-independent and robust to class imbalance. Using AUC for early stopping selects the model that is best at distinguishing between classes, not just the one with the highest raw accuracy on validation.

---

## 12. Multi-GPU on Kaggle (DataParallel)

### How does DataParallel work?

```python
model = nn.DataParallel(model)
```

PyTorch's `DataParallel`:
1. **Replicates** the model on each GPU.
2. **Splits** each batch evenly across GPUs (e.g., batch of 128 → 32 per GPU for 4 GPUs).
3. **Each GPU** computes its own forward pass and loss.
4. **Gradients are gathered** to the master GPU (GPU 0), averaged, and a weight update is performed.
5. Updated weights are **broadcast** to all GPUs.

### Why `_unwrap(model)`?

`DataParallel` wraps the model, so `model.fc` would fail — you'd need `model.module.fc`. The `_unwrap` function handles this:

```python
def _unwrap(model):
    return model.module if isinstance(model, nn.DataParallel) else model
```

We use `_unwrap` for:
- Getting optimizer parameters (should only create one optimizer for all GPUs)
- Saving/loading checkpoints (save the underlying state_dict)
- Grad-CAM and attention hooks (need to register on the actual layer, not the DP wrapper)

### Effective batch size

With 4 GPUs and base batch size 32 per GPU, the effective batch size is 128. The learning rate (1e-4) is kept fixed as specified by the assignment — though in practice, with larger effective batch sizes, some papers recommend scaling the learning rate linearly with batch size (the "linear scaling rule").

---

## 13. Expected Viva Questions and Answers

### Section A: Dataset and Setup

**Q: Why do we normalize images with ImageNet mean and std?**

A: Our pretrained models were trained on ImageNet with these normalization values. The model's learned weights expect input in that distribution. Using the same normalization ensures the activations at every layer are in the right range. If we used different normalization, the pretrained weights would see a distribution shift and perform poorly at the start of fine-tuning.

**Q: Why resize CNN inputs to 224×224 and ViT inputs to 384×384?**

A: 224×224 is the standard input size for ResNet and most CNN architectures trained on ImageNet. The DeiT-3 model we use is specifically `deit3_small_patch16_384` — it was pretrained at 384×384. Using the pretrained resolution ensures the positional embeddings (which encode patch positions) are used at their trained values without any interpolation.

**Q: What is the train/val/test split used for?**

A: Training set is used to update model weights. Validation set is used to select the best checkpoint (the epoch with best val AUC) without touching the test set. Test set is only used once at the very end to report final numbers. This prevents data leakage — if we selected hyperparameters based on test performance, our reported numbers would be optimistically biased.

**Q: What does `shuffle=True` do in the training DataLoader and why is it important?**

A: It randomizes the order of samples at the start of each epoch. Without shuffling, the model sees samples in the same order every epoch. This can cause the model to overfit to patterns in the ordering (e.g., if all samples of one class come first in the CSV). Shuffling ensures each batch is a random mix of classes, making gradient estimates more accurate.

---

### Section B: ResNet and CNNs

**Q: What is a residual/skip connection and why does it help?**

A: A residual connection adds the input of a block to its output: `output = F(x) + x`. This helps in two ways. First, it provides a direct gradient path during backpropagation — gradients can flow straight back through the addition without being multiplied by layer weights, reducing vanishing gradients. Second, it makes learning easier: the block only needs to learn the residual change from identity, which is easier when only small adjustments are needed. This allowed training of much deeper networks (50, 100, even 1000 layers).

**Q: What is the purpose of global average pooling in ResNet before the FC layer?**

A: After `layer4`, the feature map has shape `[B, 512, H', W']`. Global average pooling (GAP) averages spatially: `[B, 512, 1, 1]` → flattened to `[B, 512]`. GAP reduces spatial dimensions to a single descriptor per channel. Compared to flattening (which would give `B × 512 × H' × W'` inputs to the FC layer), GAP: (1) drastically reduces parameters in the FC layer, (2) adds spatial invariance — the classification is not sensitive to exactly where a feature appears in the image, (3) allows the model to handle variable input sizes.

**Q: What is the difference between fine-tuning and feature extraction?**

A: In **feature extraction**, you freeze all pretrained weights and only train the new head (the replaced FC layer). In **fine-tuning**, you train all weights (or some subset) including the pretrained ones, but with a small learning rate to avoid destroying the pretrained knowledge. We do full fine-tuning (all weights with lr=1e-4), which generally gives better results when you have enough data.

**Q: Why is 1e-4 a small learning rate? What happens if it's too large?**

A: The pretrained weights are already in a good region of the loss landscape for general image features. A large learning rate (e.g., 0.1) would cause large weight updates that could destroy these pretrained features — the model would "forget" what it learned on ImageNet and essentially start over. A small learning rate (1e-4) nudges the weights gently toward the satellite image task while preserving most of the pretrained knowledge.

**Q: Why do we only change the final FC layer and not the whole network architecture?**

A: The pretrained weights are only compatible with the original architecture. Changing convolution sizes, adding/removing layers, or restructuring blocks would invalidate the pretrained weights. We only change the head (FC layer) because it has no pretrained weights to preserve — its only job is to map from features to classes, and we're changing the number of classes.

---

### Section C: Squeeze-and-Excitation Blocks

**Q: Explain the squeeze-and-excitation block step by step.**

A: First, the squeeze operation applies global average pooling to the feature map `[B, C, H, W]`, reducing it to `[B, C, 1, 1]`. Each channel's average activation represents how active that channel is across the entire image. Second, the excitation operation passes this through a two-layer network: compress from C to C/16 neurons (bottleneck), apply ReLU, expand back to C neurons, apply Sigmoid. The Sigmoid outputs values between 0 and 1 — the attention weights for each channel. Finally, these weights are multiplied element-wise with the original feature map, scaling each channel up or down based on its importance.

**Q: Why is the reduction ratio r=16?**

A: r=16 is the value used in the original SE-Net paper and has become a standard default. It balances the trade-off between model capacity (more parameters from smaller r) and computational efficiency. The bottleneck with r=16 still has enough parameters to learn meaningful channel relationships without significantly increasing the model size.

**Q: Can SE blocks be inserted anywhere? Why after each stage instead of after each residual block?**

A: SE blocks can technically be inserted after any set of operations. Inserting after each residual block (more frequent) would give finer-grained channel recalibration. Inserting after each stage (as we do) is more computationally efficient and still effective because each stage operates at the same spatial resolution — the feature maps within a stage are already somewhat related. In the original SE-Net paper, SE blocks were inserted after each residual block; we do a coarser version per the assignment specification.

**Q: What do you expect SE blocks to improve and why?**

A: SE blocks should help distinguish visually similar classes. For example, AnnualCrop and PermanentCrop both show agricultural fields but have different texture patterns. SE blocks let the model learn: "when I see this texture, up-weight channels that capture periodic crop patterns." Similarly, Forest vs. HerbaceousVegetation both show vegetation, but forest has a denser, more uniform canopy texture — SE blocks can learn to emphasize channels that differentiate these.

---

### Section D: Vision Transformers (DeiT-3)

**Q: How does patch embedding work in ViT?**

A: The 384×384 image is divided into non-overlapping 16×16 patches, giving 24×24 = 576 patches. Each patch is a 16×16×3 = 768-dimensional vector (flattened pixel values). This is linearly projected to a D-dimensional embedding vector using a learned weight matrix `[768 × D]`. The result is 576 embedding vectors, one per patch, which form the input sequence to the transformer.

**Q: What is the [CLS] token and why is it used?**

A: The [CLS] (Classification) token is a special learnable vector prepended to the sequence of patch embeddings. It has no initial spatial meaning. Through self-attention across all 577 tokens (576 patches + CLS), the CLS token aggregates information from all patches. By the final transformer block, it holds a global representation of the image. The FC classification head is applied only to this CLS token's output, producing the class logits.

**Q: Why do transformers need positional encodings?**

A: Self-attention is permutation-invariant — if you shuffle all patches, the attention output is the same (just shuffled). The model has no inherent sense of where each patch is. Positional encodings (learned vectors added to each patch embedding) give each position a unique signature, allowing the model to learn that patches in the top-left corner behave differently from patches in the center.

**Q: What is multi-head attention and why use multiple heads?**

A: Instead of one set of Q, K, V projections, multi-head attention runs `h` parallel attention operations (heads), each with smaller dimension `D/h`. The outputs of all heads are concatenated and projected back to D. Multiple heads allow the model to attend to different types of relationships simultaneously — one head might attend to nearby patches (local context), another to semantically similar patches far away, another to edges, etc. Combining them gives a richer representation than any single attention pattern.

**Q: How does DeiT-3 differ from the original ViT?**

A: DeiT-3 uses a better training recipe: stronger regularization (stochastic depth, more augmentation), a refined training procedure, and achieves better performance with fewer training examples. The "data-efficient" in DeiT means it can be pretrained more effectively on ImageNet (without needing JFT-300M, which the original ViT required for best results). DeiT-3 specifically uses a re-training recipe focused on producing a strong ImageNet classifier that transfers well to downstream tasks.

**Q: ViT vs CNN for satellite imagery — which is better?**

A: In this assignment, both achieve similar accuracy (~98% test accuracy). CNNs have a strong inductive bias for local patterns (good for textures, local structures) and are data-efficient. ViTs can capture long-range dependencies (a patch of a river far from the bank still knows it's a river because it attends globally). For satellite imagery specifically, global context can be important — the surroundings of a highway look different from the surroundings of a river. ViTs may have an edge in distinguishing context-dependent classes, though with 10 epochs and a pretrained model, the difference is often small.

---

### Section E: Dynamic Tanh (DyT)

**Q: What does Layer Normalization actually compute?**

A: For a token embedding vector `x` of dimension D:
```
mean = (1/D) * sum(x_i)
var = (1/D) * sum((x_i - mean)^2)
x_normalized = (x - mean) / sqrt(var + epsilon)
output = gamma * x_normalized + beta
```
where `gamma` and `beta` are learnable parameters (same shape as x). The key operation is: subtract mean (zero-centering) and divide by std (unit variance), then re-scale and shift with learned parameters.

**Q: Why does LayerNorm resemble tanh?**

A: LayerNorm clips extreme values — inputs far from the mean get normalized toward zero. This "S-shaped" compression of extremes is mathematically similar to tanh, which also maps large positive inputs to ~1 and large negative inputs to ~-1, with an approximately linear region near zero. The authors visualized learned LayerNorm input-output curves and empirically found they looked like scaled tanh curves.

**Q: What is the key difference between DyT and LayerNorm?**

A: LayerNorm computes statistics (mean, variance) across all features of a single token — it's a **data-dependent normalization** that adapts to each input. DyT is **fixed** (given the same `alpha` and input, the output is always the same) — it applies element-wise `tanh(alpha * x)` independently. DyT has no dependence on the statistics of other elements in the vector, making it simpler and faster. The drawback is loss of the centering and standardization effect that LayerNorm provides.

**Q: How is `alpha` initialized and why at 0.5?**

A: `alpha` is initialized to 0.5. With `alpha=0.5`, `tanh(0.5 * x)` is approximately `0.46 * x` for small x (near-linear), which prevents a sudden nonlinearity at the start of training. The pretrained model's activations are calibrated for LayerNorm; starting with a gentle DyT avoids disrupting the pretrained representations too much at initialization.

**Q: Does DyT have the same number of parameters as LayerNorm?**

A: Almost. LayerNorm has `2D` parameters (`gamma` and `beta` vectors of size D). DyT has `D` parameters (just `alpha` of size D). So DyT has half the parameters, though both are negligibly small compared to the total model size.

---

### Section F: Focal Loss

**Q: Derive the Focal Loss formula from CrossEntropyLoss.**

A: CrossEntropyLoss for the correct class: `CE = -log(p)` where p is the predicted probability for the correct class. Focal Loss adds a modulating factor: `FL = -alpha * (1-p)^gamma * log(p)`.

When `p` is high (easy example): `(1-p)^gamma ≈ 0`, so the loss is nearly 0 — easy examples are down-weighted.
When `p` is low (hard example): `(1-p)^gamma ≈ 1`, so the loss is approximately `alpha * CE` — hard examples receive nearly full gradient signal.

**Q: When would Focal Loss significantly outperform CE in our task?**

A: If some classes had very few samples (class imbalance), CE would be dominated by the majority class gradients. Focal Loss would help the model focus on rare, hard classes. In our balanced land-use dataset, the improvement might be marginal. However, pairs of visually similar classes (AnnualCrop vs. PermanentCrop; HerbaceousVegetation vs. Pasture) might show hard examples that Focal Loss handles better.

**Q: Why gamma=1.5 instead of the standard 2.0?**

A: The original gamma=2.0 was tuned for object detection with extreme class imbalance (1000:1 background-to-foreground ratio). Our dataset has approximately equal class sizes, so the imbalance is much milder. A smaller gamma (1.5) provides gentler down-weighting of easy examples, which is more appropriate when the "easy" vs "hard" distinction is not as dramatic as in detection.

---

### Section G: Grad-CAM and Attention Maps

**Q: How do you register hooks in PyTorch and why are they used?**

A: Hooks are functions that PyTorch calls automatically at certain points in the computation graph:
- `register_forward_hook(fn)`: called after a module's forward pass, receives (module, input, output)
- `register_full_backward_hook(fn)`: called after backward pass, receives (module, grad_input, grad_output)

In the code:
```python
target_layer.register_forward_hook(self._save_acts)   # saves feature maps
target_layer.register_full_backward_hook(self._save_grads)  # saves gradients
```

Hooks let us intercept activations and gradients without modifying the model's forward method — we can "spy" on intermediate computations.

**Q: Why `torch.relu` on the CAM?**

A: Channels with negative importance weights (which would decrease the class score) are irrelevant for visualizing what activated the class. The ReLU zeros out negative contributions, keeping only the spatial regions that positively contributed to the prediction. Without ReLU, you'd also highlight regions that suppress the class, making the visualization harder to interpret.

**Q: What is the limitation of using only the last transformer block's attention?**

A: Attention is computed at every transformer block. Early blocks attend to low-level features (local textures, edges); later blocks attend to higher-level semantics (object parts, global context). Using only the last block might miss important early-layer attention patterns. A more sophisticated approach is "attention rollout" — multiplying attention matrices across all layers to propagate the CLS token's influence all the way back to the input patches. Our implementation uses the simpler last-block approach, which is still informative and standard in practice.

---

### Section H: Training and Engineering

**Q: What is the GradScaler used for in mixed precision training?**

A: In float16, gradients can become too small to represent (underflow to zero), causing no learning. `GradScaler` multiplies the loss by a large scale factor before `backward()`, inflating the gradients to float16-representable range. Before the optimizer step, it divides the gradients back down (unscaling). If any gradients are still infinite/NaN after unscaling, the step is skipped and the scale factor is reduced. Over time, the scale factor adapts to the largest safe value.

**Q: What does `copy.deepcopy(model.state_dict())` do and why is it necessary?**

A: `state_dict()` returns a dictionary of all parameter tensors. Without `deepcopy`, we'd store a reference to the same tensors that are updated every step — the "saved" state would actually reflect the current (not the best) weights. `deepcopy` creates a completely independent copy, so our saved best-epoch weights are frozen in time.

**Q: Why must the test set only be evaluated once?**

A: If you evaluate on the test set repeatedly and make decisions (e.g., hyperparameter choices) based on test performance, the test set effectively becomes part of training. The reported test metrics would be optimistically biased because the model was implicitly selected to perform well on that specific test set. To get an honest estimate of real-world performance, the test set must be treated as completely unseen data.

**Q: What is the difference between `model.train()` and `model.eval()`?**

A: Certain layers behave differently during training vs inference:
- **Dropout**: During training, randomly zeros some activations (regularization). During eval, passes all activations through unchanged (but scales them to maintain expected values).
- **Batch Normalization**: During training, uses batch statistics (mean/variance of current batch). During eval, uses running statistics accumulated during training (more stable since batch size at test time might vary).

Forgetting to call `model.eval()` during evaluation is a common bug — the model would give noisy, inconsistent predictions.

**Q: Why does training use `non_blocking=True` when transferring tensors to GPU?**

A: `non_blocking=True` allows the CPU to continue executing (e.g., loading the next batch) while the GPU transfer happens asynchronously. With `pin_memory=True` in the DataLoader, this is especially effective because pinned memory can be transferred to GPU without going through the CPU's virtual memory system. Together, these settings overlap data loading with GPU computation, reducing idle time.

---

### Section I: The Big Picture / Conceptual

**Q: What are the key differences between CNNs and Transformers for vision?**

A: CNNs process images hierarchically through local convolutions. They have strong inductive biases (translation equivariance, locality) baked in, making them sample-efficient and good at detecting local patterns. Transformers process all patches simultaneously with global self-attention — every patch can directly interact with every other patch from the first layer. Transformers have fewer inductive biases (they must learn spatial relationships from data) but can model complex global dependencies. With sufficient pretraining data, Transformers often outperform CNNs; with limited data, CNNs' inductive biases are advantageous.

**Q: If you had to pick one model for production deployment for satellite land-use classification, which would you choose and why?**

A: For production, I'd lean toward ResNet-18+SE (Task 1.2) for most scenarios:
- Smaller memory footprint (uses 224×224 input vs 384×384)
- Faster inference (fewer computations)
- Easier to deploy on edge devices or lower-cost hardware
- Performance is comparable to DeiT-3 on this dataset

If computational resources are not a constraint and capturing global context is crucial (e.g., distinguishing land-use types where surrounding context matters), DeiT-3 might be preferable. For a real deployment, I'd also run more epochs and use data augmentation.

**Q: What improvements could you make to this assignment if you had more time?**

A:
1. **Data augmentation**: Random flips, rotations, color jitter to improve generalization
2. **Learning rate scheduling**: Cosine annealing or warmup-then-decay instead of constant lr
3. **More epochs**: 10 epochs is relatively few; 30–50 epochs with early stopping might give better results
4. **Layer-wise learning rate**: Use a smaller lr for early layers (less fine-tuning needed) and larger lr for the new head
5. **Ensemble**: Average predictions from multiple models (CE + Focal, or CNN + ViT)
6. **Hyperparameter search**: Grid or Bayesian search over alpha/gamma for Focal Loss
7. **Advanced ViT training**: Use the DeiT-3 recommended training recipe (layer decay, stochastic depth, etc.)
8. **Multi-spectral inputs**: The dataset has more than RGB bands; using all bands could improve accuracy

**Q: Why do we use Adam and not SGD?**

A: Adam (Adaptive Moment Estimation) maintains per-parameter adaptive learning rates using estimates of first-order (mean of gradients) and second-order (variance of gradients) moments. This makes it less sensitive to the initial learning rate choice and generally converges faster in practice. SGD with momentum can achieve better final performance with careful tuning, but requires more careful learning rate scheduling (warm restarts, cosine annealing, etc.). For a fixed 10-epoch experiment with a fixed lr, Adam is more reliable.

**Q: What would happen if we used a batch size of 1?**

A: Very slow training (poor GPU utilization). The gradient estimate from a single sample is very noisy — the gradient direction might not point toward the true loss minimum, causing the model to take erratic steps. Batch Normalization would also behave poorly (statistics from 1 sample are meaningless). With batch size 1, training would be slow and unstable.

**Q: What is the purpose of `torch.no_grad()` during evaluation?**

A: During a forward pass, PyTorch normally builds a **computation graph** — it tracks all operations to enable automatic differentiation (backpropagation). During evaluation, we don't need to compute gradients (no weight updates happen). Wrapping evaluation in `torch.no_grad()` tells PyTorch to skip building the computation graph, saving significant memory (no need to store intermediate activations for gradient computation) and speeding up the forward pass by ~20-30%.

---

*This document covers the full assignment. Good luck in your viva!*
