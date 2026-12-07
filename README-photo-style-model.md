# StyleNet — Unpaired Multi-Style Photo Stylization

> **Project type:** Deep learning / computer vision  
> **Task:** Unpaired, reference-guided artistic style transfer  
> **Implementation:** TensorFlow / Keras  
> **Primary artifact inspected:** `photo-style-generator.ipynb`

StyleNet transforms a photograph into an image that preserves the photograph's scene structure while adopting the visual appearance of a reference painting. It is designed for **unpaired** training: a COCO photograph and a WikiArt painting are sampled independently, so the model is not given a ground-truth stylized version of each photograph.

The implementation combines a content encoder, a style encoder, adaptive instance normalization (AdaIN), style-conditioned decoder blocks, gated content skip connections, and a frozen VGG19 feature extractor for perceptual constraints. The style encoder also predicts the WikiArt folder-level style category through an auxiliary classifier.

> **Reproducibility and evidence note**  
> This README is based on the source code in the uploaded notebook. The notebook has 15 cells, but its cells have no recorded execution counts or outputs. Consequently, architecture and configured hyperparameters can be documented from code, while actual dataset cardinalities, trained metrics, parameter totals, checkpoint size, runtime, and visual results cannot be verified from this artifact. Such values are marked as unavailable rather than estimated.

---

## Table of Contents

- [1. Problem and Motivation](#1-problem-and-motivation)
- [2. Model at a Glance](#2-model-at-a-glance)
- [3. End-to-End Processing Pipeline](#3-end-to-end-processing-pipeline)
- [4. Network Architecture](#4-network-architecture)
  - [4.1 Content Encoder](#41-content-encoder)
  - [4.2 Style Encoder](#42-style-encoder)
  - [4.3 AdaIN at the Bottleneck](#43-adain-at-the-bottleneck)
  - [4.4 Style-Conditioned Decoder](#44-style-conditioned-decoder)
  - [4.5 Gated Skip Connections](#45-gated-skip-connections)
  - [4.6 Output Head](#46-output-head)
- [5. Training Objective](#5-training-objective)
- [6. Datasets and Data Pipeline](#6-datasets-and-data-pipeline)
- [7. Training Configuration](#7-training-configuration)
- [8. Evaluation Protocol and Metrics](#8-evaluation-protocol-and-metrics)
- [9. Experimental Results](#9-experimental-results)
- [10. Qualitative Visualizations](#10-qualitative-visualizations)
- [11. Installation and Usage](#11-installation-and-usage)
- [12. Checkpoints and Generated Artifacts](#12-checkpoints-and-generated-artifacts)
- [13. Limitations and Future Work](#13-limitations-and-future-work)
- [14. Project Structure](#14-project-structure)
- [15. References and Acknowledgements](#15-references-and-acknowledgements)

---

## 1. Problem and Motivation

### 1.1 Task definition

Given:

- a **content image** \(C\), typically a natural photograph;
- a **style image** \(S\), typically a painting;

StyleNet predicts a stylized image:

\[
Y = G(C, E_s(S)),
\]

where \(E_s\) is the style encoder and \(G\) is the content-conditional generator/decoder.

The desired output \(Y\) should retain important spatial structure from \(C\)—objects, layout, and broad scene geometry—while adopting appearance characteristics from \(S\), such as color distribution, contrast, texture statistics, and brushwork-like feature responses.

The training setup is **unpaired**. There is no target image \(Y^*\) for a particular content/style pair. Instead, the model is optimized using feature-space content constraints, multi-scale style-statistic matching, identity reconstruction, total variation regularization, and an auxiliary style-category objective.

### 1.2 Why this problem matters

Reference-guided stylization is a useful image-to-image generation task because it separates *what is depicted* from *how it is rendered*. A practical system should accept a new photograph and a new style reference at inference time, rather than requiring a separately trained generator for every artistic style.

The notebook also exposes style embeddings independently from content generation. This enables a style to be encoded once, reused for several photographs, and blended with another style representation.

### 1.3 Main challenges

1. **Content/style disentanglement.** The output should not simply copy the painting or reduce the photograph to a color-shifted version.
2. **Unpaired supervision.** No pixel-aligned target exists for each sampled photograph/painting pair.
3. **Multi-scale appearance.** Color and local texture can be visible at shallow feature levels, while broader artistic characteristics emerge at deeper levels.
4. **Spatial detail preservation.** A heavily downsampled bottleneck alone may lose edges and local structure; the decoder therefore receives selected encoder features through skip connections.
5. **Stable style conditioning.** Normalization and style-dependent affine modulation must avoid unstable feature statistics during training.
6. **Style imbalance.** A large art movement folder should not dominate the style encoder simply because it contains more files.

### 1.4 Proposed approach and implementation contributions

The uploaded implementation combines the following design choices:

- A **content encoder** with three stride-2 stages and two residual blocks at the bottleneck.
- A **style encoder** with five stride-2 stages, preserving feature mean and standard deviation at each scale rather than applying instance normalization to its feature maps.
- A 256-dimensional style vector, plus projected style mean and standard deviation used for bottleneck AdaIN.
- **AdaIN** at the content bottleneck, followed by style-conditioned normalization in the decoder.
- **Two gated skip connections** from the content encoder, each transformed by style modulation before fusion.
- A frozen **VGG19** feature extractor for perceptual content and style constraints.
- A sparse style-classification head trained from the WikiArt folder labels.
- Uniform sampling across retained WikiArt style folders.

These are properties of the supplied implementation. The notebook does not include a formal ablation study demonstrating the individual contribution of each component.

---

## 2. Model at a Glance

| Property | Implemented configuration |
|---|---|
| Model name used in code | `StyleTransferNet` / `StyleNet` |
| Task | Unpaired reference-guided artistic style transfer |
| Content domain | COCO photographs |
| Style domain | WikiArt paintings |
| Training image size | 256 × 256 × 3 |
| Content encoder width | `BASE_CH = 32` |
| Style embedding dimension | `STYLE_DIM = 256` |
| Residual blocks per encoder bottleneck / decoder bottleneck | `N_RES = 2` |
| Content downsampling | 3 stride-2 stages: 256 → 128 → 64 → 32 |
| Style downsampling | 5 stride-2 stages: 256 → 128 → 64 → 32 → 16 → 8 |
| Style injection | Bottleneck AdaIN + style-conditioned decoder modulation |
| Skip fusion | Two style-modulated scalar-gated additive skips |
| Output channels | 3 (RGB) |
| Trainable parameters | `8,195,525 + 257 × NUM_STYLES` for the configured widths (derived from layer dimensions; VGG19 is excluded) |
| Output activation | No sigmoid or tanh in the RGB head |
| Perceptual feature network | Frozen ImageNet-pretrained VGG19, no top classifier |
| Adversarial discriminator | Not implemented |

### 2.1 High-level architecture

```mermaid
flowchart TD
    C[Content photograph C<br/>B × 256 × 256 × 3] --> CE[Content Encoder]
    S[Style reference S<br/>B × 256 × 256 × 3] --> SE[Style Encoder]

    CE --> F[Content feature pyramid<br/>c0, c1, c2, bottleneck]
    SE --> Z[Style bundle<br/>z: 256 dims<br/>mu and sigma: 256 channels]

    F --> B[Content bottleneck<br/>B × 32 × 32 × 256]
    Z --> A[AdaIN at bottleneck]
    B --> A

    A --> DB[Style-conditioned residual blocks]
    Z --> DB
    DB --> U1[Upsample ×2 + conv + StyleMod<br/>64 × 64 × 128]
    Z --> U1
    F --> G1[Project + StyleMod + scalar gate<br/>c2 skip]
    G1 --> M1[Add skip]
    U1 --> M1

    M1 --> U2[Upsample ×2 + conv + StyleMod<br/>128 × 128 × 64]
    Z --> U2
    F --> G2[Project + StyleMod + scalar gate<br/>c1 skip]
    G2 --> M2[Add skip]
    U2 --> M2

    M2 --> U3[Upsample ×2 + conv + StyleMod<br/>256 × 256 × 32]
    Z --> U3
    U3 --> RGB[7 × 7 reflection-padded RGB convolution]
    RGB --> Y[Stylized output Y<br/>B × 256 × 256 × 3]
```

The diagram shows the main information flow. The auxiliary style classifier branches from the style embedding and is used only as a training constraint; it is not required by the image-generation path.

---

## 3. End-to-End Processing Pipeline

### 3.1 Training-time pipeline

```mermaid
flowchart TD
    A[COCO photograph files] --> CIDX[Recursive indexing and hash split]
    B[WikiArt painting files] --> SIDX[Folder-based style indexing and hash split]
    CIDX --> CP[Decode RGB, resize short side to 300]
    SIDX --> SP[Decode RGB, resize short side to 300]
    CP --> CA[Random 256 × 256 crop + random horizontal flip]
    SP --> SA[Random 256 × 256 crop + random horizontal flip]
    CA --> CB[Batch content images]
    SA --> SB[Batch style images + style IDs]
    CB --> G[StyleNet: encode style, encode content, generate]
    SB --> G
    G --> Y[Generated stylized image]
    Y --> L[VGG19 content/style losses + TV + identity + style classification]
    L --> OPT[Gradient accumulation, global-norm clipping, Adam]
    OPT --> CK[Epoch checkpoints, best checkpoint, history.json]
```

Content and style images are sampled independently and paired only when the two streams are zipped into a batch. There is no correspondence between an individual COCO image and a WikiArt image.

### 3.2 Inference-time pipeline

1. Load a content image as a three-channel float tensor in `[0, 1]`.
2. Optionally downscale the content image so its longest side is at most 768 pixels (`load_image` default).
3. Resize the style reference to 256 × 256 and encode it into a style bundle.
4. Reflect-pad the content tensor on the bottom and right so its spatial dimensions are multiples of 32.
5. Encode content features and generate the stylized image using the style bundle.
6. Crop away the padding and clip the final image into `[0, 1]` for display/export.

The helper functions accept arbitrary content-image dimensions. The network itself is fully convolutional, but GPU memory and compute requirements increase with the content resolution.

### 3.3 Tensor layout and notation

The implementation uses TensorFlow's channels-last convention:

\[
X \in \mathbb{R}^{B \times H \times W \times C},
\]

where \(B\) is batch size, \(H\) and \(W\) are spatial dimensions, and \(C\) is the number of channels.

The exact training input is `B × 256 × 256 × 3`, with `B = 8` by default. Shape annotations below refer to this configuration unless stated otherwise.

---

## 4. Network Architecture

### 4.1 Content Encoder

**Purpose:** Extract spatially organized representations of the photograph while retaining intermediate feature maps for decoder fusion.

The content encoder is implemented by `ContentEncoder`. It consists of a 7 × 7 stem convolution, three downsampling convolutions, and two residual blocks at the lowest resolution.

| Stage | Operation | Output tensor |
|---|---|---|
| Input | RGB image | `B × 256 × 256 × 3` |
| Stem | 7 × 7 reflection-padded convolution, 32 channels; InstanceNorm; ReLU | `B × 256 × 256 × 32` (`c0`) |
| Downsample 1 | 3 × 3 convolution, stride 2, 64 channels; InstanceNorm; ReLU | `B × 128 × 128 × 64` (`c1`) |
| Downsample 2 | 3 × 3 convolution, stride 2, 128 channels; InstanceNorm; ReLU | `B × 64 × 64 × 128` (`c2`) |
| Downsample 3 | 3 × 3 convolution, stride 2, 256 channels; InstanceNorm; ReLU | `B × 32 × 32 × 256` (`c3`) |
| Residual trunk | Two `ResBlockIN` blocks, 256 channels | `B × 32 × 32 × 256` (`bottleneck`) |

#### Residual block (`ResBlockIN`)

Each content residual block applies:

1. 3 × 3 reflection-padded convolution;
2. non-affine instance normalization;
3. ReLU;
4. a second 3 × 3 reflection-padded convolution;
5. a second instance normalization;
6. element-wise residual addition.

For input feature map \(x\), the block is:

\[
h = \operatorname{IN}(W_1 * x),
\]

\[
r = \operatorname{IN}(W_2 * \operatorname{ReLU}(h)),
\]

\[
\operatorname{ResBlockIN}(x) = x + r.
\]

Here `*` denotes convolution. The code uses reflection padding before each convolution to reduce boundary artifacts associated with zero padding. The residual path preserves an identity route through the block while the convolutional branch refines the content representation.

#### Instance normalization

For a feature map \(x\), the implementation computes each sample's mean and variance independently for every channel over the spatial axes:

\[
\mu_{b,c} = \frac{1}{HW}\sum_{h,w}x_{b,h,w,c},
\]

\[
\sigma_{b,c} = \sqrt{\frac{1}{HW}\sum_{h,w}(x_{b,h,w,c}-\mu_{b,c})^2 + \epsilon},
\]

\[
\operatorname{IN}(x) = \frac{x-\mu}{\sigma}.
\]

The configured epsilon is `1e-5`. Statistics are explicitly calculated in float32, including when mixed precision is enabled.

The encoder returns `c0`, `c1`, `c2`, and `bottleneck`. In the current decoder, `c1` and `c2` are consumed by skip connections; `c0` is returned but is not fused into the decoder.

### 4.2 Style Encoder

**Purpose:** Encode the appearance of a reference painting independently of the content image.

The `StyleEncoder` deliberately does **not** apply instance normalization to its convolutional feature maps. Its stated design rationale is that feature-channel means and standard deviations are treated as style descriptors; normalizing them away inside this encoder would remove information the model is explicitly trying to extract.

The encoder uses five stride-2 reflection-padded 3 × 3 convolutions, each followed by LeakyReLU with slope 0.2.

| Stage | Spatial size | Channels | Statistics appended to style vector |
|---|---:|---:|---|
| 1 | 128 × 128 | 32 | 32 means + 32 standard deviations |
| 2 | 64 × 64 | 64 | 64 means + 64 standard deviations |
| 3 | 32 × 32 | 128 | 128 means + 128 standard deviations |
| 4 | 16 × 16 | 256 | 256 means + 256 standard deviations |
| 5 | 8 × 8 | 256 | 256 means + 256 standard deviations |

The resulting multi-scale statistics vector has dimension:

\[
2(32 + 64 + 128 + 256 + 256) = 1472.
\]

This vector is passed through:

\[
1472 \rightarrow 512\; (\text{ReLU}) \rightarrow 256,
\]

to produce the style embedding \(z_{style}\). The final dense layer has no specified activation in the notebook.

#### Style-statistics projection for AdaIN

The deepest style feature map (`B × 8 × 8 × 256`) is passed through a 1 × 1 convolution projecting it to 256 channels. The spatial mean and standard deviation of this projected feature map form:

- `mu`: `B × 1 × 1 × 256`;
- `sigma`: `B × 1 × 1 × 256`.

The encoder therefore returns a style bundle:

```python
{
    "z": ...,       # B × 256
    "mu": ...,      # B × 1 × 1 × 256
    "sigma": ...,   # B × 1 × 1 × 256
    "logits": ...,  # B × number_of_styles; present when classifier is enabled
}
```

#### Auxiliary style classifier

When `USE_STYLE_CLS=True`, a dense layer maps `z` to one logit per retained WikiArt style folder. The classifier is supervised using the folder-derived integer style ID and sparse softmax cross-entropy.

This head encourages the embedding to retain information about the folder-level category. It does not directly classify the generated image, and the logits are not needed for image synthesis.

### 4.3 AdaIN at the Bottleneck

**Purpose:** Align the content bottleneck's channel statistics with the style reference while keeping the content feature's normalized spatial activation pattern.

The style encoder returns a channel-wise target mean and standard deviation. They are applied to the content bottleneck using adaptive instance normalization:

\[
\operatorname{AdaIN}(x,\mu_s,\sigma_s)
= \sigma_s \left(\frac{x-\mu(x)}{\sigma(x)}\right)+\mu_s.
\]

Here:

- \(x\) is the content bottleneck (`B × 32 × 32 × 256`);
- \(\mu(x)\) and \(\sigma(x)\) are its per-sample, per-channel spatial statistics;
- \(\mu_s\) and \(\sigma_s\) are the projected style statistics returned by the style encoder.

Because the channel counts match at 256, the style statistics can be broadcast across the 32 × 32 content feature map. This is the first explicit style injection point in the generation path.

### 4.4 Style-Conditioned Decoder

**Purpose:** Reconstruct a full-resolution RGB image from the stylized bottleneck while repeatedly injecting the style embedding.

The decoder starts with two `ModResBlock` residual blocks at `32 × 32 × 256`, then performs three nearest-neighbor upsampling stages.

#### Modulated residual block (`ModResBlock`)

Each block contains two reflection-padded 3 × 3 convolutions. Each convolution is followed by a `StyleMod` operation; the first is followed by LeakyReLU with slope 0.2. The second modulated feature is added to the block input:

\[
h = \operatorname{LReLU}(\operatorname{StyleMod}(W_1*x,z)),
\]

\[
r = \operatorname{StyleMod}(W_2*h,z),
\]

\[
\operatorname{ModResBlock}(x,z)=x+r.
\]

#### Style modulation (`StyleMod`)

A dense layer maps the 256-dimensional style embedding to `2 × channels` values. These are split into per-channel scale and bias parameters:

\[
(\gamma,\beta)=\operatorname{split}(W_z z+b_z),
\]

\[
\operatorname{StyleMod}(x,z)=\operatorname{IN}(x)\odot(1+\gamma)+\beta.
\]

The scale and bias are broadcast over height and width. The dense kernel and bias are both initialized to zero, so the modulation initially reduces to instance-normalized features (`gamma = 0`, `beta = 0`) and learns style-dependent deviations during training.

#### Decoder stages

| Stage | Operation | Feature shape before skip fusion |
|---|---|---|
| Bottleneck | Two `ModResBlock` modules | `B × 32 × 32 × 256` |
| Up 1 | Nearest-neighbor ×2; 3 × 3 convolution to 128 channels; StyleMod; LeakyReLU | `B × 64 × 64 × 128` |
| Up 2 | Nearest-neighbor ×2; 3 × 3 convolution to 64 channels; StyleMod; LeakyReLU | `B × 128 × 128 × 64` |
| Up 3 | Nearest-neighbor ×2; 3 × 3 convolution to 32 channels; StyleMod; LeakyReLU | `B × 256 × 256 × 32` |
| RGB head | 7 × 7 reflection-padded convolution to 3 channels | `B × 256 × 256 × 3` |

Style conditioning is applied at every decoder resolution, not only at the bottleneck. This gives the decoder the opportunity to adjust appearance at coarse and fine spatial scales.

### 4.5 Gated Skip Connections

**Purpose:** Reintroduce spatial detail from the content encoder without allowing unmodulated content features to bypass style transformation.

Two skips are used:

- `c2`: `B × 64 × 64 × 128`, fused after the first upsampling stage;
- `c1`: `B × 128 × 128 × 64`, fused after the second upsampling stage.

Each skip is processed by `SkipGate`:

1. a 1 × 1 reflection-padded convolution projects the skip feature;
2. `StyleMod` applies style-dependent normalization and affine modulation;
3. a single trainable scalar gate multiplies the transformed skip;
4. the gated feature is added to the decoder feature map.

For skip tensor \(s\), style vector \(z\), and learned scalar \(g\):

\[
\operatorname{SkipGate}(s,z)=g\cdot\operatorname{StyleMod}(W_{1\times1}*s,z).
\]

The gate scalar is initialized to `0.3` in both skip modules. The additive fusion is:

\[
h_{fused}=h_{decoder}+\operatorname{SkipGate}(s,z).
\]

The scalar is trainable. This gives the network control over how strongly each skip contributes while ensuring the skip itself is style-conditioned.

### 4.6 Output Head

The final `to_rgb` layer is a 7 × 7 reflection-padded convolution with three output channels. It is configured to use float32 output under a mixed-precision policy.

There is **no sigmoid or tanh activation** after this convolution in the model definition. Training losses operate on the raw network output. The inference helper clips the generated image to `[0, 1]` before returning it:

```python
return np.clip(y.numpy()[0, :h, :w, :], 0, 1)
```

This distinction matters when reproducing the training objective and interpreting output ranges.

---

## 5. Training Objective

The project has no paired stylized targets. The generator is optimized through constraints on the generated image and its feature representations.

### 5.1 Frozen VGG19 feature extractor

A Keras VGG19 network is instantiated with `include_top=False` and ImageNet weights. All VGG layers are frozen. The implementation extracts activations from:

- `block1_conv1`;
- `block2_conv1`;
- `block3_conv1`;
- `block4_conv1`.

The deepest selected feature layer, `block4_conv1`, is used for the content loss. All four selected layers are used for style-statistic matching.

Before feature extraction, the code converts input images from `[0, 1]` to `[0, 255]` and applies the Keras VGG19 Caffe preprocessing function.

For a 256 × 256 input, the selected VGG feature-map sizes are:

| VGG layer | Feature-map shape |
|---|---|
| `block1_conv1` | `B × 256 × 256 × 64` |
| `block2_conv1` | `B × 128 × 128 × 128` |
| `block3_conv1` | `B × 64 × 64 × 256` |
| `block4_conv1` | `B × 32 × 32 × 512` |

### 5.2 Content loss

**Purpose:** Preserve the semantic and spatial content of the source photograph.

The loss is mean squared error between generated and content-image activations at `block4_conv1`:

\[
\mathcal{L}_{content}=
\operatorname{MSE}\left(\phi_{b4}(Y),\phi_{b4}(C)\right),
\]

where \(\phi_{b4}\) denotes the frozen VGG19 `block4_conv1` activation.

Using the deeper selected layer is intended to emphasize higher-level image structure rather than forcing shallow activations—which are also sensitive to appearance and texture—to remain identical.

### 5.3 Style loss

**Purpose:** Match the generated image's multi-scale feature-channel statistics to those of the reference painting.

For each selected VGG layer \(i\), the implementation computes spatial channel means and standard deviations for generated and style features. The style loss is:

\[
\mathcal{L}_{style} = \sum_{i=1}^{4}
\left[
\operatorname{MSE}(\mu(\phi_i(Y)),\mu(\phi_i(S)))
+
\operatorname{MSE}(\sigma(\phi_i(Y)),\sigma(\phi_i(S)))
\right].
\]

Here \(\mu\) and \(\sigma\) are computed independently for each sample and feature channel over the spatial dimensions. Unlike a Gram-matrix style loss, this implementation directly matches means and standard deviations at the selected feature layers.

The multi-layer formulation provides constraints at several representation scales: shallower layers can respond to local appearance, while deeper layers describe broader feature statistics.

### 5.4 Total variation loss

**Purpose:** Penalize abrupt local changes in the generated image.

The implementation computes the mean absolute difference between neighboring pixels horizontally and vertically:

\[
\mathcal{L}_{TV}=
\operatorname{mean}(|Y_{:,1:,:,:}-Y_{:,:-1,:,:}|)
+
\operatorname{mean}(|Y_{:,:,1:,:}-Y_{:,:,:-1,:}|).
\]

This is a first-order smoothness regularizer. Its configured weight is deliberately small.

### 5.5 Auxiliary style-classification loss

**Purpose:** Encourage the style embedding to retain information about the WikiArt folder-level style label.

The style classifier predicts logits from \(z_{style}\). The loss is sparse softmax cross-entropy:

\[
\mathcal{L}_{cls}=\operatorname{SparseCE}(q(z_{style}), k),
\]

where \(q\) is the classifier and \(k\) is the integer index corresponding to the style folder.

The notebook also reports classifier accuracy (`cls_acc`) as the fraction of correct style-ID predictions. This is an auxiliary classification diagnostic, not a metric of stylization quality.

### 5.6 Identity loss

**Purpose:** Discourage the generator from discarding the input structure or collapsing into an output that is independent of the provided style/content pair.

The model generates two identity cases:

- `G(C, C)`, where the content image is also used as its style reference;
- `G(S, S)`, where the style image is also the content image.

The loss is:

\[
\mathcal{L}_{identity}=
\operatorname{mean}(|G(C,C)-C|)
+
\operatorname{mean}(|G(S,S)-S|).
\]

This is an L1 reconstruction constraint. It does not require a paired stylized target; both target images are the inputs themselves.

### 5.7 Complete objective and configured weights

The notebook configures:

| Loss term | Configuration variable | Weight | Enabled by default |
|---|---|---:|---|
| Content | `W_CONTENT` | `1.0` | Yes |
| Style | `W_STYLE` | `10.0` | Yes |
| Identity | `W_IDENTITY` | `2.0` | Yes (`USE_IDENTITY_LOSS=True`) |
| Total variation | `W_TV` | `1e-6` | Yes |
| Style classification | `W_STYLE_CLS` | `0.2` | Yes (`USE_STYLE_CLS=True`) |

The configured total objective is:

\[
\boxed{
\mathcal{L}_{total}=
1.0\mathcal{L}_{content}
+10.0\mathcal{L}_{style}
+2.0\mathcal{L}_{identity}
+10^{-6}\mathcal{L}_{TV}
+0.2\mathcal{L}_{cls}
}
\]

The classification term is included when the classifier is enabled and its logits are present. The identity term is included when `USE_IDENTITY_LOSS=True`.

### 5.8 Important implementation detail to verify

In `compute_all_losses`, the notebook creates:

```python
y01 = tf.clip_by_value(y, 0.0, 1.0)
```

but then computes generated-image VGG features using:

```python
f_y = vgg_features(y)
```

rather than `vgg_features(y01)`. Therefore, the current content/style feature losses receive the **unclipped** generator output. The clipped tensor is returned by the loss function but is not used in the generated-image VGG feature extraction. This differs from the nearby code comment describing `y01` as the VGG input and should be reviewed before claiming that VGG losses are evaluated on clipped RGB images.

---

## 6. Datasets and Data Pipeline

### 6.1 COCO — content photographs

- **Dataset configured in notebook:** [MS-COCO on Kaggle](https://www.kaggle.com/datasets/kaisenye/ms-coco)
- **Role:** Content domain.
- **Configured root:** `/kaggle/input/datasets/kaisenye/ms-coco/MS-COCO/train`
- **Input format:** Image files with `.jpg`, `.jpeg`, or `.png` extensions (uppercase variants are also accepted).
- **Selection:** The recursive indexer ignores files smaller than 4 KB and skips hidden filenames.
- **Split:** A deterministic 5% holdout based on an MD5-derived hash of the image basename. The remaining files form the content training pool.
- **Training cap:** The training list is capped at 50,000 images when it exceeds that number. The cap is applied after the train/validation split; the validation list is not capped by this setting.

The notebook does not record the actual number of COCO files found or the final split cardinalities in the supplied upload.

### 6.2 WikiArt — style paintings

- **Dataset configured in notebook:** [WikiArt on Kaggle](https://www.kaggle.com/datasets/steubk/wikiart)
- **Role:** Style-reference domain.
- **Configured root:** `/kaggle/input/datasets/steubk/wikiart`
- **Input format:** Image files using the same extension and minimum-size filtering as the COCO indexer.
- **Style labels:** The immediate style subdirectory name is used as the style label.
- **Minimum folder size:** A style folder is retained only when it contains at least 50 qualifying images.
- **Fallback:** If no qualifying style folders are detected, the code places all discovered images into a single `all` style bucket.
- **Split:** A deterministic 5% holdout is computed per style folder using the image basename.
- **Sampling:** Style folders are sampled uniformly, with probability `1 / NUM_STYLES` per retained style. A painting is then sampled from the selected folder.

Uniform folder sampling is intended to reduce domination by large style categories. The actual number of retained categories and images is runtime-dependent and is not recorded in the uploaded notebook.

### 6.3 Preprocessing

For both domains, `_decode_and_crop` performs:

1. Read image bytes using TensorFlow I/O.
2. Decode to three channels.
3. Convert to float32 in `[0, 1]`.
4. Resize while preserving aspect ratio so the shorter side is 300 pixels (with dimensions constrained to be at least 256).
5. During training, take a random 256 × 256 crop and apply random horizontal flipping.
6. During validation, take a deterministic center crop of 256 × 256.
7. Clip the preprocessed image to `[0, 1]` and set its static shape to `256 × 256 × 3`.

The data pipeline uses parallel mapping, `ignore_errors()` to drop unreadable/truncated examples, batching with `drop_remainder=True`, and prefetching with `AUTOTUNE`.

No color jitter, rotation, random scaling beyond the resize/crop procedure, or other augmentation is implemented in the supplied notebook.

### 6.4 Pairing and batching

The content and style datasets are separate repeated streams. They are zipped to form tuples:

```python
(content_image, style_image, style_id)
```

The pairing is intentionally unpaired: the selected content and style images do not have a semantic or pixel-level correspondence. The default batch size is 8.

### 6.5 Data split caveats

The split hash uses `os.path.basename(path)` rather than the complete relative path. If different directories contain different files with the same basename, they receive the same split assignment. More importantly, in the WikiArt split, if a style folder receives no validation images, the code assigns its final training image to validation (`va = tr[-1:]`). That fallback can create train/validation overlap for that style. The supplied notebook does not include a duplicate audit or an independent test set.

---

## 7. Training Configuration

### 7.1 Configured hyperparameters

| Parameter | Value in notebook |
|---|---:|
| `IMG_SIZE` | 256 |
| `LOAD_SIZE` | 300 |
| `BATCH_SIZE` | 8 |
| `ACCUM_STEPS` | 1 |
| `EPOCHS` | 500 |
| `START_EPOCH` | 50 |
| `STEPS_PER_EPOCH` | 1,500 |
| `VAL_STEPS` | 60 |
| `BASE_CH` | 32 |
| `STYLE_DIM` | 256 |
| `N_RES` | 2 |
| `BASE_LR` | `1e-4` |
| `WARMUP_STEPS` | 1,000 |
| `MIN_LR_FRAC` | 0.05 |
| `GRAD_CLIP_NORM` | 5.0 |
| `VAL_FRACTION` | 0.05 |
| Random seed | 42 |
| Mixed precision | Disabled (`False`) |

### 7.2 Training duration and checkpoint initialization

The training loop is:

```python
for epoch in range(START_EPOCH, EPOCHS):
```

With `START_EPOCH = 50` and `EPOCHS = 500`, this loop executes **450 epochs**, numbered 51 through 500 in its log messages. At 1,500 steps per epoch, that is 675,000 training-loop updates when `ACCUM_STEPS=1` (in addition to the four optimizer updates performed by the pre-training smoke-test code).

The learning-rate schedule is configured using `EPOCHS × STEPS_PER_EPOCH`, i.e. 750,000 total schedule updates. The loop's `START_EPOCH=50` does not reduce that configured schedule length.

Before the optimizer is constructed, the notebook loads an external weights file from:

```text
/kaggle/input/datasets/aliceblington/stylenet-best-weights/stylenet_best.weights.h5
```

This checkpoint is not included in the uploaded notebook. The supplied training path is therefore **checkpoint-initialized fine-tuning**, not a verified from-scratch run. The optimizer is created separately, and the notebook does not restore optimizer state from the external weights file.

To run from scratch, the external `load_weights` cell must be removed or bypassed, and the starting epoch/schedule should be configured deliberately. The current code does not provide a one-flag, tested from-scratch workflow.

### 7.3 Optimizer and learning-rate schedule

The optimizer is Adam with:

- learning rate governed by a warmup-cosine schedule;
- `beta_1 = 0.9`;
- `beta_2 = 0.999`;
- `epsilon = 1e-8`.

The warmup increases linearly to `1e-4` over 1,000 optimizer steps. After warmup, the learning rate follows cosine decay to 5% of the base rate:

\[
\eta_{min}=0.05\times10^{-4}=5\times10^{-6}.
\]

The code clips the global gradient norm to 5.0 before applying gradients.

### 7.4 Gradient accumulation and mixed precision

Gradient accumulators are created for the trainable model variables. With the default `ACCUM_STEPS=1`, each batch is applied as one optimizer update; the code supports increasing this value to aggregate multiple batches.

Mixed precision is disabled by default. The notebook comments that half-precision variance calculations in AdaIN can produce NaNs on nearly uniform feature maps. Spatial means and variances are explicitly computed in float32. If mixed precision is enabled manually, the code wraps Adam with Keras loss scaling.

### 7.5 Reproducibility and runtime safeguards

The notebook sets Python, NumPy, and TensorFlow random seeds to 42 and enables GPU memory growth where possible. It also runs smoke-test optimizer steps before the long training loop and checks periodically for non-finite loss values.

These settings improve repeatability and runtime robustness, but the notebook does not enable TensorFlow deterministic operations globally. Exact bitwise reproducibility across devices or TensorFlow versions is therefore not established.

---

## 8. Evaluation Protocol and Metrics

### 8.1 Validation procedure

The validation dataset uses the held-out COCO and WikiArt streams with center-crop preprocessing. `run_validation()` evaluates 60 batches by default and averages the loss dictionary returned by `compute_all_losses`.

The notebook reports the following validation quantities:

| Logged quantity | Meaning | Interpretation |
|---|---|---|
| `total` | Weighted sum of all enabled training losses | Lower is better for the configured objective; not a perceptual quality score by itself |
| `content` | VGG19 `block4_conv1` feature MSE | Lower means closer deep content features |
| `style` | Sum of four layers' mean/std feature-statistic MSEs | Lower means closer selected style statistics |
| `identity` | Two identity-case L1 reconstruction terms | Lower means better identity reconstruction |
| `tv` | Horizontal + vertical mean absolute image differences | Lower means smoother local variation; excessively low values can also oversmooth |
| `cls` | Sparse softmax cross-entropy for style-folder classification | Lower means better auxiliary classification fit |
| `cls_acc` | Accuracy of the style-folder classifier | Higher means better prediction of folder-derived labels |

The `total` loss is the checkpoint-selection criterion: the lowest validation `total` observed during the current loop is saved as `stylenet_best.weights.h5`.

### 8.2 Identity diagnostic

The inference section includes an identity sanity check:

```python
idn = stylize(photo, photo)
identity_l1 = np.mean(np.abs(idn - photo))
```

It prints the mean absolute difference between the original photograph and `G(photo, photo)`. This is a single qualitative/diagnostic check, not a full test-set metric.

### 8.3 Metrics not implemented

The uploaded notebook does not compute PSNR, SSIM, LPIPS, FID, KID, IoU, Dice, or other standard benchmark metrics. These should not be inferred from the logged losses. There is also no quantitative comparison against a baseline model or a published method in the supplied artifact.

---

## 9. Experimental Results

### 9.1 Quantitative results available from the supplied artifact

The notebook source calculates and prints model parameter counts, training-step timing, validation losses, and identity L1. The parameter totals can also be derived from the layer dimensions: with the default style classifier enabled, StyleNet has `8,195,525 + 257 × N_style` trainable parameters, where `N_style` is the number of retained WikiArt style folders. The runtime value of `N_style` and the other printed measurements are absent from the uploaded file.

| Experiment / quantity | Result | Evidence status |
|---|---:|---|
| COCO image count | Not recorded | Runtime print exists; output absent |
| WikiArt image count / retained styles | Not recorded | Runtime print exists; output absent |
| Train / validation sample counts | Not recorded | Runtime print exists; output absent |
| Trainable parameter count (StyleNet) | `8,195,525 + 257 × N_style` | Derived from the configured layer dimensions; the runtime style count `N_style` is not recorded. VGG19 is frozen and excluded. |
| Content encoder parameters | `2,752,576` | Derived from configured layer dimensions |
| Style encoder parameters | `1,929,792 + 257 × N_style` | Derived; includes the folder classifier |
| Decoder parameters | `3,513,157` | Derived from configured layer dimensions |
| Raw float32 parameter payload estimate | `4 × (8,195,525 + 257 × N_style)` bytes | Analytical tensor-payload estimate only; actual checkpoint file size is not recorded |
| Checkpoint file size | Not recorded | Checkpoint is not part of the upload |
| Training throughput | Not recorded | Timing print exists; output absent |
| Best validation total | Not recorded | Training loop prints it; output absent |
| Validation content/style/identity losses | Not recorded | Validation code exists; output absent |
| Style classifier accuracy | Not recorded | Metric code exists; output absent |
| Identity L1 diagnostic | Not recorded | Inference code prints it; output absent |

### 9.2 Baselines and comparisons

No trained-versus-untrained numerical comparison, external baseline, ablation, or state-of-the-art comparison is recorded in the uploaded notebook. The code performs an initial untrained validation pass, but its results are not stored in the file.

### 9.3 Interpretation

The implementation defines a multi-term optimization objective and saves the checkpoint with the lowest validation objective. Without the actual history, generated outputs, and a consistent external evaluation protocol, it is not possible to conclude how well the model stylizes images, whether it preserves content, or how it compares with other methods.

For a research release, publish at least:

- the final `history.json`;
- a table of validation loss components at the selected checkpoint;
- the measured parameter count and checkpoint size;
- a held-out qualitative grid with content, style reference, generated output, and (where useful) identity output;
- inference timing with hardware, image resolution, batch size, and warmup procedure stated;
- baseline and ablation results if superiority or component contributions are claimed.

---

## 10. Qualitative Visualizations

The notebook contains code to generate several qualitative visualizations, but none of the resulting image files are embedded in the uploaded notebook. The following paths are **suggested README asset locations**, not files verified to exist in the supplied artifact.

### 10.1 Architecture

Add a rendered architecture figure here after exporting the architecture diagram:

```markdown
![StyleNet architecture](assets/architecture.png)
```

### 10.2 Content, style, and stylized output

The notebook's `save_sample_grid()` creates a three-row grid containing content images, style references, and generated outputs. A training-time example can be added as:

```markdown
![Content, style, and stylized output examples](assets/results.png)
```

### 10.3 Multiple reference styles

The inference demo selects one COCO validation photograph and several WikiArt style references, then renders one stylized output for each reference:

```markdown
![One content photograph stylized with multiple references](assets/multiple_styles.png)
```

### 10.4 Style interpolation

The notebook linearly interpolates the style bundle fields `z`, `mu`, and `sigma` between two style references using weights from 0 to 1:

```markdown
![Style interpolation](assets/style_interpolation.png)
```

### 10.5 Identity reconstruction

The identity demo compares the original photograph with `G(photo, photo)` and displays a scaled absolute-difference image:

```markdown
![Identity reconstruction](assets/identity_check.png)
```

### 10.6 Training curves

The training loop writes loss history to `history.json`. Curves can be plotted from that file and exported to:

```markdown
![Training and validation curves](assets/training_curves.png)
```

No claim is made that these asset files are already present.

---

## 11. Installation and Usage

### 11.1 Environment

The notebook is written for a Kaggle notebook environment and expects datasets to be mounted under `/kaggle/input`. It imports:

- TensorFlow and `tf.keras`;
- NumPy;
- Matplotlib;
- `tqdm`;
- Python standard-library modules (`os`, `sys`, `glob`, `random`, `time`, `json`, `math`, `hashlib`).

The first notebook cell also imports `pandas` and `kagglehub`, although they are not used by the shown model/training code. The notebook prints the TensorFlow and Keras versions at runtime, but the uploaded file does not record those version values. No pinned `requirements.txt` is supplied.

A basic local environment can be created with:

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install tensorflow numpy matplotlib tqdm pandas kagglehub
```

Package compatibility should be checked for the chosen Python, TensorFlow, and CUDA versions. The notebook itself does not specify tested version pins.

### 11.2 Prepare the Kaggle data sources

Attach the following datasets to the Kaggle notebook:

- [MS-COCO dataset configured by the notebook](https://www.kaggle.com/datasets/kaisenye/ms-coco)
- [WikiArt dataset configured by the notebook](https://www.kaggle.com/datasets/steubk/wikiart)

The source defines these paths:

```python
COCO_ROOT = "/kaggle/input/datasets/kaisenye/ms-coco/MS-COCO/train"
WIKIART_ROOT = "/kaggle/input/datasets/steubk/wikiart"
```

Change the paths if Kaggle mounts the datasets at different locations. The notebook includes a shallow directory scan and root autodetection helper, but the explicit non-empty paths take precedence in the supplied configuration.

### 11.3 Prepare the VGG19 weights

The VGG19 feature extractor requests ImageNet weights through Keras. If the download fails, the notebook searches `/kaggle/input` for a local file matching:

```text
vgg19_weights_tf_dim_ordering_tf_kernels_notop.h5
```

Attach compatible VGG19 no-top weights to the notebook environment when internet access is unavailable.

### 11.4 Load and run inference

The notebook defines the model in its architecture cells and builds it with a dummy forward pass. After executing the model-definition cells, load a compatible StyleNet checkpoint:

```python
# The model must first be instantiated and built by the notebook cells.
model.load_weights("/path/to/stylenet_best.weights.h5")

content = load_image("/path/to/content_photo.jpg")
style = load_image("/path/to/style_reference.jpg", max_side=IMG_SIZE * 2)

stylized = stylize(content, style)
plt.imshow(to_uint8(stylized))
plt.axis("off")
plt.show()
```

`stylize()` expects NumPy arrays with shape `H × W × 3` and values in `[0, 1]`. It resizes the style image to 256 × 256 internally, encodes the style, pads content to a multiple of 32, generates the output, crops the padding, and clips the result to `[0, 1]`.

**Important:** the uploaded notebook does not contain the checkpoint file. The inference cell expects the training loop to have created:

```text
/kaggle/working/ckpt/stylenet_best.weights.h5
```

or for the user to provide a compatible checkpoint at that location.

### 11.5 Encode and reuse a style

The style encoder can be called independently:

```python
style_bundle = encode_style_path("/path/to/style_reference.jpg")
output = stylize_with_bundle(content, style_bundle)
```

This is useful when applying the same reference style to multiple content images without re-encoding the style each time.

### 11.6 Blend two styles

The notebook blends style bundles by linearly interpolating `z`, `mu`, and `sigma`:

```python
style_a = encode_style_path("/path/to/style_a.jpg")
style_b = encode_style_path("/path/to/style_b.jpg")

mixed_style = blend_styles([style_a, style_b], [0.5, 0.5])
output = stylize_with_bundle(content, mixed_style)
```

The helper normalizes the supplied weights to sum to one. This is interpolation in the learned style representation, not pixel blending of the reference images.

### 11.7 Training

The supplied notebook is the training entry point. In Kaggle:

1. Attach COCO, WikiArt, the expected StyleNet checkpoint, and (if needed) local VGG19 weights.
2. Verify `COCO_ROOT` and `WIKIART_ROOT`.
3. Execute the notebook cells in order.
4. Inspect the printed split sizes and the initial sample batch.
5. Execute the training cells and monitor train/validation loss components.
6. Retrieve checkpoints and `history.json` from `/kaggle/working`.

The current source loads an external StyleNet checkpoint and sets `START_EPOCH=50`. For a from-scratch experiment, remove/bypass that weight-loading cell and set a deliberate start epoch and schedule. Do not describe the current default notebook run as training from random initialization.

### 11.8 Evaluation

Validation is performed inside the training notebook through `run_validation()`. The default is 60 validation batches. The notebook does not provide a separate command-line evaluation entry point or a held-out test set. A reusable standalone evaluation script would need to reconstruct the model, load the selected checkpoint, rebuild the exact data pipeline, and record the same loss components.

---

## 12. Checkpoints and Generated Artifacts

The notebook writes under `/kaggle/working`:

| Artifact | Purpose |
|---|---|
| `ckpt/stylenet_epochNN.weights.h5` | Per-epoch model weights |
| `ckpt/stylenet_best.weights.h5` | Weights with the lowest validation total observed during the current loop |
| `history.json` | Epoch-level learning rate, train losses, and validation losses |
| `samples/val_epochNNN.png` | Content/style/output validation grids |
| `demo_multi_style.png` | One content photograph rendered with multiple styles |
| `demo_interpolation.png` | Outputs along a two-style interpolation path |
| `style_bank.npz` | Style names and encoded `z`, `mu`, and `sigma` vectors |

These are paths defined by the notebook; the uploaded file does not contain the generated artifacts themselves.

The `export_style_bank()` helper samples one or more validation paintings per retained style and stores their style bundles in a compressed NumPy archive. Its default output is `/kaggle/working/style_bank.npz`.

---

## 13. Limitations and Future Work

### 13.1 Verified implementation limitations and caveats

- **No recorded experimental outputs:** the supplied notebook contains no execution outputs, so model quality and numeric results cannot be independently checked from this upload.
- **External initialization checkpoint:** the current notebook loads a checkpoint from a Kaggle input path that is not included in the uploaded project artifact.
- **No independent test split:** the code defines train and validation partitions only.
- **Potential split overlap:** the split is based on image basenames, and the WikiArt fallback can reuse a training image in validation when a style has no validation sample.
- **Folder-derived labels:** the auxiliary classifier learns the directory labels as supplied by the dataset layout. The notebook does not verify the semantic correctness of those labels.
- **Fixed training crop size:** training uses 256 × 256 crops, which limits the spatial context seen in each training sample.
- **Style-reference aspect ratio:** in `stylize()`, the style image is resized directly to 256 × 256. A non-square style image can therefore be geometrically distorted during inference.
- **Interpolation demo assumes two styles:** the demo indexes two entries in `style_paths`; it can fail when only one style folder is retained (for example, when the flat-layout fallback creates a single `all` category). The core single-style inference path does not require two categories.
- **Unconstrained RGB head:** the generator has no final sigmoid/tanh. Inference clips its output, but training losses operate on the raw output.
- **Clipping discrepancy in perceptual loss:** `y01` is computed but the VGG feature extractor is called with raw `y`, as detailed in [Section 5.8](#58-important-implementation-detail-to-verify).
- **No standard image-quality benchmark metrics:** the notebook logs objective terms and style-label accuracy, but does not compute PSNR, SSIM, LPIPS, FID, or KID.
- **No baseline or ablation results:** the source does not establish whether each architectural component improves results relative to a controlled alternative.
- **Kaggle-specific paths:** data, checkpoint, and output paths are hard-coded for the Kaggle filesystem.

### 13.2 Architectural trade-offs

- **Statistics-based style representation:** channel means and standard deviations are computationally direct and compatible with AdaIN, but they do not explicitly model every spatial arrangement or long-range structure in a painting.
- **VGG-based perceptual objective:** the frozen VGG19 extractor supplies stable pretrained feature representations, but its ImageNet features are not a dedicated measure of artistic fidelity.
- **Identity regularization:** identity loss helps constrain the generator, but its weight must balance faithful reconstruction against the strength of stylization.
- **Gated skips:** style-modulated gated skips provide access to spatial detail, while introducing additional trainable modulation and gate parameters.
- **No discriminator:** the implementation avoids adversarial training, but it also has no discriminator-based realism constraint.
- **Multi-pass training computation:** one training loss evaluation includes the main generated pair and two identity generations, as well as VGG features for generated, content, and style images. This adds computation beyond a single forward pass through the generator.

### 13.3 Proposed future work

The following are recommendations for future experiments, not features currently implemented:

1. **Strengthen split integrity.** Hash full relative paths or file contents, detect duplicate images, and guarantee disjoint train/validation/test partitions for every style.
2. **Make checkpoint provenance explicit.** Publish the initialization checkpoint, its training history, model configuration, and checksum. Add a tested from-scratch option.
3. **Resolve the VGG input range path.** Decide whether perceptual loss should use clipped output and make the implementation/comment consistent; then rerun experiments because this changes the objective.
4. **Preserve style-reference geometry.** Use aspect-preserving resize plus crop/pad for style inputs rather than unconditional square resizing.
5. **Add a reproducible benchmark.** Fix a test set and report loss components, inference time, memory use, checkpoint size, and visual comparisons.
6. **Run ablations.** Disable identity loss, classifier loss, and each skip connection independently; compare one-scale versus multi-scale style statistics and bottleneck-only versus multi-stage style modulation.
7. **Evaluate style interpolation systematically.** Measure whether interpolated bundles produce smooth perceptual transitions and whether the embedding behaves consistently across content images.
8. **Improve experiment packaging.** Move paths and hyperparameters into a configuration file, pin dependencies, add standalone train/evaluate/infer scripts, and save the resolved config with each checkpoint.
9. **Explore higher-resolution training.** Assess whether larger or multi-scale crops improve fine texture and global composition while tracking the additional memory cost.

---

## 14. Project Structure

The uploaded project snapshot contains one notebook. It does **not** include a Python package, configuration directory, `requirements.txt`, checkpoint, generated asset directory, or saved training history.

### 14.1 Verified uploaded structure

```text
project/
└── photo-style-generator.ipynb   # 15-cell notebook containing data, model,
                                  # loss, training, validation, and inference code
```

### 14.2 Runtime paths defined by the notebook

```text
/kaggle/working/
├── ckpt/
│   ├── stylenet_epochNN.weights.h5
│   └── stylenet_best.weights.h5
├── samples/
│   └── val_epochNNN.png
├── history.json
├── demo_multi_style.png
├── demo_interpolation.png
└── style_bank.npz
```

These paths are created by notebook code during execution; they are not present in the supplied upload.

### 14.3 Suggested repository organization

The following is a possible future refactor, **not the current repository layout**:

```text
project/
├── README.md
├── photo-style-generator.ipynb
├── configs/
│   └── default.yaml
├── stylenet/
│   ├── __init__.py
│   ├── layers.py              # IN, AdaIN, StyleMod, reflection conv, residual blocks
│   ├── encoders.py            # ContentEncoder and StyleEncoder
│   ├── decoder.py             # Decoder and SkipGate
│   ├── model.py               # StyleTransferNet
│   ├── losses.py              # VGG features and training objective
│   └── data.py                # COCO/WikiArt indexing and tf.data pipeline
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── infer.py
├── assets/                    # Figures and qualitative examples added by maintainers
├── checkpoints/               # Published model weights (not included currently)
└── requirements.txt
```

---

## 15. References and Acknowledgements

The notebook does not provide a formal bibliography or cite a third-party StyleNet implementation. The following references are relevant foundations for components explicitly present in the code; they should not be interpreted as evidence that the complete architecture is a reproduction of any one paper.

1. **Adaptive Instance Normalization (AdaIN)** — X. Huang and S. Belongie, *Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization*, ICCV 2017.  
   https://arxiv.org/abs/1703.06868
2. **Instance Normalization** — D. Ulyanov, A. Vedaldi, and V. Lempitsky, *Instance Normalization: The Missing Ingredient for Fast Stylization*, 2016.  
   https://arxiv.org/abs/1607.08022
3. **Very Deep Convolutional Networks / VGG** — K. Simonyan and A. Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition*, arXiv 2014 (ICLR 2015).  
   https://arxiv.org/abs/1409.1556
4. **Residual Learning** — K. He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.  
   https://arxiv.org/abs/1512.03385
5. **COCO Dataset** — T.-Y. Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014.  
   https://arxiv.org/abs/1405.0312
6. **TensorFlow Keras VGG19** — API reference for the frozen VGG19 feature extractor and its preprocessing convention.  
   https://www.tensorflow.org/api_docs/python/tf/keras/applications/VGG19
7. **MS-COCO Kaggle dataset configured in the notebook** —  
   https://www.kaggle.com/datasets/kaisenye/ms-coco
8. **WikiArt Kaggle dataset configured in the notebook** —  
   https://www.kaggle.com/datasets/steubk/wikiart

### Acknowledgements

The implementation uses the COCO and WikiArt datasets configured in the notebook and ImageNet-pretrained VGG19 weights exposed through TensorFlow Keras (or a compatible local VGG19 no-top weights file). Dataset and pretrained-weight terms of use should be reviewed before redistribution of data or checkpoints.

---

## Project Status

This README documents the implementation visible in `photo-style-generator.ipynb`. It is not a claim of benchmark performance or state-of-the-art quality. To complete a research-ready release, attach the actual checkpoint and training artifacts, record the runtime dataset counts and model parameter count, add representative qualitative outputs, and publish reproducible validation/test results.
