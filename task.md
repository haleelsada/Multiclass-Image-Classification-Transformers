# Multiclass Land-use Classification in Satellite Imagery using

# CNNs and Vision Transformers

```
Instructions:
```
- Deadline: 11:59PM, 10th April, 2026.
- Anti-Plagiarism Policy: Any form of plagiarism will result in an F-grade.
- Late submission policy: As per course policy.
- Cite your sources properly in the report.
- Use Python 3.9 and PyTorch for experiments.
- Submission: Via Moodle. This assignment is to be done individually.
- Dataset and Dataloader script: Download link

## Overview

In this assignment, we will explore the problem of multiclass land-use classification in
satellite imagery. The dataset consists of Sentinel-2 image chips along with their correspond-
ing land-cover annotations. These satellite missions provide multispectral Earth observation
imagery that is widely used for agricultural monitoring and to study land-use analysis in a
country. For our tasks, we will restrict our inputs to the RGB images only. Figure 1 shows ex-
ample RGB images belonging to each class in this dataset. In this assignment, we will explore
different types of image classification techniques that can applied for this task.
The assignment is divided into two main tasks. In Task 1, you will explore Convolutional
Neural Networks (CNNs) for multiclass classification. In Task 2, you will explore Vision
Transformer (ViT)-based approaches. In both tasks, the first subtask focuses on implementing
the basic model and training pipeline, while the second subtask explores additional architectural
considerations specific to that model. Through these tasks, you will gain practical experience
of applying modern deep learning methods to real world tasks such as multiclass classification
problems in satellite imagery.

## Task 1: Exploring Convolutional Neural Networks.

### 1.1. Kick-starting the Journey with ResNet

In this subtask, you will build a multiclass image classification pipeline using a ResNet-18[1]
model. You can use the model class available in torchvision(https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) and fine-tune it for our clas-
sification task. First, load the pretrained ResNet-18 model from torchvision. Since the


```
(a) AnnualCrop (b) Forest (c) Vegetation (d) Highway (e) Industrial
```
```
(f) Pasture (g) Crop fields (h) Residential (i) River (j) Sea/Lake
```
```
Figure 1: Example images from each class of the dataset.
```
pretrained model is originally designed for ImageNet-1K classification, you will need to modify
the final fully connected layer so that it outputs predictions for all classes in this dataset (i.e
10 classes). The final layer should therefore produce a tensor of logits corresponding to the
number of classes in the dataset. For training and evaluation, you should use the data loader
script (loaddata.py) provided with the dataset, which already handles loading the RGB im-
ages and their corresponding targets. Since this is a multiclass classification problem, use the
CrossEntropyLoss loss from torch. Train the model using the Adam optimizer with a learn-
ing rate of 1× 10 −^4. Use a batch size of 32 and train the model for 10 epochs. After training,
evaluate your model on the following metrics: macro F1-score, macro ROC-AUC and Accuracy.
These metrics can be computed using the functions available in sklearn. You can choose the
best model based on an early stopping criteria of choosing the epoch with the best AUC-ROC
score on the validation set and use this model to report the scores on the test set in the report.

- Ablation study: After the above experiment, replace the loss function with FocalLoss.
    You can tune the hyper-parameters as per your choice on the validation set and report
    the scores on the test set in the report.

### 1.2. Enhancing CNNs with Squeeze-and-Excitation Blocks

In this subtask, we will extend the previous model by incorporating Squeeze-and-Excitation
(SE) blocks into the network. SE blocks were introduced in the paper “Squeeze-and-Excitation
Networks” by Hu et al. [2]. The key idea behind SE blocks is to improve the representational
power of convolutional networks by explicitly modeling channel-wise dependencies. Instead
of treating all feature channels equally, SE blocks allow the network to dynamically reweight
channels based on their importance for a given input. An SE block consists of two main
operations. First, a squeeze operation aggregates spatial information using global average
pooling to produce a channel-wise descriptor. Second, an excitation operation passes this
descriptor through a small gating network that produces channel-wise weights. These weights
are then applied to the original feature map through channel-wise multiplication, allowing the
network to emphasize informative channels and suppress less useful ones.
In this task, you will augment the ResNet-18 architecture from the previous section by
inserting SE blocks after each residual stage. Specifically, after the outputs of each of the
layer1, layer2, layer3, and layer4 of the ResNet-18 backbone, an SE block should be applied
to recalibrate the feature maps. The SE blocks should be configured to match the number of


channels in each stage of the network. For ResNet-18, these correspond to channel sizes of
64, 128, 256, and 512 respectively. You will use the pretrained ResNet-18 implementation
from torchvision as the backbone and modify its forward pass to insert the SE blocks at the
appropriate locations. As before, the final fully connected layer should be replaced so that it
outputs logits corresponding to the number of classes in the dataset. Training should follow
the same setup as in the previous subtask. Use the provided data loader, train the model using
CrossEntropyLoss from torch, and optimize the network with the Adam optimizer using a
learning rate of 1× 10 −^4. Train the model for 10 epochs with a batch size of 32. After training,
evaluate your model on the following metrics: macro F1-score, macro ROC-AUC and Accuracy.
You can choose the best model based on the early stopping criteria of choosing the epoch with
the best AUC-ROC score on the validation set and use this model to report the scores on the
test set and compare the results with the baseline ResNet-18 model from the previous subtask.

- Ablation study: After the above experiment, replace the loss function with FocalLoss.
    You can tune the hyper-parameters as per your choice on the validation set and report
    the scores on the test set in the report.

## Task 2: Exploring Vision Transformers

### 2.1. Fine-tuning a Vision Transformer (DeiT-3)

In this subtask, we will explore transformer-based architectures for image classification. In par-
ticular, you will fine-tune a DeiT-3 Small model, which is a data-efficient Vision Transformer
proposed by Touvron et al.[3] You will use the pretrained DeiT-3 Small model available in
timm(https://huggingface.co/timm/deit3_small_patch16_384.fb_in1k). The model should be initialized with pretrained weights and fine-tuned on the land-
use classification dataset. Similar to standard ViT architectures, the model prepends a special
[CLS] token to the sequence of image patches. The final representation of this token is used as
the global representation of the image and is passed through a classification head to produce
class logits.
For this assignment, you should use the [CLS] token representation for multiclass classifica-
tion. Replace the final classification head so that it outputs logits corresponding to the number
of classes in the dataset. Training should follow the same setup as in Task 1. Use the provided
data loader for loading the dataset. Train the model using CrossEntropyLoss from torch, since
this is a multiclass classification problem. Optimize the model using the Adam optimizer from
torch with a learning rate of 1× 10 −^4. Train the model for 10 epochs with a batch size of 32.
After training, evaluate your model the following metrics: macro F1-score, macro ROC-AUC
and Accuracy. Use the same early stopping criteria as the previous Task. Compute metrics on
the test set and compare the results with the CNN-based models explored in Task 1.

- Ablation study: After the above experiment, replace the loss function with FocalLoss.
    You can tune the hyper-parameters as per your choice on the validation set and report
    the scores on the test set in the report.

### 2.2. Transformers without Normalization

In this subtask, we will explore a recent idea that challenges a long-standing design choice
in Transformer architectures. Most Vision Transformers rely on Layer Normalization layers
to stabilize training. However, the paper “Transformers without Normalization” by Zhu et
al. [4] from CVPR 2025 proposes that normalization layers can be replaced with a much simpler
operation called Dynamic Tanh (DyT). The key observation made in the paper is that the input-
output mapping produced by layer normalization often resembles an S-shaped function, similar
to the hyperbolic tangent activation. Based on this observation, the authors propose replacing
normalization layers with a simple element-wise transformation:


DyT (x) = tanh(αx)
where α is a learnable scaling parameter. This operation compresses extreme activation
values while preserving approximately linear behavior around the origin. Empirically, the au-
thors show that replacing normalization layers with this simple function allows Transformers to
match or even exceed the performance of their normalized counterparts across several tasks in
computer vision and language modeling [4].
In this task, you will modify the DeiT-3 Small model used in the previous subtask. Instead
of using the standard LayerNorm layers inside the Transformer blocks, you will replace them with
the Dynamic Tanh layer described above. You may refer to the publicly available implementation
released by the authors, which provides a reference implementation built on top of timm-based
Vision Transformer architectures as shown here.
All other aspects of training should remain the same as in the previous subtask. Use the
pretrained DeiT-3 Small model from timm, fine-tune it using the provided data loader, and
train using CrossEntropyLoss from torch. Optimize the model using the Adam optimizer with
a learning rate of 1× 10 −^4 , a batch size of 32, and train for 10 epochs. Apart from these default
hyper-parameters, you are free to explore the best set of hyperparamters for this task, tuned
on the validation set. Finally, evaluate your model on the following metrics: macro F1-score,
macro ROC-AUC and Accuracy. These metrics can be computed using the functions available in
sklearn. Compare the results with the standard Vision Transformer model from the previous
subtask.

- Ablation study: After the above experiment, replace the loss function with FocalLoss.
    You can tune the hyper-parameters as per your choice on the validation set and report
    the scores on the test set in the report.

### 3. Bonus Tasks

```
3.1. Compute the Grad-CAM visualizations using the models trained in Task 1.1 and Task
    1.2. Analyze in the report the regions that the models refer to in making their predictions
    for a sample image for each of the classes in the test set.
```
```
3.2 Compute attention maps for the model trained in Task 2.1. Analyze the regions for a
    sample image for each of the classes from the test set, where the model attends to while
    providing the final prediction.
```
## Submission Format and Instructions

1. Code submission. Submit separate training and testing scripts for each subtask. You
    can have your own utils files which will can imported in the respective training and testing
    scripts. If using .ipynb notebooks, please export them into .py files for submission. During
    the demo, you may use the .ipynb notebooks but the timestamps will be checked.
2. Environment. Submit a requirements.txt file for setting up the Python environment.
3. Documentation. Provide a README.md with clear instructions on how to run each script.
    Use command line arguments for all paths and hyperparameters; do not hard-code them.
    Include example commands for training and testing each task.
4. Model weights. If the trained weights exceed the ZIP file limit of 25MB, upload them
    to a file-sharing service and include the link in your report. Note: The timestamp of the
    uploaded weights must be strictly before the submission deadline.


5. Final submission. Submit a single ZIP file on Moodle named <EntryNumber>.zip, con-
    taining:
       - all training and testing scripts (.py files),
       - report.pdf,
       - requirements.txt,
       - README.md.

```
Do not include the datasets in your submission.
```
6. Note on metric computation from sklearn: While computing the Macro-AUC from
    sklearn set multiclass=’ovr’ and average=’macro’.

### Evaluation Rubrics

- Sub-task 1.1: 15 marks
    - Training ResNet-50 for the multiclass classification task.
- Sub-task 1.2: 25 marks
    - Training ResNet-50 with the SE-blocks for the multiclass classification task.
- Sub-task 2.1: 15 marks
    - Training DeiT-3-Small for the multiclass classification task.
- Sub-task 2.2: 25 marks
    - Training DeiT-3-Small with DyT for the multiclass classification task.
- Bonus task 3.1: 5 marks
    - Grad-CAM visualisation for models trained in Tasks 1.1 and 1.2 (No partial marking).
- Bonus task 3.2: 5 marks
    - Attention map visualisation for models trained in Task 2.1 (No partial marking).

```
Total marks: 80 + 10 (Bonus)
```
## References

[1] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for
image recognition. In Proceedings of the IEEE conference on computer vision and pattern
recognition, pages 770–778, 2016.

[2] Jie Hu, Li Shen, and Gang Sun. Squeeze-and-excitation networks. In Proceedings of the
IEEE conference on computer vision and pattern recognition, pages 7132–7141, 2018.

[3] Hugo Touvron, Matthieu Cord, and Herv ́e J ́egou. Deit iii: Revenge of the vit. In European
conference on computer vision, pages 516–533. Springer, 2022.

[4] Jiachen Zhu, Xinlei Chen, Kaiming He, Yann LeCun, and Zhuang Liu. Transformers with-
out normalization. In Proceedings of the IEEE/CVF Conference on Computer Vision and
Pattern Recognition (CVPR), 2025.



