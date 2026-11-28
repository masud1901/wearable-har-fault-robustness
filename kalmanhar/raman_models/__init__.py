"""Published Raman classifiers, copied unchanged for the R10 robustness comparison (docs/predictions_raman.md).

Sources, both under the MIT License (notices in LICENSE_* files of this folder):
  * deepcnn, sanet, ramannet, vit (Transformer), ramanformer, triplet_loss:
    Sineesh & Kamsali, "Benchmarking Deep Learning Models for Raman Spectroscopy Across Open-Source
    Datasets", arXiv:2601.16107; https://github.com/asineesh/Benchmark_Raman_DeepLearning
  * resnet: Ho et al., Nature Communications 10, 4927 (2019); https://github.com/csho33/bacteria-ID
Every model takes (batch, 1, 1024) spectra.
"""
from .deepcnn import DeepCNN
from .ramanformer import RamanFormer
from .ramannet import RamanNet
from .resnet import ResNet
from .sanet import ScaleAdaptiveNet
from .triplet_loss import TripletLoss
from .vit import ViT
