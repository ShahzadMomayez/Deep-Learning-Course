# Neural Networks and Deep Learning – Fall 1403

Solutions to the assignments of the **Neural Networks and Deep Learning** course, School of Electrical and Computer Engineering, University of Tehran (Fall 1403 / 2024).

There are six assignments and one optional assignment, covering MLPs, CNNs, segmentation, object detection, sequence models, Transformers, generative models, adversarial attacks, LLM fine-tuning and image captioning.

## Structure

Every assignment folder has the same layout:

```
CA1/
├── Project Description/   # assignment PDF (in Persian) and reference papers
└── Solution/              # Jupyter notebooks, with saved outputs
```

## Assignments

| Assignment | Topics | Description |
|---|---|---|
| [CA1](#ca1--multi-layer-perceptrons) | MLP, backpropagation, Madaline | [PDF](CA1/Project%20Description/NNDL_HW1.pdf) |
| [CA2](#ca2--convolutional-neural-networks) | CNN, transfer learning | [PDF](CA2/Project%20Description/NNDL_HW2.pdf) |
| [CA3](#ca3--segmentation-and-object-detection) | U-Net, Faster R-CNN, SSD300 | [PDF](CA3/Project%20Description/NNDL_HW3.pdf) |
| [CA4](#ca4--sequence-models) | LSTM, GRU, ParsBERT, ARIMA | [PDF](CA4/Project%20Description/NNDL_HW4.pdf) |
| [CA5](#ca5--transformers) | Transformer, ViT | [PDF](CA5/Project%20Description/NNDL_HW5.pdf) |
| [CA6](#ca6--generative-models-and-adversarial-attacks) | VAE, Tri-VAE, AdvGAN | [PDF](CA6/Project%20Description/NNDL_HW6.pdf) |
| [CA7 (optional)](#ca7-optional--llms-and-image-captioning) | LLM fine-tuning, image captioning | [PDF](CA7%28optional%29/Project%20Description/NNDL-HWe.pdf) |

### CA1 – Multi-Layer Perceptrons

| Notebook | Task |
|---|---|
| [Q1](CA1/Solution/Q1.ipynb) | Fashion-MNIST classification with MLPs, tuned with Optuna |
| [Q2](CA1/Solution/Q2.ipynb) | Two-layer network and backpropagation from scratch in NumPy, tested on red wine quality |
| [Q3](CA1/Solution/Q3.ipynb) | Madaline learning rules (MRI and MRII) on a 2D dataset |
| [Q4](CA1/Solution/Q4.ipynb) | House price regression with one and two hidden layers |

### CA2 – Convolutional Neural Networks

| Notebook | Task |
|---|---|
| [Q1](CA2/Solution/Q1.ipynb) | Benign / malignant skin lesion classification, comparing architectures and optimizers |
| [Q2](CA2/Solution/Q2.ipynb) | Bean leaf disease classification with EfficientNetB6, MobileNetV2 and NASNet |

### CA3 – Segmentation and Object Detection

| Notebook | Task |
|---|---|
| [Q1](CA3/Solution/Q1.ipynb) | Brain tumor segmentation in MRI with U-Net + VGG16 |
| [Q2_1](CA3/Solution/Q2_1.ipynb) | Traffic sign detection with Faster R-CNN (two-stage) |
| [Q2_2](CA3/Solution/Q2_2.ipynb) | Traffic sign detection with SSD300 (single-stage) |

### CA4 – Sequence Models

| Notebook | Task |
|---|---|
| [Q1](CA4/Solution/Q1.ipynb) | Persian spam detection with ParsBERT embeddings, comparing CNN, LSTM and CNN-LSTM |
| [Q2](CA4/Solution/Q2.ipynb) | Crude oil price forecasting with LSTM, Bi-LSTM, GRU, ARIMA and SARIMA |

### CA5 – Transformers

| Notebook | Task |
|---|---|
| [Q1](CA5/Solution/Q1.ipynb) | Wind power forecasting with MLP, RNN and Transformer, comparing Huber and MSE losses |
| [Q2](CA5/Solution/Q2.ipynb) | White blood cell classification with ViT and DenseNet121 |

### CA6 – Generative Models and Adversarial Attacks

| Notebook | Task |
|---|---|
| [Q1 – Part 1](CA6/Solution/Q1_Part1.ipynb) | Unsupervised brain tumor detection with a simple VAE |
| [Q1 – Part 2](CA6/Solution/Q1_Part2.ipynb) | Unsupervised brain tumor detection with Tri-VAE |
| [Q2](CA6/Solution/Q2.ipynb) | Adversarial attacks with FGSM and AdvGAN-style generators |

### CA7 (optional) – LLMs and Image Captioning

| Notebook | Task |
|---|---|
| [Q1 – Part 1](CA7%28optional%29/Solution/Q1_Part1.ipynb) | Prompt tuning of Llama-3.2-3B-Instruct for Persian conversation |
| [Q1 – Part 2](CA7%28optional%29/Solution/Q1_Part2.ipynb) | LoRA fine-tuning of the same model |
| [Q1 – Part 3](CA7%28optional%29/Solution/Q1_Part3.ipynb) | LoRA compared with fine-tuning only selected layers |
| [Q2 – CNN-RNN](CA7%28optional%29/Solution/Q2_Part2.ipynb) | Flickr8k captioning with EfficientNet-B0 + LSTM |
| [Q2 – CNN-RNN with attention](CA7%28optional%29/Solution/Q2_Par2.ipynb) | Flickr8k captioning with ResNet50 + attention LSTM |
| [Q2 – CNN-Transformer](CA7%28optional%29/Solution/Q2_Part3.ipynb) | Flickr8k captioning with EfficientNet-B0 + Transformer decoder |

## Running the notebooks

Most notebooks were written for Google Colab or Kaggle, and a GPU is recommended from CA2 onwards.

1. Install the common packages:

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn torch torchvision tensorflow tqdm jupyter
   ```

2. Install the extra packages for the notebook you want to run:

   | Notebook | Extra packages |
   |---|---|
   | CA1 Q1 | `optuna` |
   | CA2 Q1 | `opencv-python` |
   | CA2 Q2 | `kagglehub timm albumentations` |
   | CA3 Q1 | `kagglehub opencv-python` |
   | CA3 Q2 | `adjustText` |
   | CA4 Q1 | `transformers hazm` |
   | CA4 Q2 | `yfinance pmdarima statsmodels` |
   | CA6 Q1 | `nibabel opensimplex scikit-image torchmetrics` |
   | CA6 Q2 | `git+https://github.com/cleverhans-lab/cleverhans.git` |
   | CA7 Q1 | `transformers peft trl datasets unsloth` |
   | CA7 Q2 | `nltk rouge-score` |

   This list covers the main packages; a notebook may import a few others.

3. Get the data and update the paths. **Datasets are not included in this repository**, and paths such as `/content/...` or `/kaggle/input/...` need to be changed to match your setup.

CA7 Q1 uses Llama 3.2, which requires a Hugging Face account with access to the model.

## Datasets

| Assignment | Dataset | Source |
|---|---|---|
| CA1 Q1 | Fashion-MNIST | Downloaded by the notebook |
| CA1 Q2 – Q4 | `winequality-red.csv`, `Question3.csv`, `Question4.csv` | Place next to the notebooks |
| CA2 Q1 | Skin lesion images (benign / malignant) | Provide manually |
| CA2 Q2 | Bean leaf dataset | [Kaggle](https://www.kaggle.com/datasets/prakharrastogi534/bean-leaf-dataset) |
| CA3 Q1 | LGG MRI Segmentation | [Kaggle](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) |
| CA3 Q2 | GTSDB traffic signs (`FullIJCNN2013.zip`) | [ERDA archive](https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/FullIJCNN2013.zip) |
| CA4 Q1 | Persian emails (`emails.csv`) | Provide manually |
| CA4 Q2 | Crude oil prices (`CL=F`) | Downloaded with `yfinance` |
| CA5 Q1 | Wind turbine data (`J53_Data`) | Provide manually |
| CA5 Q2 | White blood cell images (`Q2_Data.zip`) | Provide manually |
| CA6 Q1 | IXI T2 slices and BraTS 2020 | Kaggle, added as notebook inputs |
| CA6 Q2 | CIFAR-10, MNIST | Downloaded by the notebook |
| CA7 Q1 | Persian SlimOrca | [Hugging Face](https://huggingface.co/datasets/miladmim/slim-orca-dedup-chat-50k-persian) |
| CA7 Q2 | Flickr8k | Downloaded by the notebook |

## Reference papers

- **CA2:** [Skin cancer diagnosis with an optimized CNN](CA2/Project%20Description/Skin%20Cancer.pdf) · [Bean leaf disease classification with fine-tuned CNNs](CA2/Project%20Description/Bean%20Leaf%20Disease.pdf)
- **CA3:** [UNet-VGG16 for brain tumor segmentation](CA3/Project%20Description/UNet-VGG16%20with%20transfer%20learning.pdf) · [Traffic sign detection](CA3/Project%20Description/Traffic%20sign%20detection%20based%20on%20classic%20visual%20recognition.pdf)
- **CA4:** [Hybrid CNN-LSTM for SMS spam detection](CA4/Project%20Description/Q1.pdf) · [Forecasting crude palm oil prices with GRU and LSTM](CA4/Project%20Description/Q2.pdf)
- **CA5:** [Offshore wind power prediction with Transformer and Huber loss](CA5/Project%20Description/Q1.pdf) · [White blood cell classification with CNN and ViT](CA5/Project%20Description/Q2.pdf)
- **CA6:** [Tri-VAE](CA6/Project%20Description/Wijanarko_Tri-VAE_Triplet_Variational_Autoencoder_for_Unsupervised_Anomaly_Detection_in_Brain_CVPRW_2024_paper.pdf)
- **CA7:** [Show and Tell](CA7%28optional%29/Project%20Description/1411.4555v2.pdf) · [Show, Attend and Tell](CA7%28optional%29/Project%20Description/1502.03044v3.pdf)
