# Applied Deep Learning Coursework WS26

## Second Submission

As the second part, I implemented the project as specified in exercise 1 (as seen below at 'First Submission'): I created a deep learning model trained on the fine art WikiArt dataset to classify artists.

In general, I developed multiple instances and tried to improve accuracy through various testing and fine-tuning:

- **B1 – DINOv3 Linear Baseline:** I use pretrained, frozen DINOv3 features to train a linear classifier for artist attribution as a baseline for our approach as described below.
- **B2 – Fine-tuned DINOv3:** I updated the pretrained DINOv3 model and its classifier using WikiArt paintings to have the model learn features specifically for distinguishing artists.
- **M1 – Supervised Contrastive Learning:** I extended the fine-tuning above with a contrastive loss (combining both losses) so paintings by the same artist should have more similar representations.
- **M2 – Palette-informed Contrastive Learning:** I updated the contrastive training so that paintings from different artists with similar color distributions are selected as negative examples during contrastive training.

In the following, I will establish the overall deliverables requested, including the specifications as error metric and target, actually achieved value and the amount of time spent. Judging from last evaluation, there seem to be more criteria than actually mentioned. I, thus, include a short reasoning report to explain my decision process of the actual development.

### Error Metric

I decided to use Top-1 classification accuracy as main error metric to compare to the state-of-the-art. Additionally, I report macro-F1 and top-5 accuracy following the related work as referenced below for comparability.

### Target of that error metric that I want to achieve

I developed a first baseline of the pure DINOv3 model with initial linear probing as baseline which results in **72.55% Top-1 accuracy**.

Secondary targets in the context of exercise "Beating the stars" are the accuracy scores of **ArtSleuth's 79.00%** and **Zhao's 93.50%** – they come with different approaches and training standards. For example, Zhao et al. decided to train and evaluate on the top 23 represented artists which naturally gives the authors an advantage.

### Achieved value of that metric

| Model | Top-1 Accuracy | Top-5 Accuracy | Macro-F1 |
|---|---:|---:|---:|
| B1 | 72.55% | 90.95% | 68.85% |
| B2 | 82.42% | 94.62% | 78.21% |
| **M1** | **82.93%** | **94.67%** | **78.69%** |
| M2 | 82.79% | 94.62% | 78.53% |

### Breakdown tasks and hours spent

| Task | Hours |
|---|---:|
| Reviewing related work and choosing a model to pick | 7 |
| Dataset retrieval, analysis and initial processing | 6 |
| Environment and GPU configuration | 10 |
| Implementation of baseline (B1) | 6 |
| Fine-tuning (B2) | 4 |
| Contrastive learning (M1) | 4 |
| Color palette sampling (M2) | 3 |
| Additional trials and tests such as sampling for various metadata combinations | 16 |
| Analysis of results (also to create meaningful figures and examples for final presentation) | 10 |
| Documentation | 2 |
| **Total** | **68** |

## Running Instructions

The project was developed using Python 3.11 and PyTorch on an NVIDIA Tesla T4 GPU on the TU Wien dataLAB space. In the current configuration, a CUDA-compatible GPU is required for training.

To run the code, clone the repository and install the dependencies from the project root:

```bash
python -m pip install -r requirements.txt
```

The code is split between training (see `pyfiles4training` folder) and analysis (see `analysis` folder).

Smoke tests and simple notebooks are available throughout the execution and analysis files.

**The trained model checkpoints are available under GitHub Releases.** Download and extract `trained_models.zip` into a new `artist_classification/checkpoints/` directory to reproduce the evaluation without retraining.

### Data retrieval

**First**, run `analysis/01_data_preprocessing.ipynb` in JupyterLab to download WikiArt and generate the dataset splits.

**Second**, run all files for model development as listed below. Parametrization was implemented for testing several options. The listed ones below are a result of the final configuration which, to the best of my knowledge, stated the best results so far:

```bash
python -u pyfiles4training/01_dinov3basline.py

python -u pyfiles4training/02_dinov3training.py

python -u pyfiles4training/03_dinov3contrastive.py --run-name m1_supcon --supcon-weight 0.05

python -u pyfiles4training/04_dinov3contrastive_with_color.py --run-name m3_palette_only --disable-genre-conditioning --supcon-weight 0.05
```

**Third**, run the analysis files located in the `analysis` folder in the given order of files.

The files generated are saved to:

- `data/processed/` – Dataset splits and features
- `checkpoints/` – Trained models
- `results/` – Metrics, predictions, and analyses

The folders will be generated. The data was not uploaded to Git as suggested due to size limitations.

AI Usage Statement for Submission 2:
Visual Studio internal AI was used for comment autocompletion and code correction only. The internal Github AI was used to suggest commit statements.  

# First Submission
## Task 1 - Reference at least two scientific papers that are related to your topic
[1] Zhao, Wentao, Jiang, Wei, Qiu, Xinguo, Big Transfer Learning for Fine Art Classification, Computational Intelligence and Neuroscience, 2022, 1764606, 19 pages, 2022. https://doi.org/10.1155/2022/1764606
[2] Liangyu Wei, Qianheng Li, Dandan Wang. Multitask Art Painting Categorization by Convolution and Transformer Hybrid Architecture. Knowl. Organ. 2026, 53(2), 48360. https://doi.org/10.31083/KO48360
[3] Fanelli, Nicola, Gennaro Vessio, and Giovanna Castellano. "ArtSeek: Deep artwork understanding via multimodal in-context reasoning and late interaction retrieval." arXiv preprint arXiv:2507.21917 (2025) https://arxiv.org/abs/2507.21917
[4] Melis, Federico, et al. "Harnessing Self-Supervised Features for Art Classification." arXiv preprint arXiv:2605.18974 (2026).

## Task 2 - topic of your choice
Classification of Artist of Fine Art 

## Task 3 - decision of which type of project you want to do 
Reaching for the stars 
Alternative: Bring your own method

## Task 4 - a written summary
### a. Short description of your project idea and the approach you intend to use
The overall idea of this project is to create a deep learning model for the classification of fine art. After initial research*, training a competitive vision model from scratch does not appear feasible. Given the description of the assignment, we hope that the development of a base model is sufficient for the coursework: DinoV3 appears to be an interesting candidate as a base model. Melis et al. (2026) [4] evaluated DINO-family and CLIP representations for artwork classification but focused on genre and style classification; artist classification is not reported. However, there is potential to pursue this direction, also given the effectiveness of DinoV3 in other tasks of similar complexity. We begin by deploying DinoV3 and the respective evaluation pipeline as initial proof-of-concept, given an DinoV3 embeddings and training a simple artist classification head. Given my research and the course information, multi-class classification could be a relevant fine-tuning using cross-entropy less assigning each painting to one of the known artists and building such optimization strategy. Both models should be compared to find initial improvements. The final model should include relevant characteristics of the data at hand. Edge cases with overlapping classification caused by artistic similarity might be the biggest issue leading to general loss of accuracy in painting classification. I plan to experiment with contrastive learning of HD embeddings of the given paintings to segregate paintings in the HD space and explore applying clustering techniques (Nearest Neighbor-classification) to most accurately specify artist clusters. The three-steps to the envisioned models in mind are:
- DINOv3 with frozen embeddings and a trained classification head
- Fine-tuned DINOv3 with cross-entropy loss
- Fine-tuned DINOv3 with supervised contrastive learning and optionally hard-negative sampling

 
Extending this project's scope, I plan to extend this work: I want to use the model to focus on integrating visual analytics into a supervised training process. If art historical expert could use their knowledge to identify dimensions missed by the model (such as background knowledge), it would lead to novel techniques combining Visual Analytics, symbolic and subsymbolic knowledge to a first use case of "Neurosymbolic VA". A convincing evaluation pipeline is required.  

### b. Description of the dataset you are about to use (or collect)
We need to use a large dataset to learn meaningful representations. The wikiart dataset (https://huggingface.co/datasets/huggan/wikiart) should be used to make the work comparable to related work. Interestingly, I did not find any work that evaluates their model on the complete wikiart dataset. In detail, the dataset is composed of 81,444 artworks, 129 artist classes (including Unknown Artist) and relevant target data plus genre and style information.

### c. A work-breakdown structure for the individual tasks with time estimates in hours for dataset collection; designing and building an appropriate network; training and fine-tuning that network; building an application to present the results; writing the final report; preparing the presentation of your work.
- data collection: 10 hours
- designing and building an appropriate network (networks): 30 hours
- training and fine-tuning that network: 40 hours
- building an applixation to present the results: 30 hours
- writing the final report: 10 hours
- preparing the presentation of the work: 6 hours


## Note to AI usage*
ChatGPT 6.1 Sol was used particularly and only for the initial literature search (see chat here for transparency: https://chatgpt.com/share/6ae084c1-2028-83ed-82dd-8cdf2a72dd24). Given those results, the literature search was extended by employing catalog search engines, Google Scholar, keyword search and snowballing.
Grammarly was used for proofreading only. 
