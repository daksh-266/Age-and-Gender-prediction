# Age and Gender Prediction from Face Images


## 🎯 Project Overview

The objective is to design, train, and evaluate a multi-task PyTorch deep learning model that predicts a person’s age (regression) and gender (binary classification) from a facial image.

The project involves building two distinct models to compare performance:

1. **A Custom CNN built from scratch.**
2. **A Fine-tuned pre-trained model (ResNet18).**

---

## 📊 Dataset Details

The dataset consists of 43,388 image files along with corresponding labels.

* **Inputs:** Face images (JPEG format) split into `train/` and `test/` directories.
* **Targets:** * `age`: A continuous numeric value (Regression).
* `gender`: A binary value, where `0` and `1` represent distinct genders (Classification).


* **Files Provided:**
* `train.csv`: Contains `id`, `full_path`, `age`, and `gender`.
* `test.csv`: Contains `id` and `full_path` for inference.
* `sample_submission.csv`: Template for outputting predictions.



---

## 🧠 Model Architectures

The project explores two distinct approaches to solve this multi-task learning problem.

### 1. Custom CNN from Scratch (`FaceModel`)

Built using **PyTorch Lightning** for modularity and scalability.

* **Backbone:** A simple Sequential Convolutional Neural Network.
* Conv2d (3→16) → ReLU → MaxPool2d
* Conv2d (16→32) → ReLU → MaxPool2d → Flatten


* **Input Size:** Images resized to 143x144 pixels. Converted to RGB if grayscale. Scaled to [0, 1].
* **Output Heads:** * `fc_age`: Linear layer outputting a single continuous value for age.
* `fc_gender`: Linear layer outputting a single logit for binary gender classification.


* **Loss Functions:** * Age: Root Mean Squared Error (RMSE).
* Gender: Binary Cross Entropy with Logits (`BCEWithLogitsLoss`).


* **Optimizer:** Adam Optimizer (learning rate = $1\text{e-3}$).

### 2. Fine-tuned Pre-trained Model (`AgeGenderModel`)

Built using standard PyTorch.

* **Backbone:** Pre-trained **ResNet18** (ImageNet weights).
* **Input Size:** Images resized to 224x224 pixels. Data augmentation included `RandomHorizontalFlip` and standard ImageNet normalization.
* **Output Heads:** The original fully connected layer of the ResNet was replaced with an `nn.Identity()` layer to extract features, branching into:
* `age_fc`: Linear layer (1 output feature).
* `gender_fc`: Linear layer (2 output features for CrossEntropy).


* **Loss Functions:**
* Age: Mean Squared Error (`MSELoss`).
* Gender: Cross Entropy Loss (`CrossEntropyLoss`).


* **Optimizer:** Adam Optimizer (learning rate = $1\text{e-4}$).

---

## 🛠 MLOps & Experiment Tracking

To maintain a rigorous and reproducible workflow, the following tracking mechanisms were implemented:

* **TrackIO:** Used for tracking experiment metrics (training/validation loss, RMSE, accuracy, F1 score). Logs were synced directly to a Hugging Face Space (`hugface24f/nppe-cnn-1`).
* *Project:* `nppe-cnn-1`
* *Runs:* `baseline_cnn_1`


* **Kagglehub:** Used for model artifact versioning and remote storage. The best models were uploaded directly to Kaggle's model registry to decouple the training process from the inference/submission process.
* *Scratch Model path:* `daksh006/cnn_1/pytorch/b64-h128`
* *Fine-tuned Model path:* `daksh006/cnn_1/pytorch/res-1`



---

## 🧾 Evaluation Metrics

The overall evaluation metric for the competition is the **Harmonic Mean** of the Age score and Gender score.

**Component Metrics:**

1. **Age Score:** Clamped and normalized RMSE.

$$\text{age\_score} = 1 - \frac{\min(\text{RMSE}(\text{age}), 30)}{30}$$


2. **Gender Score:** Macro F1 Score.

$$\text{gender\_score} = F1_{\text{macro}}$$



**Combined Final Score:**


$$\text{Final Score} = \frac{2 \times \text{age\_score} \times \text{gender\_score}}{\text{age\_score} + \text{gender\_score}}$$

---

## 📂 Notebook Structure & Usage

The core notebook (`nppe-1-dl-genai.ipynb`) is structured to handle the complete end-to-end pipeline:

1. **Setup & Imports:** Installs requirements (`trackio`, `gradio`, `plotly`) and configures Kaggle User Secrets for the Hugging Face API token.
2. **Data Loading:** Custom PyTorch `Dataset` classes (`ImgDataset` for the Lightning model, `AgeGenderDataset` for the standard PyTorch model) to handle loading, transformation, and train/test splits.
3. **Training Custom Model:** PyTorch Lightning implementation of the scratch CNN.
* Uses `ModelCheckpoint` to save the best model based on validation accuracy.
* Uploads the resulting artifact via `kagglehub`.


4. **Training Fine-Tuned Model:** Standard PyTorch training loop for the ResNet18 model.
* Logs metrics directly to TrackIO per epoch.
* Uploads the resulting `model.pth` artifact via `kagglehub`.


5. **Inference:** Contains decoupled inference code that loads the trained weights, iterates over the test DataLoader without calculating gradients (`torch.no_grad()`), and compiles the `submission.csv` file.

*Note: For the final Kaggle submission, training loops are meant to be commented out so the notebook only executes inference from the loaded Kagglehub models within the strict time constraints.*
