<!-- ═══════════════════════════════════════════════════════════════════════ -->
<!-- RESEARCH HIGHLIGHT GENERATION — NLP / TRANSFORMER ENGINEERING SHOWCASE -->
<!-- ═══════════════════════════════════════════════════════════════════════ -->

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=venom&height=250&text=RESEARCH%20HIGHLIGHT&fontSize=46&fontColor=00F3FF&stroke=00F3FF&strokeWidth=2&desc=SCIENTIFIC%20NLP%20%7C%20TRANSFORMERS%20%7C%20TEXT%20SUMMARIZATION&descAlignY=68&descSize=15&theme=matrix" width="100%" alt="Research Highlight Generation banner"/>

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=19&pause=900&color=00F3FF&center=true&vCenter=true&width=1000&lines=Scientific+Research+Highlight+Generation;Fine-Tuned+FLAN-T5-Small+%7C+SciTLDR-A;Transformer+Training+%7C+ROUGE+Evaluation+%7C+Statistical+Analysis;PDF+Extraction+%7C+Streamlit+%7C+Automated+Testing;An+End-to-End+NLP+Research+Engineering+Project" alt="Project typing animation"/>

<br>

[![Python](https://img.shields.io/badge/PYTHON-3.13-0E1128?style=for-the-badge&logo=python&logoColor=00F3FF)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PYTORCH-2.14-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HUGGING%20FACE-TRANSFORMERS-FFD21E?style=for-the-badge&logo=huggingface&logoColor=111111)](https://huggingface.co/docs/transformers/)
[![Streamlit](https://img.shields.io/badge/STREAMLIT-APP-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![PyMuPDF](https://img.shields.io/badge/PYMUPDF-PDF%20EXTRACTION-2C3E50?style=for-the-badge)](https://pymupdf.readthedocs.io/)
[![Pytest](https://img.shields.io/badge/PYTEST-26%2F26%20PASSED-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](https://pytest.org/)
[![Coverage](https://img.shields.io/badge/COVERAGE-99%25-00F3FF?style=for-the-badge)](#)
[![Status](https://img.shields.io/badge/PROJECT-ACADEMIC%20MINOR-00F3FF?style=for-the-badge)](#)

</div>

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/colored.png" width="100%" alt="section divider"/>

<div align="center">

## ⚡ PROJECT AT A GLANCE

| 3,229 | 618 | 5 | 4 | 26/26 |
|:---:|:---:|:---:|:---:|:---:|
| Dataset Examples | Test Papers | Training Epochs | Beam Width | Tests Passed |

</div>

> **An end-to-end NLP system that fine-tunes FLAN-T5-small on SciTLDR-A to generate concise highlights from scientific papers, evaluates improvements against the pretrained baseline, and exposes the trained model through a Streamlit application with PDF text extraction.**

### 🧰 TECH STACK

| Area | Technology |
|---|---|
| Language | Python 3.13 |
| Deep Learning | PyTorch |
| Transformer | Google FLAN-T5-small |
| Model Ecosystem | Hugging Face Transformers and Datasets |
| Dataset | SciTLDR-A |
| Evaluation | ROUGE-1, ROUGE-2, ROUGE-L |
| Statistical Analysis | Paired per-paper comparison and bootstrap confidence interval |
| User Interface | Streamlit |
| PDF Processing | PyMuPDF |
| Quality Assurance | pytest and pytest-cov |

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/colored.png" width="100%" alt="section divider"/>

## 📊 RESULTS DASHBOARD

All values below are from the documented evaluation on the **618-example SciTLDR-A test split**.

<div align="center">

| METRIC | BASELINE F1 | FINE-TUNED F1 | RELATIVE IMPROVEMENT |
|:---|---:|---:|---:|
| **ROUGE-1** | 0.3802 | **0.4380** | **+15.20%** |
| **ROUGE-2** | 0.1798 | **0.2277** | **+26.64%** |
| **ROUGE-L** | 0.3067 | **0.3699** | **+20.61%** |

</div>

### 🔬 Paired ROUGE-L Analysis

| Observation | Result |
|---|---:|
| Test examples improved | 386 (62.46%) |
| Test examples regressed | 161 (26.05%) |
| Unchanged examples | 71 (11.49%) |
| Mean paired improvement | +0.0632 |
| 95% bootstrap confidence interval | [0.0524, 0.0741] |
| Bootstrap iterations | 10,000 |

> ROUGE measures lexical overlap. These results do not independently establish factual correctness, semantic quality, or human preference.

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/colored.png" width="100%" alt="section divider"/>

## 🧬 END-TO-END PIPELINE

~~~text
              SCIENTIFIC PAPERS — SciTLDR-A
                           |
                           v
                 DATA VALIDATION
                           |
                           v
              PREPROCESSING + TOKENIZATION
                           |
                           v
                  FLAN-T5-SMALL
                           |
                           v
                 MODEL FINE-TUNING
                           |
                           v
              BASELINE + TEST INFERENCE
                           |
                           v
                ROUGE EVALUATION
                           |
                           v
              PAIRED STATISTICAL ANALYSIS
                           |
                           v
                 TRAINED PREDICTOR
                           |
                 +---------+---------+
                 |                   |
                 v                   v
          SCIENTIFIC TEXT         PDF UPLOAD
                 |                   |
                 +---------+---------+
                           |
                           v
                GENERATED HIGHLIGHT
                           |
                           v
                 STREAMLIT INTERFACE
~~~

### 📚 QUICK NAVIGATION

- [Project Overview](#-01-project-overview)
- [Model and Dataset](#-02-model-and-dataset)
- [Project Structure](#-03-project-structure)
- [Environment Setup](#-04-environment-setup)
- [Dataset Preparation](#-05-dataset-preparation)
- [Model Training](#-06-model-training)
- [Model Evaluation](#-07-model-evaluation)
- [Baseline Comparison](#-08-baseline-comparison)
- [Published SciTLDR Research Comparison](#-published-scitldr-research-comparison)
- [Statistical Analysis](#-09-statistical-analysis)
- [Streamlit Application](#-10-streamlit-application)
- [Automated Testing](#-11-automated-testing)
- [Limitations and Future Work](#-12-limitations-and-future-work)
- [Reproducibility](#-13-reproducibility)
- [Project Information](#-14-project-information)

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/colored.png" width="100%" alt="section divider"/>

## 🧠 01. PROJECT OVERVIEW

This project develops an automated research highlight generation system using a fine-tuned FLAN-T5-small transformer model.

The system accepts scientific paper text or a text-based PDF and generates a concise research highlight. The model is fine-tuned on the SciTLDR-A dataset and evaluated against the original pretrained FLAN-T5-small model.

### Main Features

- Scientific dataset preprocessing and validation.
- Transformer tokenization and dataset preparation.
- FLAN-T5-small fine-tuning.
- Baseline and fine-tuned model inference.
- ROUGE-based evaluation.
- Statistical comparison of model performance.
- PDF text extraction using PyMuPDF.
- Streamlit-based user interface.
- Automated unit and application tests.

## 🧬 02. MODEL AND DATASET

| Component | Details |
|---|---|
| Base model | google/flan-t5-small |
| Dataset | SciTLDR-A |
| Task | Scientific research highlight generation |
| Framework | PyTorch |
| Model library | Hugging Face Transformers |
| Application | Streamlit |
| PDF extraction | PyMuPDF |
| Evaluation | ROUGE-1, ROUGE-2, ROUGE-L |

### Dataset Distribution

| Split | Examples |
|---|---:|
| Training | 1,992 |
| Validation | 619 |
| Testing | 618 |
| Total | 3,229 |

Multiple reference highlights are preserved where available.

### Preprocessing

- Removes empty source sentences.
- Validates required dataset fields.
- Preserves paper identifiers and reference highlights.
- Uses the instruction prefix:

`Generate a concise research highlight: `

- Maximum source length: 512 tokens.
- Maximum target length: 96 tokens.
- Applies source and target truncation where required.
- Retains the title as metadata rather than model input.

## 📁 03. PROJECT STRUCTURE

```text
ResearchHighlightGeneration/
|-- app/
|   |-- streamlit_app.py
|-- configs/
|-- data/
|   |-- raw/
|   |-- processed/
|   |-- tokenized/
|-- docs/
|-- experiments/
|-- notebooks/
|-- outputs/
|   |-- flan_t5_small/
|       |-- checkpoints/
|       |-- evaluation/
|       |-- final_model/
|       |-- logs/
|-- src/
|   |-- __init__.py
|   |-- data/
|   |   |-- __init__.py
|   |   |-- analyze_token_lengths.py
|   |   |-- inspect_alignment_errors.py
|   |   |-- inspect_alignment_types.py
|   |   |-- inspect_dataset.py
|   |   |-- inspect_empty_entries.py
|   |   |-- preprocess_dataset.py
|   |   |-- tokenize_dataset.py
|   |   |-- validate_dataset.py
|   |   |-- validate_processed_dataset.py
|   |-- evaluation/
|   |   |-- __init__.py
|   |   |-- compare_models.py
|   |   |-- evaluate_baseline_rouge.py
|   |   |-- evaluate_rouge.py
|   |   |-- generate_baseline_predictions.py
|   |   |-- generate_predictions.py
|   |   |-- statistical_analysis.py
|   |-- inference/
|   |   |-- __init__.py
|   |   |-- pdf_extractor.py
|   |   |-- predictor.py
|   |-- models/
|   |   |-- __init__.py
|   |-- training/
|   |   |-- __init__.py
|   |   |-- callbacks.py
|   |   |-- diagnose_train_batch.py
|   |   |-- test_model_generation.py
|   |   |-- test_training_setup.py
|   |   |-- test_train_step.py
|   |   |-- train.py
|   |   |-- training_config.py
|   |-- utils/
|   |   |-- __init__.py
|-- tests/
|   |-- __init__.py
|   |-- test_pdf_extractor.py
|   |-- test_predictor.py
|   |-- test_streamlit_app.py
|-- requirements.txt
|-- requirements-dev.txt
|-- README.md
|-- .gitignore
```

## ⚙️ 04. ENVIRONMENT SETUP

### Requirements

- Python 3.13
- NVIDIA GPU with CUDA support for training
- Git
- Dependencies listed in `requirements.txt` and `requirements-dev.txt`

Development hardware:
- NVIDIA GeForce RTX 2050 Laptop GPU (4 GB VRAM)
- 8 GB system RAM

### Step 1: Create a virtual environment

```powershell
py -3.13 -m venv .venv
```

### Step 2: Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

### Step 4: Verify the environment

```powershell
python --version
python -m pip --version
```

The development requirements file installs the project dependencies along with pytest and pytest-cov for automated testing.

## 🗂️ 05. DATASET PREPARATION

The project uses the SciTLDR-A dataset. Place the following files in `data/raw/SciTLDR-A/`:

- `train.jsonl`
- `dev.jsonl`
- `test.jsonl`

The raw dataset is not included in this repository. Obtain it separately and follow its licensing conditions.

### Step 1: Preprocess the dataset

Validate the raw records and generate processed JSONL files under `data/processed/`.

```powershell
.\.venv\Scripts\python.exe -m src.data.preprocess_dataset
```

### Step 2: Validate the processed dataset

Validate the processed training, validation, and test splits.

```powershell
.\.venv\Scripts\python.exe -m src.data.validate_processed_dataset
```

### Step 3: Tokenize the dataset

Tokenize the processed splits using the FLAN-T5 tokenizer. Tokenized datasets are saved under `data/tokenized/`.

```powershell
.\.venv\Scripts\python.exe -m src.data.tokenize_dataset
```

The tokenization script does not overwrite existing tokenized splits. Inspect existing generated data before rerunning tokenization.
## 🚀 06. MODEL TRAINING

The project fine-tunes google/flan-t5-small for research highlight generation.

Training configuration:
- Epochs: 5
- Maximum source length: 512 tokens
- Maximum target length: 96 tokens
- Training batch size: 1
- Gradient accumulation steps: 8
- Learning rate: 5e-5
- Weight decay: 0.01
- Warmup ratio: 0.1
- Random seed: 42
- FP16: Disabled
- Activation checkpointing: Enabled

Start training:

```powershell
.\.venv\Scripts\python.exe -m src.training.train
```

## 📊 07. MODEL EVALUATION

The fine-tuned model is evaluated on the SciTLDR-A test split containing 618 papers. Predictions use deterministic beam search with 4 beams and a maximum of 96 new tokens.

### Step 1: Generate fine-tuned model predictions

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.generate_predictions
```

### Step 2: Calculate fine-tuned model ROUGE scores

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.evaluate_rouge
```

### Step 3: Generate baseline predictions

Generate predictions using the original pretrained `google/flan-t5-small` model.

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.generate_baseline_predictions
```

### Step 4: Calculate baseline ROUGE scores

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.evaluate_baseline_rouge
```

### Step 5: Compare both models

Match the baseline and fine-tuned predictions and ROUGE results by paper identifier.

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.compare_models
```

### Step 6: Perform statistical analysis

Run paired bootstrap analysis on the per-paper ROUGE-L F1 differences. The analysis uses 10,000 bootstrap iterations and random seed 42.

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.statistical_analysis
```

Both prediction-generation scripts refuse to overwrite existing prediction files. Inspect existing outputs before rerunning them.

### Fine-tuned Model Results

| Metric | Precision | Recall | F1 |
|---|---:|---:|---:|
| ROUGE-1 | 0.4488 | 0.4658 | 0.4380 |
| ROUGE-2 | 0.2356 | 0.2441 | 0.2277 |
| ROUGE-L | 0.3787 | 0.3945 | 0.3699 |

Scores use best-reference ROUGE, with independent best-reference selection for each metric.

Evaluation outputs are saved under `outputs/flan_t5_small/evaluation/`.
## 🔬 08. BASELINE COMPARISON

The fine-tuned model is compared against the original pretrained `google/flan-t5-small` model using the same 618 test examples and decoding configuration.

| Metric | Baseline F1 | Fine-tuned F1 | Absolute Improvement | Relative Improvement |
|---|---:|---:|---:|---:|
| ROUGE-1 | 0.3802 | 0.4380 | +0.0578 | +15.20% |
| ROUGE-2 | 0.1798 | 0.2277 | +0.0479 | +26.64% |
| ROUGE-L | 0.3067 | 0.3699 | +0.0632 | +20.61% |

Fine-tuning improved F1 scores across all three ROUGE metrics. These results measure lexical overlap and do not independently establish factual correctness or human preference.

Baseline predictions and comparison results are stored under `outputs/flan_t5_small/evaluation/`.


### 📚 Published SciTLDR Research Comparison

We also place our abstract-based FLAN-T5-small results in the context of the original SciTLDR research by Cachola et al. (2020).

| Model / system | Input | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---:|---:|---:|
| BART (Cachola et al., 2020) | Abstract | 43.3 | 20.8 | 35.0 |
| CATTS (Cachola et al., 2020) | Abstract | 43.8 | 20.9 | 35.5 |
| CATTS (Cachola et al., 2020) | Abstract + Introduction + Conclusion | 44.9 | 22.6 | 37.3 |
| **Our fine-tuned FLAN-T5-small** | **Abstract** | **43.80** | **22.77** | **36.99** |

*Scores are ROUGE F1 percentages. Our evaluation selects the highest-F1 reference separately for each metric and macro-averages across 618 test papers. The original paper reports maximum ROUGE over multiple references on its SciTLDR test setup. The reference pools and experimental details are not guaranteed to be identical; the CATTS abstract + introduction + conclusion row also uses more input context than our abstract-only system. Therefore, this is literature context rather than a controlled head-to-head comparison.*

**Primary reference:** [Cachola et al. (2020), “TLDR: Extreme Summarization of Scientific Documents”](https://aclanthology.org/2020.findings-emnlp.428/). The detailed methodology and comparison notes are available in [docs/published_scitldr_comparison.md](docs/published_scitldr_comparison.md).

## 📐 09. STATISTICAL ANALYSIS

A paired per-paper comparison was performed across all 618 test examples using ROUGE-L F1 scores.

| Result | Value |
|---|---:|
| Improved examples | 386 (62.46%) |
| Regressed examples | 161 (26.05%) |
| Unchanged examples | 71 (11.49%) |
| Mean ROUGE-L improvement | 0.0632 |
| Median ROUGE-L improvement | 0.0251 |
| Paired bootstrap iterations | 10,000 |
| Random seed | 42 |
| 95% bootstrap confidence interval | [0.0524, 0.0741] |

The confidence interval excludes zero, indicating a positive average ROUGE-L improvement on this test set. This does not establish factual correctness or human evaluation quality.

Statistical analysis outputs are saved under `outputs/flan_t5_small/evaluation/`.

## 🖥️ 10. STREAMLIT APPLICATION

The project includes an interactive Streamlit application for generating research highlights from pasted scientific text or uploaded PDF documents.

### Features
- Generate highlights from pasted research text.
- Upload PDF documents and extract selectable text.
- Display extracted text and token counts.
- Warn when input exceeds the 512-token model limit.
- Download generated highlights as text files.
- Validate empty input and handle extraction or generation errors.

PDF upload size limit: 20 MB. OCR is not currently supported; PDFs must contain selectable text.

### Launch the application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```
Open http://localhost:8501 in your browser.

The trained model must be available in `outputs/flan_t5_small/final_model/` before launching the application.

## 🧪 11. AUTOMATED TESTING

The project includes automated unit and application tests using pytest. The test suite covers PDF extraction, prediction logic, model initialization, input validation, and Streamlit application behavior.

Run the complete test suite with coverage:

```powershell
.\.venv\Scripts\python.exe -m pytest .\tests -v --cov=src.inference --cov=app --cov-report=term-missing --cov-report=html
```

### Test Results
- Total tests passed: 26
- Overall statement coverage: 99%
- Streamlit application coverage: 100%
- Prediction module coverage: 100%
- PDF extraction module coverage: 95%

An HTML coverage report is generated in the `htmlcov/` directory.

## ⚠️ 12. LIMITATIONS AND FUTURE WORK

### Current Limitations
- The model uses a maximum source length of 512 tokens, so longer papers or abstracts may be truncated.
- Generated highlights are limited to 96 new tokens.
- PDF extraction supports selectable text only; OCR is not implemented.
- ROUGE measures lexical overlap and does not independently measure factual correctness, semantic quality, or human preference.
- The project uses the compact FLAN-T5-small model, which may not capture every technical detail in complex scientific papers.
- GPU acceleration is required by the current training configuration.

### Future Work
- Explore long-context transformer models to process longer scientific documents.
- Integrate OCR for scanned PDF documents.
- Evaluate factual consistency and semantic quality using additional metrics and human assessment.
- Expand evaluation to additional scientific summarization datasets.
- Investigate techniques to reduce information loss and improve performance on difficult examples.

## 🔁 13. REPRODUCIBILITY

For reproducible experiments, the project uses a fixed random seed of 42 and a documented training configuration.

To reproduce the workflow:
1. Set up the Python environment using requirements.txt.
2. Obtain the SciTLDR-A dataset and place its train.jsonl, dev.jsonl, and test.jsonl files in data/raw/SciTLDR-A/.
3. Run the preprocessing, tokenization, and processed-dataset validation scripts.
4. Train the model using the documented training command.
5. Generate test predictions and calculate ROUGE metrics.
6. Run the baseline comparison and statistical analysis scripts.

To resume training from the selected saved checkpoint:

```powershell
.\.venv\Scripts\python.exe -m src.training.train --resume-from-checkpoint "outputs\flan_t5_small\checkpoints\checkpoint-996"
```
The trained model weights and checkpoints are large generated artifacts and are not included in the source repository. They must be generated through training or supplied separately.

## 👨‍💻 14. PROJECT INFORMATION

**Project Title:** Research Highlight Generation from Scientific Papers Using Transformer-Based Text Summarization

**Model:** google/flan-t5-small

**Dataset:** SciTLDR-A

**Frameworks and Libraries:** Python, PyTorch, Hugging Face Transformers, Hugging Face Datasets, Streamlit, PyMuPDF, and pytest.

This project was developed as an academic minor project.

<img src="https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/colored.png" width="100%" alt="section divider"/>

## 👨‍🚀 AUTHOR

<div align="center">

**Korra Praveen**  
B.Tech Computer Science and Engineering (AI & Data Science) — IIIT Ranchi

[![GitHub](https://img.shields.io/badge/GitHub-Praveen703639-181717?style=for-the-badge&logo=github)](https://github.com/Praveen703639)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Korra%20Praveen-0A66C2?style=for-the-badge&logo=linkedin)](https://linkedin.com/in/korra-praveen)

**Built with Python • PyTorch • Hugging Face • FLAN-T5 • Streamlit**

⭐ If you find this project useful, consider starring the repository.

</div>
