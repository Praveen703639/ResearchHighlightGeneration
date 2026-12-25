# Research Highlight Generation from Scientific Papers Using Transformer-Based Text Summarization

## 1. Project Overview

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

## 2. Model and Dataset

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

## 3. Project Structure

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

## 4. Environment Setup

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

## 5. Dataset Preparation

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
## 6. Model Training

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

## 7. Model Evaluation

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
## 8. Baseline Comparison

The fine-tuned model is compared against the original pretrained `google/flan-t5-small` model using the same 618 test examples and decoding configuration.

| Metric | Baseline F1 | Fine-tuned F1 | Absolute Improvement | Relative Improvement |
|---|---:|---:|---:|---:|
| ROUGE-1 | 0.3802 | 0.4380 | +0.0578 | +15.20% |
| ROUGE-2 | 0.1798 | 0.2277 | +0.0479 | +26.64% |
| ROUGE-L | 0.3067 | 0.3699 | +0.0632 | +20.61% |

Fine-tuning improved F1 scores across all three ROUGE metrics. These results measure lexical overlap and do not independently establish factual correctness or human preference.

Baseline predictions and comparison results are stored under `outputs/flan_t5_small/evaluation/`.

## 9. Statistical Analysis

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

## 10. Streamlit Web Application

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

## 11. Automated Testing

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

## 12. Limitations and Future Work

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

## 13. Reproducibility

For reproducible experiments, the project uses a fixed random seed of 42 and a documented training configuration.

To reproduce the workflow:
1. Set up the Python environment using requirements.txt.
2. Obtain the SciTLDR-A dataset and place its train.jsonl, dev.jsonl, and test.jsonl files in data/raw/SciTLDR-A/.
3. Run the preprocessing, tokenization, and processed-dataset validation scripts.
4. Train the model using the documented training command.
5. Generate test predictions and calculate ROUGE metrics.
6. Run the baseline comparison and statistical analysis scripts.

To resume training from the best saved checkpoint:

```powershell
.\.venv\Scripts\python.exe -m src.training.train --resume-from-checkpoint "outputs\flan_t5_small\checkpoints\checkpoint-996"
```
The trained model weights and checkpoints are large generated artifacts and are not included in the source repository. They must be generated through training or supplied separately.

## 14. Project Information

**Project Title:** Research Highlight Generation from Scientific Papers Using Transformer-Based Text Summarization

**Model:** google/flan-t5-small

**Dataset:** SciTLDR-A

**Frameworks and Libraries:** Python, PyTorch, Hugging Face Transformers, Hugging Face Datasets, Streamlit, PyMuPDF, and pytest.

This project was developed as an academic minor project.
