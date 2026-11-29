# NLP-Based CV Job Skill Extraction and Matching

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LayanASO/CV-Job-Matching/blob/main/CV_Job_Matching.ipynb)

Group 7 · Natural Language Processing course project (Option 4, student-proposed) · Instructor: Dr. Hayat Alfaghum · First semester 2026–2027

| Member | ID | Role |
|---|---|---|
| Noor Murtada Alahmed | 2230005190 | Team leader: data acquisition, cleaning, duplicate checking, train/dev/test split |
| Sadeem Ayman Alturki | 2230002597 | TF-IDF + logistic regression and development-set tuning |
| Layan Abdulaziz Alomair | 2230003746 | JobBERT-v3 representations, classifier, evaluation and error analysis |

The notebook reads a CV and a job description and returns a fit category (**No Fit**, **Potential Fit** or **Good Fit**), plus the job's required skills that the CV shows (with the CV sentence as evidence) or lacks.

**Question:** Can pre-trained job-language representations improve CV job matching compared with traditional TF-IDF features?

## Results

Colab T4 run, on the same 358 test pairs from 4 job descriptions not seen in training:

| Method | Accuracy | Macro F1 |
|---|---|---|
| Always "No Fit" (majority baseline) | 0.385 | 0.186 |
| TF-IDF + logistic regression | 0.383 | 0.361 |
| **JobBERT-v3 + logistic regression** | **0.609** | **0.605** |

Of JobBERT-v3's 140 errors, 137 are one class away from the true label. For skill matching, JobBERT-based semantic matching performed about the same as exact alias matching: matched-skill F1 was 0.528 against 0.522 on 30 reviewed test pairs. The full analysis is in the report.

## How to run

**Google Colab (recommended).** Click the badge above, choose *Runtime > Change runtime type > T4 GPU*, then *Runtime > Run all*. A full run takes about 11 minutes. Nothing needs uploading:

- the dataset and the model download automatically, both pinned to fixed revisions;
- the review answers are embedded in the notebook (the cell after the Data section).

**Jupyter.** You need Python 3.12 or later. Run the notebook from this folder; the install cell pins `sentence-transformers==4.1.0`, `transformers==4.51.3`, `scikit-learn==1.6.1` and `pandas==2.2.3`. Without a GPU, the JobBERT-v3 section is much slower.

**Try it.** Replace `cv_example` and `job_example` in the *Try it* cell and run it. It uses the trained models without retraining, and empty input returns a message instead of an error.

## Repository contents

| Path | What it is |
|---|---|
| `CV_Job_Matching.ipynb` | The complete notebook (Setup, Data, Method 1, Method 2, Results, Try it, Sources), with outputs from the Colab run |
| `project_runs/fit_pilot.csv` | 24 pilot pairs: two reviewers' fit labels, the agreed label and the evidence |
| `project_runs/skill_dev.csv`, `skill_test.csv` | Reviewed skill references for 15 development and 30 test pairs |
| `project_runs/skill_lexicon.csv` | Skill names and their alternative wordings, built from training job descriptions only |
| `project_runs/decisions_resolved.csv` | How each of the 34 reviewer disagreements was settled, with reasons |

The notebook also writes its results to `project_runs/`: `results.json`, `data_audit.json`, `tfidf_dev.json`, `jobbert_dev.json`, `skill_dev.json`, the split and class counts, and the error cases.

## Data and model

- **Dataset:** [batuhanmtl/job_resume_fit](https://huggingface.co/datasets/batuhanmtl/job_resume_fit), revision `fd53648`. It contains 2,385 CV–job pairs covering 23 job descriptions. The labels are bands of the dataset's AI-generated `ai_match_score`: below 40 is No Fit, 40 to 70 is Potential Fit, and 70 or above is Good Fit. They are not independent human judgements.
- **Model:** [TechWolf/JobBERT-v3](https://huggingface.co/TechWolf/JobBERT-v3), revision `5af78bb`. The model is used frozen; only a logistic regression is trained on its vectors.
- **Split:** the data is split by job description, with duplicate and near-duplicate texts kept in the same split. This gives 1,667 training pairs (16 jobs), 355 development pairs (3 jobs) and 358 test pairs (4 jobs).

## Credits

This project uses the dataset and model above, together with scikit-learn, sentence-transformers, transformers, PyTorch, pandas, NumPy and SciPy.

Claude (Anthropic), an AI assistant, contributed in five ways; the team checked its decisions:

- fixed the notebook code;
- drafted the skill lexicon;
- acted as skill reviewer 1;
- settled reviewer disagreements using the written review rules;
- helped draft the report.
