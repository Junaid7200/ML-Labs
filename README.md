# ML-Labs

Lab work from the 7th semester Machine Learning course of my BSCS degree (section A) at National Textile University. The labs move from data loading and classical ML through clustering, neural networks and Hugging Face transformers, and end with deployment-style projects: a Flask model-evaluation app, a local-document RAG app in Streamlit, and a FastAPI computer vision studio that runs five YOLO11 tasks.

## Highlight: YOLO Vision Studio (Lab 11 home task)

`Lab11/Lab11_HomeTask/yolo/` is a FastAPI app that wraps five YOLO11 tasks (detection, instance segmentation, classification, pose estimation, oriented bounding boxes) behind one upload interface.

- One endpoint, `POST /api/v1/infer`, with typed Pydantic responses and automatic docs at `/docs`
- Lazy per-task model loading, normalized predictions, annotated output images
- Downloadable result artifacts (image and raw JSON) with automatic expiry
- Dockerfile for container deployment and pytest tests for the API and services

See its own [README](Lab11/Lab11_HomeTask/yolo/README.md) for the API details.

## What is inside

### Lab notebooks

| Notebook | Topic |
| --- | --- |
| `1167-Lab1-BSCS_A_7.ipynb` | Loading data from CSV, Excel, JSON, dictionaries and URLs with Pandas. |
| `1167-Lab2-BSCS-A_7.ipynb` | Logistic and polynomial regression, train/test split. |
| `1167-Lab3-BSCS_A_7.ipynb` | Data preprocessing and feature selection. |
| `1167-Lab3-BSCS_A_7_ClassTask.ipynb` | Logistic regression from scratch and with scikit-learn, polynomial regression. |
| `1167-Lab4-BSCS-A_7_Activity.ipynb` | KNN, SVM, voting classifiers, credit card fraud detection with SMOTE. |
| `1167-Lab4-BSCS_A.ipynb` | Short notebook on class imbalance. |
| `1167-Lab5-BSCS_A_7_Activity.ipynb` | Clustering on the Mall Customers dataset. |
| `1167-Lab5-BSCS_A_7_ClassTask.ipynb` | Unsupervised workflow on the Mushrooms dataset. |
| `1167-Lab6-BSCS_A_7_ClassTask.ipynb` | Unsupervised analysis of the Wine dataset with scaling. |
| `1167-Lab8-9-BSCS_A_ClassTask.ipynb` | ANN on Iris with TensorFlow/Keras, comparing hidden-layer activations. |
| `fast_lab_1.ipynb` | Moons dataset experiments with augmentation and visualization. |
| `fast_lab_2.ipynb` | A deep neural network written in NumPy: forward pass, backpropagation, training loop. |
| `Lab10/` | Hugging Face pipelines: text classification, emotion detection, summarization, translation, image-to-text, GPT-2 text generation. |
| `Ensemble Report/` | Ensemble learning notebooks, HTML export and PDF reports. |

### App-style projects

| Folder | What it is |
| --- | --- |
| `Lab11/Lab11_HomeTask/yolo/` | YOLO Vision Studio (FastAPI), described above. |
| `Lab11/part1_flask/` | Flask app that trains Logistic Regression, KNN or SVM on Iris, Digits, Wine or an uploaded CSV, and reports accuracy, precision, recall and F1 with a chart. |
| `Lab11/part2_RAG_StreamLit/` | Streamlit RAG over an uploaded PDF: PyPDF2, LangChain text splitter, MiniLM embeddings, FAISS search, local GPT4All model for answers. |
| `Flask/` | Flask + SQLAlchemy to-do app with Jinja templates and SQLite. |

### Other files

- `ML_Lab*.pptx` and `Lab 08-09 - Instructions.pdf`: course slides and lab instructions.
- `Lab11/*.zip`: submitted lab bundles.
- `Playwright/PlaywrightNotes.ipynb`: browser automation notes, separate from the ML material.

## Tech

Python 3.12, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn, imbalanced-learn, Optuna, Keras Tuner, TensorFlow, PyTorch, Hugging Face Transformers, Diffusers, Ultralytics YOLO11, FastAPI, Flask, Flask-SQLAlchemy, Streamlit, LangChain, Sentence Transformers, FAISS, GPT4All, pytest, Docker, uv.

## How to run

```bash
uv sync
uv run jupyter notebook                                      # lab notebooks

uv run python Lab11/part1_flask/app.py                       # Flask ML evaluation app
uv run streamlit run Lab11/part2_RAG_StreamLit/RAG.py        # Streamlit RAG app
uv run python Flask/app.py                                   # Flask to-do app

cd Lab11/Lab11_HomeTask/yolo
uv run uvicorn app:create_app --factory --reload             # YOLO Vision Studio on port 8000
```

Notes:

- Some notebooks expect datasets in a local `Datasets/` folder, which is not committed.
- The RAG app loads the GPT4All model `q4_0-orca-mini-3b.gguf` from a local folder. Download it and update the `model_dir` path in `RAG.py` before running.
