\# Road Damage Detection: Fine-Tuned YOLOv8 vs Google Gemini



Final project for INFO-6147 Deep Learning with PyTorch, Fanshawe College.



Six YOLOv8 models (n/s/m, with and without 10 frozen layers) were fine-tuned on

RDD2022 and the best one was compared with Google Gemini.



\## Dataset (not included, about 10 GB)

RDD2022: https://www.kaggle.com/datasets/aliabdelmenam/rdd-2022



\## Setup

pip install -r requirements.txt

Set your key as the environment variable GEMINI\_API\_KEY (never commit it).

Paths in the notebook and dashboard are Windows paths; edit them for your machine.



\## Run

Run the notebook, then: streamlit run dashboard/app.py

