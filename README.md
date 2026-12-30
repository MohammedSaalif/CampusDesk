# CampusDesk

CampusDesk helps a coordinator route fictional student questions. Try “My code crashed. Can you help me troubleshoot it?” and choose **Analyze Ticket**. The desk shows the top category, suggested team, probability and words that influenced the result. A coordinator can confirm, change or hold a decision. No ticket is sent.

## Run the app

Open `public/index.html` directly or run `python3 -m http.server 8000 --directory public` from the repository root. The page contains the selected model, the scoring code, the interface and licensed DM Sans fonts. It requires no inference API. Only use fictional messages. History is kept in memory for the current tab and clears on refresh.

For the Streamlit version, use Python 3.12 and run these commands from the root.

```sh
python3 -m pip install -r ml/requirements.txt
python3 -m streamlit run ml/app.py
```

## Vercel

Import the repository root as a static project with the Other preset. The config selects `public` as the output directory. No build step, environment variables or Python server are required. Keep the training data and Python code outside the public directory.

## Training and evaluation

The course CSV is excluded from the public repository. The browser app and Streamlit demo use the embedded model and run without it. For retraining, place the original file at `ml/Student_Helpdesk_Tickets.csv`.

The original CSV supplies 160 train, 32 validation and 48 test tickets across Assessment, Attendance, Schedule and Technical. Training learns the vocabulary, TF-IDF statistics and classifier weights from the training partition. Wording rules were refined during development. Validation macro F1 selected the linear model. The GRU uses sequences of 40 tokens, 48-dimensional embeddings and 32 recurrent units.

| Model | Validation macro F1 | Test accuracy | Test macro F1 |
| --- | ---: | ---: | ---: |
| Word and character TF-IDF + Logistic Regression | 1.0000 | 45/48 | 0.9386 |
| Embedding + GRU | 0.9061 | 43/48 | 0.8966 |

The model misclassified two Attendance tickets and one Technical ticket as Schedule. The desk requests review for a score below 60%, missing word evidence or conflicting clause predictions. Scores are uncalibrated. Two of the three test errors scored above 60%.

To reproduce the training run in a separate working copy, use Python 3.12 on Linux x86-64. Training updates the model and metrics in `public/index.html`.

```sh
python3 -m pip install pandas==2.2.3 numpy==2.3.5 scipy==1.17.0 scikit-learn==1.8.0 tensorflow-cpu==2.22.1 keras==3.16.0
python3 ml/train.py
```

## Demo checks

Try all four examples, then the mixed query, which should prompt manual review. Clear the input and select Analyze Ticket to verify blank rejection. Open Model insights to explore the confusion matrix and simulate the score threshold.

Generative AI assisted with implementation, testing and documentation. This is a learning prototype.
