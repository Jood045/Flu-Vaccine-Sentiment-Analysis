# Flu Vaccine Sentiment Analysis

A data science course project (IT 362, King Saud University) that studies what people think about flu vaccines and classifies text as positive, neutral or negative.

**Live demo:** [jood-flu-sentiment.streamlit.app](https://jood-flu-sentiment.streamlit.app) (added after the course)

## Research question

What is the overall sentiment and thematic framing of flu vaccination across social media, regulatory reports and news media?

## Data

| Source | What it gives |
|---|---|
| YouTube Data API | Public comments about flu vaccines |
| GNews API | News articles |
| openFDA API | Adverse event reports |
| Zindi tweets (Kaggle) | Secondary dataset, used for comparison |

The models are trained on the labeled YouTube comments (3,781) and GNews articles (110).

## How the project works

| Phase | Work | Folder |
|---|---|---|
| 1 | Collect data through the APIs | `Phase 1/` |
| 2 | Clean the data, explore it and build TF-IDF features | `Phase 2/` |
| 3 | Train and compare models, write the final report | `Phase 3/` |

## Results

| Model | Accuracy | F1-score (weighted) |
|---|---|---|
| **SVM (Linear SVC)** | **72.3%** | **0.720** |
| Logistic Regression | 71.1% | 0.714 |
| Random Forest | 69.5% | 0.672 |

SVM was selected as the final model. Negative text is the easiest to detect; neutral and positive text are harder, and the data has much more negative text than the other two.

Full details are in the [project report](Phase%203/IT362_Project_Report.pdf).

## After the course

I added two things to my copy of the project, in `After-Course/`.

### Demo

Write a comment and see the predicted sentiment. It uses the same SVM settings as the course.

![Demo](docs/demo.png)

The model is about 72% accurate, so it makes mistakes, including on some clearly positive sentences.

### Error analysis

[`error_analysis.ipynb`](After-Course/error_analysis.ipynb) looks at where the model is wrong on the test set.

![Confusion matrix](docs/confusion_matrix.png)

- Positive comments are the hardest: about a third are predicted as negative.
- Comments of 6 to 15 words have the lowest accuracy, and long comments the highest.
- Negation words are not the main cause of errors.
- Some mistakes involve sarcasm or indirect opinions.

### Run it

```bash
cd After-Course
pip install -r requirements.txt
streamlit run app.py
```

## Team

Jood Alkhneen, Tala Alqahtani, Shatha bin mana, Rana Alsalman and Lama Almubarak.
Supervised by Dr. Lama Al-Sudais.

## My contribution

This was a team project.

- Reviewing the team's work
- Writing the project report
- After the course: the demo and the error analysis in `After-Course/`
