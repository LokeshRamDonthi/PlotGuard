# 🛡️ PlotGuard: Multilingual Movie Spoiler Detection

**Live demo: [plotguard-lokesh.streamlit.app](https://plotguard-lokesh.streamlit.app/)**

PlotGuard reads a movie review or a video's captions and tells you whether it reveals the plot. For videos, it marks the exact moments that contain spoilers. It works in English, Hindi, Telugu and Tamil.

## Features
- **Review checker:** paste a review and get a spoiler score with a clear verdict.
- **Video scanner:** paste a YouTube link or upload a caption file (.srt, .vtt or .json), and see a timeline of spoiler moments you can click to jump to.
- **Four languages:** Hindi, Telugu and Tamil are translated to English with Google Gemini before checking.
- **Second opinion:** optionally ask Gemini to explain whether a review is a spoiler.
- **Four animated themes:** Spellbook, Doomsday, Cinema and Sci-fi.

## Results
Tested once, at the end, on **19,197 reviews from 120 movies the model never saw during training**:

| Model | Accuracy | Macro F1 | ROC-AUC |
|---|---|---|---|
| TF-IDF + Logistic Regression (baseline) | 73.6% | 67.4% | 0.753 |
| Fine-tuned RoBERTa | 79.1% | 72.4% | 0.812 |
| **RoBERTa + TF-IDF blend (used in the app)** | **79.9%** | **72.6%** | **0.815** |

About 74% of reviews are not spoilers, so a model that always says "no spoiler" would already score 73.9% accuracy. That's why macro F1 and ROC-AUC are the main measures here.

## How it works
1. **Data:** the IMDb Spoiler Dataset (573,913 reviews). Duplicates and reviews with conflicting labels were removed, leaving 573,260, and a 240,000-review sample was used.
2. **No leakage:** reviews were split by movie, so no movie appears in both training and testing.
3. **No shortcuts:** words like "spoiler" and "spoilers ahead" were removed, so the model has to learn from the plot details themselves.
4. **Model:** RoBERTa-base fine-tuned with class-weighted loss, since spoilers are the rarer class. Long reviews keep their beginning and end, where plot reveals often appear.
5. **Blend:** a logistic regression combines the RoBERTa and TF-IDF scores. It and the decision threshold were fitted on separate data, never on the test set.

## How the video scanner works
1. PlotGuard first tries to download the video's YouTube captions.
2. YouTube often blocks cloud servers, so if that fails, Google Gemini watches the public video and writes English captions with timestamps.
3. The captions are grouped into overlapping parts of about 80 words, and each part gets a spoiler score.
4. Parts above the spoiler threshold are marked in red on the timeline, with links to that moment in the video.

## Tech stack
Python, PyTorch, Hugging Face Transformers, scikit-learn, Streamlit, Google Gemini API, Kaggle (T4 GPU for training).

## Files
| File | Purpose |
|---|---|
| `streamlit_app.py` | The web app |
| `requirements.txt` | Libraries the app needs |
| `PlotGuard_1_Train.ipynb` | Training notebook (run on Kaggle with a GPU) |
| `PlotGuard_3_Upload_Model.ipynb` | Uploads the trained model to Hugging Face |

The trained model is stored on Hugging Face at [DLR2005/plotguard-model](https://huggingface.co/DLR2005/plotguard-model).

## Limits
- Trained on English reviews. Results for translated text and video captions haven't been measured yet.
- The labels mark whole reviews, not individual sentences, so flagged caption parts are approximate.
- When Gemini writes the captions, timestamps are approximate. Videos must be public, and about 30 minutes or shorter works best.
- The spoiler threshold was tuned on written reviews, so a few borderline caption parts may be flagged.

## Author
**Lokesh Ram**, B.Tech CSE (AI & ML), SRM Institute of Science and Technology
