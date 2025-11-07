import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import language_tool_python
import spacy
import lightgbm as lgb
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import math

# ========== PATHS ==========
BASE_DIR = Path(__file__).resolve().parent
TRAIN_TRANSCRIPTS = BASE_DIR / "train_transcripts.csv"
TEST_TRANSCRIPTS = BASE_DIR / "test_transcripts.csv"
CSV_DIR = BASE_DIR / "dataset" / "csvs"

train_df = pd.read_csv(CSV_DIR / "train.csv")
test_df = pd.read_csv(CSV_DIR / "test.csv")
train_texts = pd.read_csv(TRAIN_TRANSCRIPTS)
test_texts = pd.read_csv(TEST_TRANSCRIPTS)

# Merge transcripts with CSVs
train = train_df.merge(train_texts, on="filename", how="left")
test = test_df.merge(test_texts, on="filename", how="left")

print("✅ Train merged:", train.shape)
print("✅ Test merged:", test.shape)

# ========== LOAD NLP MODELS ==========
print("🔤 Loading LanguageTool and SpaCy...")
tool = language_tool_python.LanguageTool('en-US')
nlp = spacy.load("en_core_web_sm")

# ========== FEATURE EXTRACTION ==========
def extract_features(text):
    if pd.isna(text) or len(text.strip()) == 0:
        return {"word_count":0, "sent_count":0, "errors":0, "error_rate":0, 
                "avg_sent_len":0, "unique_ratio":0, "filler_count":0}
    # Clean text
    text = text.strip()
    doc = nlp(text)
    
    # Basic counts
    words = [token.text for token in doc if token.is_alpha]
    sents = list(doc.sents)
    word_count = len(words)
    sent_count = max(1, len(sents))
    avg_sent_len = word_count / sent_count
    
    # Grammar check
    try:
        matches = tool.check(text)
        errors = len(matches)
    except:
        errors = 0

    # Filler words
    filler_words = ["um", "uh", "erm", "hmm", "mm"]
    filler_count = sum(text.lower().count(w) for w in filler_words)
    
    # Unique ratio
    unique_ratio = len(set(words)) / word_count if word_count > 0 else 0
    
    # Error rate
    error_rate = errors / word_count if word_count > 0 else 0
    
    return {
        "word_count": word_count,
        "sent_count": sent_count,
        "errors": errors,
        "error_rate": error_rate,
        "avg_sent_len": avg_sent_len,
        "unique_ratio": unique_ratio,
        "filler_count": filler_count
    }

# Extract features
features = [extract_features(t) for t in tqdm(train["transcript"], desc="Extracting train features")]
train_features = pd.DataFrame(features)
train = pd.concat([train, train_features], axis=1)

test_features = [extract_features(t) for t in tqdm(test["transcript"], desc="Extracting test features")]
test_features = pd.DataFrame(test_features)
test = pd.concat([test, test_features], axis=1)

print("✅ Features extracted!")

# ========== SAVE FOR REUSE ==========
train.to_csv("train_features.csv", index=False)
test.to_csv("test_features.csv", index=False)

# ========== TRAIN MODEL ==========
X = train[["word_count", "sent_count", "errors", "error_rate", "avg_sent_len", "unique_ratio", "filler_count"]]
y = train["label"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(X))
rmse_scores = []

for fold, (tr_idx, val_idx) in enumerate(kf.split(X_scaled)):
    X_tr, X_val = X_scaled[tr_idx], X_scaled[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
    
    train_data = lgb.Dataset(X_tr, label=y_tr)
    val_data = lgb.Dataset(X_val, label=y_val)
    
    params = {
        "objective":"regression",
        "metric":"rmse",
        "learning_rate":0.05,
        "num_leaves":31,
        "verbosity":-1
    }
    
    model = lgb.train(
    params,
    train_data,
    valid_sets=[train_data, val_data],
    num_boost_round=500
    )


    
    preds = model.predict(X_val)
    oof_preds[val_idx] = preds
    rmse = math.sqrt(mean_squared_error(y_val, preds))
    rmse_scores.append(rmse)
    print(f"Fold {fold+1} RMSE: {rmse:.4f}")

rmse_final = math.sqrt(mean_squared_error(y, oof_preds))
print(f"\n✅ Overall Train RMSE: {rmse_final:.4f}")
print("Fold RMSEs:", rmse_scores)

# ========== PREDICT TEST ==========
X_test = test[["word_count", "sent_count", "errors", "error_rate", "avg_sent_len", "unique_ratio", "filler_count"]]
X_test_scaled = scaler.transform(X_test)

model_final = lgb.train(params, lgb.Dataset(X_scaled, label=y), num_boost_round=200)
test_preds = model_final.predict(X_test_scaled)
test_preds = np.clip(test_preds, 0, 5)

# ========== SAVE SUBMISSION ==========
submission = pd.DataFrame({"filename": test["filename"], "label": test_preds})
submission.to_csv("submission.csv", index=False)
print("\n📁 Saved: submission.csv")

# ========== VISUALIZATIONS ==========
plt.figure(figsize=(6,4))
plt.hist(oof_preds, bins=20, alpha=0.7, label='Predicted')
plt.hist(y, bins=20, alpha=0.7, label='Actual')
plt.legend()
plt.title("Prediction vs Actual Distribution")
plt.show()

plt.scatter(y, oof_preds, alpha=0.6)
plt.xlabel("Actual Label")
plt.ylabel("Predicted Label")
plt.title("Actual vs Predicted Scores")
plt.show()
