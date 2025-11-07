import os
from pathlib import Path
import pandas as pd
import whisper
from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
TRAIN_AUDIO_DIR = DATA_DIR / "audios" / "train"
TEST_AUDIO_DIR = DATA_DIR / "audios" / "test"
CSV_DIR = DATA_DIR / "csvs"

train_df = pd.read_csv(CSV_DIR / "train.csv")
test_df = pd.read_csv(CSV_DIR / "test.csv")


def find_audio_file(filename, folder):
    base_name = Path(filename).stem
    for ext in [".wav", ".mp3", ".m4a", ".ogg"]:
        file_path = folder / f"{base_name}{ext}"
        if file_path.exists():
            return file_path
    return None


print(" Loading Whisper model (base)...")
model = whisper.load_model("base")
print(" Whisper model loaded.\n")


def transcribe_all(df, folder, output_csv):
    results = []
    if os.path.exists(output_csv):
        print(f"⚡ Resuming from cached file: {output_csv}")
        existing = pd.read_csv(output_csv)
        done = set(existing.filename)
    else:
        existing = pd.DataFrame(columns=["filename", "transcript"])
        done = set()

    for fn in tqdm(df["filename"], total=len(df)):
        if fn in done:
            continue
        file_path = find_audio_file(fn, folder)
        if not file_path:
            print("Skipped missing:", fn)
            continue
        try:
            result = model.transcribe(str(file_path))
            text = result["text"].strip()
        except Exception as e:
            print("Error:", fn, e)
            text = ""
        results.append({"filename": fn, "transcript": text})
        if len(results) % 10 == 0: 
            pd.DataFrame(results).to_csv(output_csv, mode="a", header=not os.path.exists(output_csv), index=False)
            results = []

    if results:
        pd.DataFrame(results).to_csv(output_csv, mode="a", header=not os.path.exists(output_csv), index=False)
    print(" All transcripts saved to", output_csv)


transcribe_all(train_df, TRAIN_AUDIO_DIR, "train_transcripts.csv")
transcribe_all(test_df, TEST_AUDIO_DIR, "test_transcripts.csv")
