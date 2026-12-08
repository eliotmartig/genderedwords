
# ============================================================
# Gendered words in song lyrics
# Local CSV -> Uni Bern GPUStack / Qwen -> aggregation
# Designed for VSCodium (normal Python script)
# ============================================================

import os
import re
import json
import getpass
from pathlib import Path

import requests
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from dotenv import load_dotenv


# ============================================================
# 1. CONFIGURATION
# ============================================================

# Load .env from the same directory as this script
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def get_config(name, default=None, secret=False):
    """Read configuration from .env or ask the user."""
    value = os.getenv(name)

    if value:
        return value

    if default is not None:
        return default

    if secret:
        return getpass.getpass(f"Enter {name}: ")

    return input(f"Enter {name}: ").strip()


GPUSTACK_BASE_URL = get_config(
    "GPUSTACK_BASE_URL",
    default="https://gpustack.unibe.ch/v1"
).rstrip("/")

GPUSTACK_API_KEY = get_config(
    "GPUSTACK_API_KEY",
    secret=True
)

QWEN_MODEL = get_config(
    "QWEN_MODEL",
    default="qwen3.8-27b"
)


# ============================================================
# 2. INPUT DATA
# ============================================================

# IMPORTANT:
# Check whether the folder is actually called "Gender_identity "
# (with a space at the end) or "Gender_identity".
#
# Change the path if necessary.

CSV_PATH = Path(
    "/Users/eliotmartig/Nextcloud/MACBOOK_LIAM_2026/"
    "DOCUMENTS_2026/unibe_DH/Gender_identity "
    "/archive_billboardtop100_1958-2022/all_songs_data_processed.csv"
)

# Reference dataset folder (Gaucher + Cryan).
# The path below preserves the trailing space in "Gender_identity "
# from the original path you supplied. Remove that space if the actual
# folder on your Mac is named "Gender_identity" without a trailing space.
GENDER_DATASET_DIR = Path(
    "/Users/eliotmartig/Nextcloud/MACBOOK_LIAM_2026/"
    "DOCUMENTS_2026/unibe_DH/Gender_identity "
    "/Dataset-for-Gendered-Language"
)

DATASET_FILES = [
    "Gaucher_dataset_set_1.csv",
    "Gaucher_dataset_set_2.csv",
    "Gaucher_dataset_set_3.csv",
    "Cryan_dataset_set_1.csv",
    "Cryan_dataset_set_2.csv",
    "Cryan_dataset_set_3.csv",
]

CSV_SEP = ","
CSV_ENCODING = "utf-8"

# Names of the columns in your CSV
COLUMNS = {
    "song": "Song Title",
    "artist": "Artist",
    "year": "Year",
    "lyrics": "Lyrics",
}

# Analysis settings
MAX_SONGS = 20       # None = analyse all songs
RANDOM_SEED = 42
MAX_LYRIC_CHARS = 8000


# ============================================================
# 3. OUTPUT AND CACHE
# ============================================================

from datetime import datetime
import time

# Unique timestamp for every run, including runs started in the same second
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

OUTPUT_DIR = BASE_DIR / f"results_reference_dataset_{RUN_TIMESTAMP}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

CACHE_DIR = BASE_DIR / f"cache_reference_dataset_{RUN_TIMESTAMP}"
CACHE_DIR.mkdir(parents=True, exist_ok=False)

GENDER_CACHE = CACHE_DIR / "gender_words.json"

SUMMARY_FILE = OUTPUT_DIR / "gendered_words_summary.csv"
TOP_WORDS_FILE = OUTPUT_DIR / "top_gendered_words.png"
YEAR_FILE = OUTPUT_DIR / "gendered_words_by_year.png"


# ============================================================
# 4. CONNECT TO GPUSTACK
# ============================================================

print("\nConnecting to Uni Bern GPUStack...")

if not GPUSTACK_API_KEY:
    raise SystemExit("Missing GPUSTACK_API_KEY.")

HEADERS = {
    "Authorization": f"Bearer {GPUSTACK_API_KEY}",
    "Content-Type": "application/json",
}

try:
    response = requests.get(
        f"{GPUSTACK_BASE_URL}/models",
        headers=HEADERS,
        timeout=30
    )
    response.raise_for_status()

    available_models = [
        model["id"]
        for model in response.json().get("data", [])
    ]

    print("GPUStack connection successful.")
    print("Available models:")

    for model in available_models:
        print(" -", model)

    if QWEN_MODEL not in available_models:
        raise SystemExit(
            f"\nModel '{QWEN_MODEL}' was not found.\n"
            "Change QWEN_MODEL in your .env file to one "
            "of the available model IDs printed above."
        )

except requests.RequestException as e:
    raise SystemExit(f"GPUStack connection failed: {e}")


# ============================================================
# 5. LOAD CSV
# ============================================================

print("\nLoading CSV...")

if not CSV_PATH.is_file():
    raise SystemExit(
        f"\nCSV file not found:\n{CSV_PATH}\n\n"
        "Check the path and folder names."
    )

raw = pd.read_csv(
    CSV_PATH,
    sep=CSV_SEP,
    encoding=CSV_ENCODING
)

print("CSV successfully loaded.")
print("Available columns:", list(raw.columns))


# Resolve column names, ignoring capitalization and whitespace
lookup = {
    str(c).lower().strip(): c
    for c in raw.columns
}


def resolve_column(key):
    name = COLUMNS.get(key)

    if name is None:
        return None

    column = lookup.get(name.lower().strip())

    if column is None and key in ("song", "lyrics"):
        raise SystemExit(
            f"Required column '{name}' not found.\n"
            f"Available columns: {list(raw.columns)}"
        )

    return column


col = {
    key: resolve_column(key)
    for key in ("song", "artist", "year", "lyrics")
}


# ============================================================
# 6. PREPARE SONG DATA
# ============================================================

songs = pd.DataFrame({
    "song": raw[col["song"]].fillna("").astype(str),

    "artist": (
        raw[col["artist"]].fillna("").astype(str)
        if col["artist"] is not None
        else ""
    ),

    "year": (
        pd.to_numeric(raw[col["year"]], errors="coerce")
        if col["year"] is not None
        else pd.Series(pd.NA, index=raw.index)
    ),

    "lyrics": raw[col["lyrics"]],
})


# Remove missing lyrics
songs = songs[
    songs["lyrics"].notna()
    & (songs["lyrics"].astype(str).str.strip() != "")
].copy()


# Remove duplicate songs
songs = songs.drop_duplicates(
    subset=["song", "artist"]
).reset_index(drop=True)


# Sample songs if requested
if MAX_SONGS is not None and len(songs) > MAX_SONGS:
    songs = songs.sample(
        n=MAX_SONGS,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)


# IMPORTANT:
# Generate a song_id for every song.
# The same ID is used throughout the analysis and aggregation.

songs["song_id"] = (
    songs["song"] + " || " + songs["artist"]
)

# Verify uniqueness
if songs["song_id"].duplicated().any():
    raise SystemExit("Error: duplicate song_id values detected.")


print(f"\n{len(songs)} songs selected for analysis.")

print(
    songs[["song_id", "song", "artist", "year"]].head()
)


# Dictionary: song_id -> lyrics
found = dict(
    zip(
        songs["song_id"],
        songs["lyrics"].astype(str)
    )
)


# ============================================================
# 7. LOAD GAUCHER + CRYAN REFERENCE DATASETS
# ============================================================

print("\\nLoading Gaucher and Cryan reference datasets...")

reference_frames = []

for filename in DATASET_FILES:
    file_path = GENDER_DATASET_DIR / filename

    if not file_path.is_file():
        print(f"WARNING: Reference file not found: {file_path}")
        continue

    try:
        reference_df = pd.read_csv(file_path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        reference_df = pd.read_csv(file_path, encoding="latin-1")

    reference_df.columns = reference_df.columns.astype(str).str.strip()

    required_reference_columns = [
        "Sentences", "Labels", "about_Male", "Masc_terms"
    ]
    missing = [
        column for column in required_reference_columns
        if column not in reference_df.columns
    ]
    if missing:
        raise SystemExit(
            f"Reference file {filename} is missing columns: {missing}"
        )

    reference_df["source_dataset"] = filename.split("_")[0]
    reference_frames.append(reference_df)

if not reference_frames:
    raise SystemExit(
        f"No reference CSV files were loaded. Check this folder:\\n"
        f"{GENDER_DATASET_DIR}"
    )

gender_dataset = pd.concat(reference_frames, ignore_index=True)

gender_dataset["Sentences"] = (
    gender_dataset["Sentences"].fillna("").astype(str).str.strip()
)
gender_dataset["Labels"] = (
    gender_dataset["Labels"].fillna("").astype(str).str.strip().str.lower()
)
gender_dataset["about_Male"] = pd.to_numeric(
    gender_dataset["about_Male"], errors="coerce"
)
gender_dataset["Masc_terms"] = pd.to_numeric(
    gender_dataset["Masc_terms"], errors="coerce"
)

gender_dataset = gender_dataset[
    (gender_dataset["Sentences"] != "")
    & gender_dataset["Labels"].isin(["consistent", "contradictory"])
    & gender_dataset["about_Male"].isin([0, 1])
    & gender_dataset["Masc_terms"].isin([0, 1])
].copy()

if gender_dataset.empty:
    raise SystemExit(
        "The reference CSV files were found, but no usable rows remained "
        "after checking Sentences, Labels, about_Male, and Masc_terms."
    )

# Take up to two examples from each available combination of the three labels.
# There are at most eight combinations: 2 Labels x 2 subject codes x 2 term codes.
N_REFERENCE_EXAMPLES_PER_GROUP = 2
sampled_reference_groups = []

for _, group in gender_dataset.groupby(
    ["Labels", "about_Male", "Masc_terms"],
    sort=True
):
    sampled_reference_groups.append(
        group.sample(
            n=min(N_REFERENCE_EXAMPLES_PER_GROUP, len(group)),
            random_state=RANDOM_SEED
        )
    )

reference_examples = pd.concat(
    sampled_reference_groups,
    ignore_index=True
)

# Build a compact prompt section. The character cap helps avoid overwhelming
# the song lyrics in the model context.
reference_lines = []
reference_char_count = 0
MAX_REFERENCE_CHARS = 9000

for _, row in reference_examples.iterrows():
    subject = "male" if int(row["about_Male"]) == 1 else "female"
    term_type = "male-coded" if int(row["Masc_terms"]) == 1 else "female-coded"
    sentence = re.sub(r"\\s+", " ", row["Sentences"]).strip()

    line = (
        f"Source: {row['source_dataset']} | "
        f"Sentence: {sentence} | "
        f"Label: {row['Labels']} | "
        f"Subject: {subject} | "
        f"Lexicon coding: {term_type}"
    )

    if reference_char_count + len(line) > MAX_REFERENCE_CHARS:
        break

    reference_lines.append(line)
    reference_char_count += len(line)

REFERENCE_TEXT = "\\n".join(reference_lines)

print(f"Reference rows loaded: {len(gender_dataset)}")
print(f"Reference examples selected for Qwen: {len(reference_lines)}")
print("Reference examples by label:")
print(reference_examples["Labels"].value_counts().to_string())


# ============================================================
# 8. QWEN PROMPT
# ============================================================

SYSTEM_PROMPT = f"""
You are a linguistics assistant analysing gendered words in song lyrics.

The reference examples below come from the Gaucher and Cryan datasets.
Use them as contextual examples of how male-coded and female-coded
language can appear in sentences.

IMPORTANT: interpret the reference fields correctly:
- "consistent" and "contradictory" describe the relationship between
  a sentence and gender stereotypes. They are not word-level labels.
- "about_Male" indicates whether the sentence is about a male (1)
  or female (0) subject.
- "Masc_terms" indicates whether the sentence was generated using
  male-coded terms (1) or female-coded terms (0).
- These sentence-level labels do not mean that every word in a sentence
  has the same gender.
- Do not treat the reference sentences as an authoritative word list.
- Analyse the meaning and context of the Billboard lyrics themselves.

REFERENCE EXAMPLES:
{REFERENCE_TEXT}

TASK:
Given song lyrics, list every distinct word that is gendered, meaning
that it explicitly refers to or marks a female, male, or gender-specific
person or role.

Include:
- Pronouns (she, her, him, his)
- Gendered nouns (girl, boys, mama, king, lady)
- Gendered terms of address (sir, miss)

Exclude:
- Personal names
- Words that are not gendered (baby, love, friend)

Copy words exactly as they appear in the lyrics, in lowercase.
Do not include words that are absent from the lyrics.

Respond ONLY with valid JSON in this format:

{{
    "feminine": [],
    "masculine": [],
    "other_gendered": []
}}
"""


# ============================================================
# 9. SEND LYRICS TO QWEN
# ============================================================

session = requests.Session()
session.headers.update(HEADERS)


def ask_qwen(text):

    response = session.post(
        f"{GPUSTACK_BASE_URL}/chat/completions",

        json={
            "model": QWEN_MODEL,

            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": text[:MAX_LYRIC_CHARS]
                }
            ],

            "temperature": 0
        },

        timeout=300
    )

    response.raise_for_status()

    result = response.json()

    output = (
        result["choices"][0]["message"]["content"]
        or ""
    )

    # Remove Qwen thinking tags if present
    output = re.sub(
        r"<think>.*?</think>",
        "",
        output,
        flags=re.S
    )

    # Remove Markdown code fences
    output = re.sub(
        r"^```(?:json)?|```$",
        "",
        output.strip(),
        flags=re.M
    ).strip()

    # Extract JSON
    start = output.find("{")
    end = output.rfind("}")

    if start == -1 or end == -1:
        raise ValueError(
            f"No valid JSON returned by Qwen: {output[:300]}"
        )

    data = json.loads(output[start:end + 1])

    return data


# ============================================================
# 10. COUNT WORD OCCURRENCES
# ============================================================

def count_word(word, text):

    pattern = rf"\b{re.escape(word)}\b"

    return len(
        re.findall(
            pattern,
            text,
            flags=re.IGNORECASE
        )
    )


# ============================================================
# 11. LOAD EXISTING CACHE
# ============================================================

if GENDER_CACHE.exists():

    try:
        gender_words = json.loads(
            GENDER_CACHE.read_text(encoding="utf-8")
        )

    except (json.JSONDecodeError, OSError):
        print("Cache could not be read. Starting a new cache.")
        gender_words = {}

else:
    gender_words = {}


# ============================================================
# 12. ANALYSE SONGS
# ============================================================

print("\nStarting gendered-word analysis...")

for song_id, lyrics in tqdm(
    found.items(),
    desc="Analysing songs"
):

    # Skip already analysed songs
    if song_id in gender_words:
        continue

    try:

        result = ask_qwen(lyrics)

    except Exception as error:

        print(
            f"\nQwen failed for '{song_id}': {error}"
        )

        continue


    rows = []

    for category in (
        "feminine",
        "masculine",
        "other_gendered"
    ):

        words = result.get(category, [])

        if not isinstance(words, list):
            continue

        for word in set(
            str(w).strip().lower()
            for w in words
            if str(w).strip()
        ):

            count = count_word(word, lyrics)

            if count > 0:

                rows.append({
                    "category": category,
                    "word": word,
                    "count": count
                })


    gender_words[song_id] = rows

    # Save cache after every successful song
    GENDER_CACHE.write_text(
        json.dumps(
            gender_words,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )


# ============================================================
# 13. CHECK RESULTS
# ============================================================

analysed_ids = set(gender_words).intersection(found)

print(
    f"\nSuccessfully analysed or retrieved "
    f"{len(analysed_ids)} songs."
)

records = []

for song_id, rows in gender_words.items():

    if song_id not in found:
        continue

    for row in rows:

        records.append({
            "song_id": song_id,
            "category": row["category"],
            "word": row["word"],
            "count": row["count"]
        })


if not records:

    raise SystemExit(
        "\nNo gendered words recorded.\n"
        "Check the GPUStack connection and Qwen output."
    )


# ============================================================
# 14. CREATE DATAFRAME AND MERGE
# ============================================================

df_records = pd.DataFrame(records)

# Explicitly verify merge key
if "song_id" not in df_records.columns:
    raise SystemExit("ERROR: song_id missing from records.")

if "song_id" not in songs.columns:
    raise SystemExit("ERROR: song_id missing from songs.")

df = df_records.merge(
    songs[["song_id", "year"]],
    on="song_id",
    how="left",
    validate="many_to_one"
)

print("\nData successfully merged.")
print(df.head())


# ============================================================
# 15. AGGREGATE WORD COUNTS
# ============================================================

summary = (
    df.groupby(["category", "word"])
    .agg(
        total_count=("count", "sum"),
        n_songs=("song_id", "nunique")
    )
    .reset_index()
    .sort_values(
        "total_count",
        ascending=False
    )
)


# Display top words
for category in (
    "feminine",
    "masculine",
    "other_gendered"
):

    print(f"\n========== TOP {category.upper()} WORDS ==========")

    print(
        summary[
            summary["category"] == category
        ]
        .head(15)
        .to_string(index=False)
    )


# Export summary
summary.to_csv(
    SUMMARY_FILE,
    index=False,
    encoding="utf-8"
)


# ============================================================
# 16. VISUALISE MOST FREQUENT WORDS
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 6)
)

for ax, category in zip(
    axes,
    ("feminine", "masculine")
):

    top = (
        summary[
            summary["category"] == category
        ]
        .head(15)
        .iloc[::-1]
    )

    ax.barh(
        top["word"],
        top["total_count"]
    )

    ax.set_title(
        f"Most frequent {category} words"
    )

    ax.set_xlabel("Total occurrences")

    ax.set_ylabel("Word")


plt.tight_layout()

plt.savefig(
    TOP_WORDS_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 17. GENDERED WORDS BY YEAR
# ============================================================

if df["year"].notna().any():

    # Number of successfully analysed songs per year
    songs_per_year = (
        songs[
            songs["song_id"].isin(analysed_ids)
        ]
        .groupby("year")["song_id"]
        .nunique()
    )

    # Total occurrences per year and category
    per_year = (
        df.groupby(["year", "category"])["count"]
        .sum()
        .unstack(fill_value=0)
    )

    # Divide by the number of analysed songs per year
    per_year = per_year.div(
        songs_per_year,
        axis=0
    ).dropna()

    categories = [
        category
        for category in (
            "feminine",
            "masculine",
            "other_gendered"
        )
        if category in per_year.columns
    ]

    if categories:

        per_year[categories].plot(
            marker="o",
            figsize=(11, 5)
        )

        plt.title(
            "Gendered words per song, by year"
        )

        plt.xlabel("Year")
        plt.ylabel("Occurrences per song")

        plt.legend(title="Category")

        plt.tight_layout()

        plt.savefig(
            YEAR_FILE,
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()

else:

    print(
        "\nNo usable year information. "
        "Skipping year analysis."
    )


# ============================================================
# 18. FINISHED
# ============================================================

print("\n========================================")
print("ANALYSIS FINISHED")
print("========================================")

print(f"Songs selected: {len(songs)}")
print(f"Songs analysed: {len(analysed_ids)}")
print(f"Gendered word records: {len(df)}")

print("\nFiles saved:")

print(f"Summary: {SUMMARY_FILE}")
print(f"Top words: {TOP_WORDS_FILE}")

if YEAR_FILE.exists():
    print(f"Year analysis: {YEAR_FILE}")

print(f"Cache: {GENDER_CACHE}")

print("\n========================================")
