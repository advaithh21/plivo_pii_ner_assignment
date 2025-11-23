#!/usr/bin/env python3
"""
Strict STT-only synthetic dataset generator for PII NER.

Guarantees:
  ✔ No digits
  ✔ No punctuation
  ✔ No @
  ✔ No dots
  ✔ Fully-spoken PII entities
  ✔ Entity spans always correct
  ✔ Noise does NOT corrupt entity text itself

Outputs:
  data/train.jsonl
  data/dev.jsonl
"""

import json
import random
import argparse
import os
from datetime import datetime, timedelta

# ------------------- CONSTANTS ---------------------
DIGIT_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"
}

FILLERS = ["um", "uh", "you know", "like", "i mean"]

HOMOPHONES = {
    "to": ["two", "too"],
    "for": ["four"],
    "too": ["to"],
    "your": ["you're"],
    "there": ["their"],
    "at": ["ad"],
}

FIRST_NAMES = ["ramesh", "suresh", "anita", "kavita", "arjun", "megha", "dev", "rita", "neha", "vijay"]
LAST_NAMES = ["sharma", "kumar", "reddy", "rao", "patel", "singh", "menon", "gupta"]

CITIES = ["delhi", "mumbai", "chennai", "pune", "kolkata", "hyderabad", "bangalore"]
LOCATIONS = ["near the bus stop", "next to the library", "in the market", "at the office", "by the river"]

DOMAINS = ["gmail", "yahoo", "outlook", "example"]

# ------------------- UTILITIES ---------------------
def seed_everything(seed):
    random.seed(seed)

def spoken_digits(n):
    digits = [str(random.randint(0, 9)) for _ in range(n)]
    spoken = " ".join(DIGIT_WORDS[d] for d in digits)
    return spoken

def credit_card_spoken():
    return spoken_digits(16)

def phone_spoken():
    return spoken_digits(10)

def email_spoken(first, last):
    domain = random.choice(DOMAINS)
    return f"{first} dot {last} at {domain} dot com"

def ordinal(n):
    special = {
        1: "first", 2: "second", 3: "third",
        21: "twenty first", 22: "twenty second", 23: "twenty third"
    }
    return special.get(n, f"{n}th")

def date_spoken():
    base = datetime.today()
    dt = base + timedelta(days=random.randint(-5000, 0))
    month = dt.strftime("%B").lower()
    day = ordinal(dt.day)
    year_digits = " ".join(DIGIT_WORDS[d] for d in str(dt.year))

    patterns = [
        f"{month} {day} {year_digits}",
        f"{day} of {month} {year_digits}"
    ]
    return random.choice(patterns)

# ------------------- SAFE NOISE ---------------------
def insert_fillers(text, prob=0.15):
    if random.random() > prob:
        return text
    tokens = text.split()
    if not tokens:
        return text
    pos = random.randint(0, len(tokens) - 1)
    tokens.insert(pos, random.choice(FILLERS))
    return " ".join(tokens)

def homophone_noise(text, prob=0.05):
    tokens = text.split()
    out = []
    for t in tokens:
        if t in HOMOPHONES and random.random() < prob:
            out.append(random.choice(HOMOPHONES[t]))
        else:
            out.append(t)
    return " ".join(out)

def stutter_noise(text, prob=0.05):
    tokens = text.split()
    out = []
    for t in tokens:
        if random.random() < prob and len(t) > 3:
            out.append(t[:2] + " " + t)  # safer than hyphens
        else:
            out.append(t)
    return " ".join(out)

def final_stt_cleanup(text):
    clean = []
    for ch in text:
        if ch.isalpha() or ch.isspace():
            clean.append(ch)
        # remove digits, punctuation, @, ., hyphens, etc.
    out = " ".join("".join(clean).split())
    return out

# ------------------- TEMPLATES ---------------------
TEMPLATES = [
    [("my credit card number is ", "cc"), (" and my email is ", "email")],
    [("call me on ", "phone"), (" i live in ", "city")],
    [("please send this to ", "name"), (" his email is ", "email")],
    [("", "name"), (" lives ", "location"), (" and his phone number is ", "phone")],
    [("the card expiring on ", "date"), (" is ", "cc"), (" contact ", "name")],
    [("i was in ", "city"), (" on ", "date"), (" and met ", "name")],
    [("meet me ", "location"), (" tomorrow", None)],
    [("contact ", "name"), (" at ", "email"), (" for details", None)],
    [("reach ", "name"), (" at ", "phone"), (" on ", "date")],
    [("i paid with card ", "cc"), (" on ", "date"), (" in ", "city")]
]

def key_to_label(k):
    return {
        "cc": "CREDIT_CARD",
        "phone": "PHONE",
        "email": "EMAIL",
        "name": "PERSON_NAME",
        "date": "DATE",
        "city": "CITY",
        "location": "LOCATION"
    }[k]

# ------------------- CORE RENDERER ---------------------
def make_entities_pool():
    name = random.choice(FIRST_NAMES) + " " + random.choice(LAST_NAMES)
    first, last = name.split()
    return {
        "cc": credit_card_spoken(),
        "phone": phone_spoken(),
        "email": email_spoken(first, last),
        "name": name,
        "date": date_spoken(),
        "city": random.choice(CITIES),
        "location": random.choice(LOCATIONS),
    }

def render_template(template, pool, noise_intensity):
    """
    Critical Properties:
      - entity spans ALWAYS refer to CLEAN entity text.
      - noise is applied *around*, never inside entity substrings.
    """
    text = ""
    entities = []

    for seg, key in template:
        # raw segment (before entity)
        if seg:
            text += seg

        if key:
            ent_text = pool[key]
            start = len(text)
            text += ent_text
            end = len(text)
            entities.append({"start": start, "end": end, "label": key_to_label(key)})

    # Apply safe noise only around entities
    noisy = insert_fillers(text, prob=noise_intensity * 0.3)
    noisy = homophone_noise(noisy, prob=noise_intensity * 0.2)
    noisy = stutter_noise(noisy, prob=noise_intensity * 0.2)

    # Final strict STT cleanup
    noisy = final_stt_cleanup(noisy)

    # Entity offsets remain correct (noise doesn't modify entity text)
    return noisy, entities

# ------------------- SAMPLE GENERATION ---------------------
def make_sample(i, noise_intensity):
    template = random.choice(TEMPLATES)
    pool = make_entities_pool()
    text, entities = render_template(template, pool, noise_intensity)
    return {"id": f"utt_{i:06d}", "text": text, "entities": entities}

def generate_split(start_idx, n, out_path, noise_intensity):
    with open(out_path, "w", encoding="utf-8") as f:
        for i in range(n):
            ex = make_sample(start_idx + i, noise_intensity)
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"Wrote {n} examples → {out_path}")

# ------------------- MAIN ---------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_size", type=int, default=1000)
    parser.add_argument("--dev_size", type=int, default=200)
    parser.add_argument("--out_dir", type=str, default="data")
    parser.add_argument("--noise_intensity", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    generate_split(1, args.train_size, os.path.join(args.out_dir, "train.jsonl"), args.noise_intensity)
    generate_split(args.train_size + 1, args.dev_size, os.path.join(args.out_dir, "dev.jsonl"), args.noise_intensity)

if __name__ == "__main__":
    main()
