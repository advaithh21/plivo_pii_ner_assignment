#!/usr/bin/env python3
"""
generate_noisy_dataset.py

Generates synthetic noisy STT train/dev JSONL datasets with varied ASR-like noise.
Outputs:
  data/train.jsonl
  data/dev.jsonl

Usage:
  python scripts/generate_noisy_dataset.py --train_size 800 --dev_size 150 --out_dir data --seed 42 --noise_intensity 0.35
"""
import json
import random
import argparse
import os
import itertools
from datetime import datetime, timedelta

# ---------- constants ----------
DIGIT_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"
}

HOMOPHONES = {
    "to": ["two", "too"],
    "for": ["four"],
    "too": ["to"],
    "there": ["their", "they're"],
    "your": ["you're"],
    "i'm": ["im"],
    "at": ["@","ad"],
}

FILLERS = ["um", "uh", "you know", "like", "i mean"]
FIRST_NAMES = ["ramesh", "suresh", "anita", "kavita", "arjun", "megha", "dev", "rita", "neha", "vijay"]
LAST_NAMES = ["sharma", "kumar", "reddy", "rao", "patel", "singh", "menon", "gupta"]
CITIES = ["delhi", "mumbai", "chennai", "pune", "kolkata", "hyderabad", "bangalore"]
LOCATIONS = ["near the bus stop", "next to the library", "in the market", "at the office", "by the river"]
DOMAINS = ["gmail", "yahoo", "outlook", "example"]

PII_TRUE = {"CREDIT_CARD", "PHONE", "EMAIL", "PERSON_NAME", "DATE"}
PII_FALSE = {"CITY", "LOCATION"}

# ---------- utilities ----------
def seed_everything(seed):
    random.seed(seed)

def digit_sequence_spoken(n_digits):
    digits = "".join(str(random.randint(0, 9)) for _ in range(n_digits))
    spoken = " ".join(DIGIT_WORDS[d] for d in digits)
    return spoken, digits

def credit_card_variant():
    # sometimes grouped digits "4242 4242 ..." other times spoken "four two four two..."
    digits = "".join(str(random.randint(0, 9)) for _ in range(16))
    grouped = " ".join(digits[i:i+4] for i in range(0, 16, 4))
    spoken = " ".join(DIGIT_WORDS[d] for d in digits)
    if random.random() < 0.6:
        return grouped, digits
    else:
        return spoken, digits

def phone_variant():
    spoken, digits = digit_sequence_spoken(10)
    # sometimes with separators or grouped differently
    if random.random() < 0.3:
        group = digits[0:3] + "-" + digits[3:6] + "-" + digits[6:]
        return group, digits
    return spoken, digits

def email_variant(first, last):
    # mix styles: spelled "dot" and "at", plain with dots, or partial normalization
    domain = random.choice(DOMAINS)
    styles = [
        f"{first} dot {last} at {domain} dot com",
        f"{first}.{last}@{domain}.com",
        f"{first} dot {last} at {domain}",
        f"{first} at {domain} dot com",  # missing last name ASR-like
    ]
    return random.choice(styles)

def sample_date_spoken():
    # yield a variety: "may first twenty twenty one", "twenty third of june twenty twenty"
    base = datetime.today()
    delta_days = random.randint(-4000, 0)
    dt = base + timedelta(days=delta_days)
    month = dt.strftime("%B").lower()
    day = dt.day
    year = dt.year
    # spoken year variants
    year_digits = " ".join(DIGIT_WORDS[ch] for ch in str(year))
    year_short = " ".join(str(year)[i:i+2] for i in (0,2))
    variants = [
        f"{month} {ordinal(day)} {year_digits}",
        f"{ordinal(day)} of {month} {year_digits}",
        f"{day} {month} {year}",
        f"{year_digits} {month}",
        f"{str(day)} {str(month)} {str(year)}"
    ]
    return random.choice(variants), dt.strftime("%Y-%m-%d")

def ordinal(n):
    ord_map = {1: "first", 2: "second", 3: "third", 21: "twenty first", 22:"twenty second", 23:"twenty third"}
    return ord_map.get(n, f"{n}th")

# ---------- noise functions ----------
def insert_fillers(text, prob=0.2):
    if random.random() >= prob:
        return text
    tokens = text.split()
    n = len(tokens)
    if n == 0: return text
    # insert a filler at random positions 1..n-1
    pos = random.randint(0, n-1)
    filler = random.choice(FILLERS)
    tokens.insert(pos, filler)
    return " ".join(tokens)

def stutter_token(tok, prob=0.05):
    if random.random() >= prob or len(tok) < 3:
        return tok
    # repeat first syllable-ish (first 2 letters)
    return tok[:2] + "-" + tok

def apply_stuttering(text, prob=0.1):
    tokens = text.split()
    tokens = [stutter_token(t, prob) for t in tokens]
    return " ".join(tokens)

def homophone_replace(text, prob=0.08):
    tokens = text.split()
    new = []
    for t in tokens:
        low = t.lower()
        if low in HOMOPHONES and random.random() < prob:
            repl = random.choice(HOMOPHONES[low])
            new.append(repl)
        else:
            new.append(t)
    return " ".join(new)

def random_char_mutation(text, prob=0.03):
    # random substitution/deletion/insertion in the string
    chars = list(text)
    for i in range(len(chars)):
        if random.random() < prob:
            op = random.random()
            if op < 0.4 and chars[i].isalpha():  # substitution
                chars[i] = random.choice("abcdefghijklmnopqrstuvwxyz")
            elif op < 0.7:  # deletion
                chars[i] = ""
            else:  # insertion
                chars[i] = chars[i] + random.choice("abcdefghijklmnopqrstuvwxyz")
    return "".join(chars)

def random_word_split_join(text, prob=0.05):
    tokens = text.split()
    if len(tokens) < 2: return text
    if random.random() < prob:
        i = random.randint(0, len(tokens)-2)
        # either merge tokens[i] and tokens[i+1] or split a token
        if random.random() < 0.5:
            tokens[i] = tokens[i] + tokens[i+1]
            del tokens[i+1]
        else:
            tok = tokens[i]
            if len(tok) > 3:
                split = tok[:len(tok)//2] + " " + tok[len(tok)//2:]
                tokens[i] = split
    return " ".join(tokens)

def lower_and_strip_punct(text, prob=0.9):
    # simulate ASR lowercase, missing punctuation
    if random.random() < prob:
        # remove typical punctuation
        for ch in [",", ".", "!", "?", ";", ":", "\"", "'"]:
            text = text.replace(ch, "")
        text = text.lower()
    return text

def asr_misrecognize(text, prob=0.03):
    # occasional misrecognition replacements, e.g., "at" -> "ad", "dot"->"dott"
    replacements = {
        " at ": " ad ",
        " dot ": " dott ",
        " gmail ": " gmaill ",
        "number": "numba"
    }
    if random.random() >= prob:
        return text
    for a,b in replacements.items():
        if a in text and random.random() < 0.5:
            text = text.replace(a, b)
    return text

def heavy_noise(text, intensity=0.3):
    # wrap multiple noise functions; intensity in [0,1]
    t = text
    t = insert_fillers(t, prob=0.25*intensity + 0.05)
    t = apply_stuttering(t, prob=0.02 + 0.15*intensity)
    t = homophone_replace(t, prob=0.05*intensity + 0.02)
    t = random_word_split_join(t, prob=0.02 + 0.08*intensity)
    t = random_char_mutation(t, prob=0.01 + 0.05*intensity)
    t = asr_misrecognize(t, prob=0.01 + 0.05*intensity)
    t = lower_and_strip_punct(t, prob=0.9)
    return t

# ---------- template builder that tracks offsets ----------
# templates are lists of segments: either raw strings or ('ENT', key)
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

def render_template(template, entities_pool, noise_intensity=0.25):
    """
    template: list of segments (raw_or_key)
    entities_pool: dict with values for keys: cc, phone, email, name, date, city, location
    returns (text, entities_list)
    """
    text = ""
    entities = []
    for seg, key in template:
        # append raw seg (with some small noise maybe)
        if seg:
            seg_noisy = seg
            # sometimes inject filler into raw text
            if random.random() < 0.08:
                seg_noisy = seg_noisy + " " + random.choice(FILLERS)
            text += seg_noisy

        if key:
            ent_text = entities_pool[key]
            # randomly choose variant or add small noise inside entity (simulate partial ASR)
            # but we must still record the actual entity_text inserted as the canonical span
            # sometimes split name to "ra mesh"
            if key == "name" and random.random() < 0.12:
                # insert a space inside name (simulated mis-seg)
                parts = ent_text.split()
                if len(parts) >= 2:
                    # split first name into two pieces
                    fn = parts[0]
                    if len(fn) > 3:
                        ent_text = fn[:len(fn)//2] + " " + fn[len(fn)//2:] + " " + " ".join(parts[1:])
            # sometimes uppercase preserved or not
            if random.random() < 0.05:
                ent_text = ent_text.title()
            start = len(text)
            text += ent_text
            end = len(text)
            entities.append({"start": start, "end": end, "label": key_to_label(key)})
    # final noise pass across whole text
    text_noisy = heavy_noise(text, intensity=noise_intensity)
    # Adjust entity offsets because noise functions may alter text; we must ensure correctness.
    # Strategy: we only apply heavy_noise that doesn't change entity substrings' internal characters
    # but some functions do mutate characters. To be robust, rebuild mapping by locating entity substring
    # in noisy text with a best-effort approach: find next occurrence of entity substring starting from original char pos.
    adjusted_entities = []
    for ent in entities:
        ent_text = text[ent["start"]:ent["end"]]
        # find in noisy text - prefer same relative position; if multiple, pick the closest char index
        idx = noisy_find_closest(text, text_noisy, ent_text, ent["start"])
        if idx is None:
            # fallback: try exact substring search anywhere
            idx_any = text_noisy.find(ent_text)
            if idx_any == -1:
                # last resort: skip this entity (should be rare)
                continue
            else:
                idx = idx_any
        adjusted_entities.append({"start": idx, "end": idx + len(ent_text), "label": ent["label"]})
    return text_noisy, adjusted_entities

def noisy_find_closest(orig, noisy, needle, orig_pos):
    """
    Try to find needle in `noisy` near orig_pos.
    Return index or None.
    """
    if not needle:
        return None
    # exact match
    idx = noisy.find(needle, max(0, orig_pos - 10))
    if idx != -1:
        return idx
    # try global search
    idx = noisy.find(needle)
    if idx != -1:
        return idx
    # try fuzzy by removing punctuation from both and searching
    def simplify(s):
        return "".join(ch for ch in s if ch.isalnum() or ch.isspace())
    simp_noisy = simplify(noisy)
    simp_needle = simplify(needle)
    idx = simp_noisy.find(simp_needle)
    if idx != -1:
        # map back to noisy index approximately by locating the corresponding substring
        # naive approach: find first occurrence of simp_needle and then match characters
        return max(0, idx)
    return None

def key_to_label(key):
    return {
        "cc": "CREDIT_CARD",
        "phone": "PHONE",
        "email": "EMAIL",
        "name": "PERSON_NAME",
        "date": "DATE",
        "city": "CITY",
        "location": "LOCATION"
    }[key]

# ---------- sample builder ----------
def make_entities_pool():
    name = random.choice(FIRST_NAMES) + " " + random.choice(LAST_NAMES)
    first, last = name.split()
    cc_spoken, cc_digits = credit_card_variant()
    phone_spoken, phone_digits = phone_variant()
    email_spoken = email_variant(first, last)
    date_spoken, date_norm = sample_date_spoken()
    city = random.choice(CITIES)
    location = random.choice(LOCATIONS)
    return {
        "cc": cc_spoken,
        "phone": phone_spoken,
        "email": email_spoken,
        "name": name,
        "date": date_spoken,
        "city": city,
        "location": location
    }

def make_sample(idx, noise_intensity=0.25):
    template = random.choice(TEMPLATES)
    pool = make_entities_pool()
    text, entities = render_template(template, pool, noise_intensity=noise_intensity)
    # optionally add final trailing filler or repeated phrase
    if random.random() < 0.06:
        text = text + " " + random.choice(FILLERS)
    return {"id": f"utt_{idx:06d}", "text": text, "entities": entities}

# ---------- dataset generation ----------
def generate_split(start_idx, n, out_path, noise_intensity=0.25):
    with open(out_path, "w", encoding="utf-8") as f:
        for i in range(n):
            sample = make_sample(start_idx + i, noise_intensity=noise_intensity)
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"Written {n} samples to {out_path}")

# ---------- CLI ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_size", type=int, default=1000)
    parser.add_argument("--dev_size", type=int, default=200)
    parser.add_argument("--out_dir", type=str, default="data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise_intensity", type=float, default=0.25, help="0..1 intensity of noise")
    args = parser.parse_args()

    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    train_path = os.path.join(args.out_dir, "train.jsonl")
    dev_path = os.path.join(args.out_dir, "dev.jsonl")

    generate_split(1, args.train_size, train_path, noise_intensity=args.noise_intensity)
    generate_split(1 + args.train_size, args.dev_size, dev_path, noise_intensity=args.noise_intensity)

if __name__ == "__main__":
    main()
