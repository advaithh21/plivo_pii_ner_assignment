import re
from datetime import datetime

DIGIT_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}

ORDINAL_WORDS = {
    "first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5",
    "sixth": "6", "seventh": "7", "eighth": "8", "ninth": "9", "tenth": "10",
    "eleventh": "11", "twelfth": "12", "thirteenth": "13", "fourteenth": "14",
    "fifteenth": "15", "sixteenth": "16", "seventeenth": "17", "eighteenth": "18",
    "nineteenth": "19", "twentieth": "20", "twenty first": "21",
    "twenty second": "22", "twenty third": "23", "twenty fourth": "24",
    "twenty fifth": "25", "twenty sixth": "26", "twenty seventh": "27",
    "twenty eighth": "28", "twenty ninth": "29", "thirtieth": "30",
    "thirty first": "31"
}

MONTHS = {
    "january": "01", "february": "02", "march": "03", "april": "04",
    "may": "05", "june": "06", "july": "07", "august": "08",
    "september": "09", "october": "10", "november": "11", "december": "12",
}

def normalize_spoken_digits(tokens):
    """Convert sequences of spoken digit-words into a numeric string."""
    digits = []
    for t in tokens:
        if t in DIGIT_WORDS:
            digits.append(DIGIT_WORDS[t])
        else:
            # stop when a non-digit word appears
            if digits:
                break
    return "".join(digits) if digits else None


def normalize_email(text):
    """Normalize spoken emails: 'ramesh dot sharma at gmail dot com'."""
    tokens = text.split()
    if "at" not in tokens:
        return None

    # Step 1: join [..., "first", "dot", "last", ...]
    cleaned = []
    i = 0
    while i < len(tokens):
        if tokens[i] == "dot" and i > 0 and i < len(tokens)-1:
            cleaned[-1] = cleaned[-1] + "." + tokens[i+1]
            i += 2
        else:
            cleaned.append(tokens[i])
            i += 1

    if "at" not in cleaned:
        return None

    at_idx = cleaned.index("at")
    local = cleaned[:at_idx]
    domain = cleaned[at_idx+1:]

    if len(domain) >= 2 and domain[-1] == "com":
        domain[-1] = "com"  # keep 'com'
        domain = ".".join(domain)
    else:
        domain = "".join(domain)

    email = "".join(local) + "@" + domain
    return email


def normalize_date(text):
    """
    Example inputs:
      'may first two zero two two'
      'first of may two zero two one'
      'twenty third august two zero two three'
    Returns YYYY-MM-DD
    """
    tokens = text.split()

    # Extract month
    month_idx = None
    for i, t in enumerate(tokens):
        if t in MONTHS:
            month_idx = i
            break

    if month_idx is None:
        return None

    month = MONTHS[tokens[month_idx]]

    # Extract day (try ordinals)
    # Look up 1-token day first
    day_raw = tokens[month_idx - 1] if month_idx > 0 else None

    # Try 2-token ordinal (e.g., "twenty first")
    if month_idx > 1:
        two = tokens[month_idx-2] + " " + tokens[month_idx-1]
        if two in ORDINAL_WORDS:
            day = ORDINAL_WORDS[two]
        else:
            day = ORDINAL_WORDS.get(day_raw, None)
    else:
        day = ORDINAL_WORDS.get(day_raw, None)

    if day is None:
        return None

    # Extract year (spoken digits after month)
    year_digits = []
    for t in tokens[month_idx+1:]:
        if t in DIGIT_WORDS:
            year_digits.append(DIGIT_WORDS[t])
        else:
            break

    if len(year_digits) != 4:
        return None

    year = "".join(year_digits)
    return f"{year}-{month}-{int(day):02d}"


def spoken_to_canonical(text):
    """
    Main normalizer:
      - Outputs a second "canonical" version of text
      - Keeps original as well
    """
    tokens = text.lower().split()
    canonical_tokens = []
    i = 0

    while i < len(tokens):
        t = tokens[i]

        # (1) spoken-digit sequences
        if t in DIGIT_WORDS:
            seq = normalize_spoken_digits(tokens[i:])
            if seq and len(seq) >= 4:  # filter short ones
                canonical_tokens.append(seq)
                i += len(seq)  # skip consumed words
                continue

        # (2) try email normalization
        window = " ".join(tokens[i:i+10])
        norm_email = normalize_email(window)
        if norm_email:
            canonical_tokens.append(norm_email)
            i += 10
            continue

        # (3) try date normalization
        norm_date = normalize_date(window)
        if norm_date:
            canonical_tokens.append(norm_date)
            i += 10
            continue

        # default: keep token
        canonical_tokens.append(t)
        i += 1

    return " ".join(canonical_tokens)
