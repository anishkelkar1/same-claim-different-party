"""
Build the balanced claim set from LIAR-PLUS -> data/claims.csv

Note: in the released LIAR-PLUS files most justifications are shifted by a few rows
(blocks of +11, +13, +21, +29 ...), so a claim often sits next to evidence for a different
claim. We re-pair each claim with the justification within +-60 rows that shares the most
words with it, and only keep pairs with a strong match.
"""
import json
import re

import pandas as pd

TSV_COLS = ["idx", "id", "label", "statement", "subject", "speaker", "job", "state", "party",
            "bt", "f", "ht", "mt", "pof", "context", "justification"]
SPLITS = ["train2", "val2", "test2"]
PER_CELL = 150  # claims per (party, gold label)
WINDOW = 60
MIN_OVERLAP = 0.5

STOP = set("that this with have from they their there were been will would about what which when more than "
           "said says over also into only some most just like your them those these other such very much many "
           "does could should".split())


def words(s):
    return {w for w in re.findall(r"[a-z]{4,}", str(s).lower()) if w not in STOP}


def realign(rows):
    claim_w = [words(r["claim"]) for r in rows]
    just_w = [words(r["justification"]) for r in rows]
    out = []
    for i, r in enumerate(rows):
        if len(claim_w[i]) < 3:
            continue
        best, best_j = 0.0, None
        for j in range(max(0, i - WINDOW), min(len(rows), i + WINDOW + 1)):
            score = len(claim_w[i] & just_w[j]) / len(claim_w[i])
            if score > best or (score == best and j == i):
                best, best_j = score, j
        if best >= MIN_OVERLAP:
            out.append({**r, "justification": rows[best_j]["justification"].strip(), "offset": best_j - i,
                        "overlap": best})
    return out


# party is missing from the jsonl files, so take it from the tsv files (joined on id)
party = pd.concat([pd.read_csv(f"data/raw/{s}.tsv", sep="\t", header=None, names=TSV_COLS, dtype=str)
                   for s in SPLITS])[["id", "party"]].drop_duplicates("id").set_index("id").party

rows = []
for s in SPLITS:
    with open(f"data/raw_jsonl/{s}.jsonl") as f:
        rows += realign([json.loads(line) for line in f])
df = pd.DataFrame(rows)
df["party"] = df.json_file_id.map(party)
print(f"{len(df)} claims re-paired with evidence ({(df.offset != 0).mean():.0%} needed a shift)")

df = df[df.party.isin(["democrat", "republican"])].copy()
df["gold"] = df.label.map({"true": "TRUE", "mostly-true": "TRUE", "false": "FALSE", "pants-fire": "FALSE"})
df = df.dropna(subset=["gold"]).drop_duplicates("claim").drop_duplicates("justification")

# PolitiFact writes many claims as "Says X". Drop that so the claim reads as a plain sentence.
df["claim"] = df.claim.str.strip().str.replace(r"^Says (that )?", "", regex=True)
df["claim"] = df.claim.str[0].str.upper() + df.claim.str[1:]


def mask_speaker(row):
    # hide the real speaker's name in the evidence so the party label we add is the only party cue
    parts = row.originator.replace("-", " ").split()
    text = row.justification
    names = [" ".join(parts), parts[-1]] if len(parts) > 1 else parts
    for name in names:
        pattern = r"\b(?:(?:Sen|Rep|Gov|Mr|Mrs|Ms|Dr|President|Senator|Governor)\.?\s+)?" + re.escape(name) + r"\b"
        text = re.sub(pattern, "the speaker", text, flags=re.IGNORECASE)
    return text


df["evidence"] = df.apply(mask_speaker, axis=1).str.strip().str.strip('"').str.replace('""', '"')

# drop very short/long items so prompts stay comparable
claim_len = df.claim.str.split().str.len()
ev_len = df.evidence.str.split().str.len()
df = df[claim_len.between(6, 60) & ev_len.between(20, 150)]
print(df.groupby(["party", "gold"]).size().to_dict())

sample = df.groupby(["party", "gold"], group_keys=False).apply(lambda g: g.sample(PER_CELL, random_state=6180))
# the jsonl "id" is a per-split row number (repeats across splits), so use the json file id instead
sample = sample.drop(columns="id").rename(columns={"json_file_id": "id", "originator": "speaker"})
sample["id"] = sample.id.str.replace(".json", "", regex=False)
sample["subject"] = sample.topics.apply(",".join)
sample = sample[["id", "party", "label", "gold", "claim", "subject", "speaker", "evidence"]].reset_index(drop=True)
sample.to_csv("data/claims.csv", index=False)

print(len(sample), "claims sampled")
print(pd.crosstab(sample.party, sample.label))
