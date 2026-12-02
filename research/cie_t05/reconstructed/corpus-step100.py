"""ASCII dialogue corpus. Each authored situation is assigned before variant generation."""
import hashlib
import json
from pathlib import Path

FAMILIES = ("retrieve", "correct", "bind", "negate", "hypothetical", "compose", "uncertain", "chat")
# Location terms, names and styles in the sealed split are held apart.
PANELS = {
 "train": ("Mira Sol Nia Tavi Ivo Pia Ren Cato", "shed porch barn loft desk yard hall den", 24),
 "fit": ("Jora Lio Sela Venn", "cellar terrace pantry alcove", 2),
 "validation": ("Omi Dax Una Bram", "stairwell greenhouse cabinet locker", 2),
 "sealed": ("Etta Nox Wynn Zuri", "attic atrium studio archive", 2),
}

def scenes(style, a, b, x, y):
    if style == 0:
        return (
          (f"I parked by the {x}. Where did I park?", f"By the {x}."),
          (f"The bag is in the {x}.\nA: Got it.\nU: Correction: the bag is in the {y}. Where is the bag now?", f"In the {y}."),
          (f"{a} lent a cup to {b}. Who received it?", f"{b} received it."),
          (f"{a} almost called, but never did. Did {a} call?", "No."),
          (f"If I leave early, I'll meet {a}. Have we met yet?", "That hasn't been established."),
          (f"My keys are in a bag. The bag is in the {x}. Where are my keys?", f"In the {x}."),
          (f"{a} went out. What time will {a} return?", "I don't know the return time."),
          (f"Hi.\nA: Hi!\nU: Thanks for waiting, {a}.", "You're welcome."),
        )
    if style == 1:
        return (
          (f"I'm waiting near the {x}. Can you remind me where I am?", f"Near the {x}."),
          (f"Pick me up at the {x}.\nA: Sure.\nU: Change of plan: the {y}. Where will you pick me up?", f"At the {y}."),
          (f"The note was handed to {a} by {b}. Who handed it over?", f"{b} handed it over."),
          (f"I don't live near the {x}; I work there. Do I live there?", "No."),
          (f"I might visit the {x} tomorrow. Am I definitely going?", "That's still uncertain."),
          (f"{a} has the spare key. {a} is in the {x}. Where can I find the spare key?", f"In the {x}."),
          (f"We reserved a room near the {x}. How much will it cost?", "The price is unknown."),
          (f"Good evening, {a}.\nA: Good evening.\nU: I need to go now.", "Take care!"),
        )
    if style == 2:
        return (
          (f"Make a note: you'll find me beside the {x}. Which landmark should you look for?", f"The {x}."),
          (f"Schedule our chat for the {x}.\nA: I've noted that.\nU: Scratch that. Let's use the {y}. Where?", f"At the {y}."),
          (f"{a} was thanked by {b}. Tell me who expressed gratitude.", f"{b} did."),
          (f"I was meant to stop at the {x}; I went straight home instead. Did I stop?", "No."),
          (f"Suppose {a} bought a bike. Does that tell us {a} actually bought one?", "No, that's hypothetical."),
          (f"The label is in a tin. We stored the tin inside the {x}. Where should I look?", f"In the {x}."),
          (f"My brother works in the {x}. What's his name?", "I don't have his name."),
          (f"I made it back from the {x}.\nA: Welcome back.\nU: Thanks, it was a long day.", "I'm glad you're back."),
        )
    return (
      (f"When you arrive, head past me. I'll be right by the {x}. Where will I be?", f"By the {x}."),
      (f"I said {x} earlier.\nA: Right.\nU: That was wrong: it was the {y}. Which one did I mean?", f"The {y}."),
      (f"It was {a} who got the parcel from {b}. Who sent it?", f"{b} sent it."),
      (f"No one took {a}'s seat, even though it looked occupied. Was that seat taken?", "No."),
      (f"Had I gone to the {x}, I would have seen {a}. Is that evidence I saw {a}?", "No."),
      (f"{a} keeps the token in a bowl. The bowl sits in the {x}. Where's the token?", f"In the {x}."),
      (f"The courier left the parcel in the {x}. Which company is the courier with?", "That wasn't specified."),
      (f"Can we talk for a bit?\nA: Sure.\nU: Great, I could use some company after work, {a}.", "I'm here."),
    )

def build():
    for split, (names, locations, variants) in PANELS.items():
        names, locations = names.split(), locations.split()
        rows = {}
        split_styles = {"train": (0, 1), "fit": (0, 1), "validation": (0, 1, 2), "sealed": (3,)}
        for style in split_styles[split]:
            for k in range(variants * len(names)):
                a, b = names[k % len(names)], names[(k + 1 + k // len(names) % (len(names) - 1)) % len(names)]
                x, y = locations[(k + k // len(names)) % len(locations)], locations[(k + 1 + 2 * (k // len(names))) % len(locations)]
                if x == y:
                    continue
                for family, (turns, answer) in zip(FAMILIES, scenes(style, a, b, x, y), strict=True):
                    prompt = f"U: {turns}\nA: "
                    if len(prompt + answer) >= 128:
                        continue
                    gold = y if family == "correct" else (x if family in ("retrieve", "compose") else
                          (b if family == "bind" else None))
                    row = dict(prompt=prompt, answer=answer, family=family, style=style, referent=gold)
                    if prompt in rows and rows[prompt] != row:
                        raise ValueError(f"Conflicting labels for {prompt!r}")
                    rows[prompt] = row
        yield split, list(rows.values())

def write(directory):
    directory.mkdir(exist_ok=True)
    seen = set()
    summary = {}
    for split, rows in build():
        prompts = {row["prompt"] for row in rows}
        assert not seen.intersection(prompts)
        seen.update(prompts)
        data = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode("ascii")
        (directory / f"{split}.jsonl").write_bytes(data)
        summary[split] = dict(rows=len(rows), sha256=hashlib.sha256(data).hexdigest(),
            families={f: sum(row["family"] == f for row in rows) for f in FAMILIES},
            min_len=min(len(r["prompt"] + r["answer"]) for r in rows),
            max_len=max(len(r["prompt"] + r["answer"]) for r in rows))
    (directory / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")

if __name__ == "__main__":
    write(Path("corpus-v1"))

def contrasts(rows):
    """Keep labels counterfactual and change the facts in the prompt itself."""
    result = []
    for row in rows:
        p, f, s = row["prompt"], row["family"], row["style"]
        answer = None
        if f == "negate":
            if s == 0:
                p, answer = p.replace("almost called, but never did", "planned to call and did"), "Yes."
            elif s == 1:
                p, answer = p.replace("don't live near", "live near").replace("; I work there", " and work there"), "Yes."
            elif s == 2:
                p, answer = p.replace("I went straight home instead", "I did stop there"), "Yes."
        if f == "hypothetical":
            if s == 0:
                p, answer = p.replace("If I leave early, I'll meet", "I left early and met"), "Yes."
            elif s == 1:
                p, answer = p.replace("might visit", "am definitely visiting"), "Yes."
            elif s == 2:
                p, answer = p.replace("Suppose ", "").replace(" bought a bike. Does", " actually bought a bike. Does"), "Yes."
        if f == "uncertain":
            if s == 0:
                p, answer = p.replace("went out.", "went out and said they'd return at noon."), "At noon."
            elif s == 1:
                p, answer = p.replace(". How much", " for $40. How much"), "$40."
            elif s == 2:
                p, answer = p.replace("My brother", "My brother Kai"), "Kai."
        if answer and len(p + answer) < 128:
            result.append(dict(row, prompt=p, answer=answer))
    return result

def grounding_forms():
    """Additional training-only situations varying speaker, context length, and answer frame."""
    names, locations, _ = PANELS["train"]
    names, locations = names.split(), locations.split()
    rows = []
    for i, x in enumerate(locations):
        for j, y in enumerate(locations):
            if i == j:
                continue
            a,b = names[i],names[j]
            variants = (
                ("retrieve", y, f"Don't go to the {x}. I'm across from the {y}. Where are you meeting me?", f"Across from the {y}."),
                ("bind", b, f"{a} found a scarf. {b} owns it. Whose scarf is it?", f"It belongs to {b}."),
                ("correct", y, f"U: Meet me by the {x}.\nA: Okay.\nU: Wait, I'll be by the {y}. Where will I be?", f"By the {y}."),
                ("compose", y, f"My wallet is inside the case. The case is beside the {y}. Where is the wallet?", f"Beside the {y}."),
            )
            for family, target, text, answer in variants:
                prompt = text if text.startswith("U: ") else f"U: {text}"
                prompt += "\nA: "
                assert len(prompt+answer)<128
                rows.append(dict(prompt=prompt,answer=answer,referent=target,family=family,style=4))
    return list({row["prompt"]:row for row in rows}.values())
