"""Counterfactual copy curriculum. Partitions share bytes but not longer values."""
import itertools
import random

ALPHABET="bdfgjkqvwxyz"
TRAIN=(
    ("retrieve", "Read the label [{a}]."),
    ("retrieve", "The code is [{a}]. Repeat the code."),
    ("retrieve", "Please copy [{a}] from this note."),
    ("bind", "Left [{a}], right [{b}]. Read left."),
    ("bind", "Left [{b}], right [{a}]. Read right."),
    ("bind", "Red [{b}], blue [{a}]. What is blue?"),
    ("correct", "Use [{b}].\nA: Okay.\nU: Change it to [{a}]. Which now?"),
    ("correct", "The first code [{b}] was wrong. Use [{a}]. Repeat the new code."),
    ("compose", "The key is in box [{a}]. The bag is in box [{b}]. Where is the key?"),
)
DEV=(
    ("retrieve", "What does this label show? [{a}]"),
    ("retrieve", "This ticket reads [{a}]. Give me its code."),
    ("bind", "Tag for Eve [{a}]. Tag for Tom [{b}]. Which tag is Eve's?"),
    ("bind", "Tag for Eve [{b}]. Tag for Tom [{a}]. Which tag is Tom's?"),
    ("correct", "I asked for [{b}].\nA: I noted it.\nU: Now write [{a}]. Which code applies?"),
    ("compose", "The coin sits in pouch [{b}]. The key sits in pouch [{a}]. Name the key's pouch."),
)
TEST=(
    ("retrieve", "I can see the badge number [{a}]. Which number can I see?"),
    ("bind", "Ana chose [{b}] and Lou picked [{a}]. Tell me Lou's choice."),
    ("correct", "Please note [{b}].\nA: Noted.\nU: Drop that. The replacement is [{a}]. What should I keep?"),
    ("compose", "The marble is in bin [{a}], the screw in bin [{b}]. Give the marble's bin."),
)

def value_pool(length,split):
    group={"dev":0,"test":1}
    values=[]
    for letters in itertools.product(ALPHABET,repeat=length):
        if length==1:
            values.append("".join(letters))
            continue
        i,j=map(ALPHABET.index,letters[:2])
        k=(i+2*j)%5
        if (k>1 if split=="train" else k==group[split]):
            values.append("".join(letters))
    return values

def render(form,a,b):
    family,pattern=form
    pre=pattern.split("{a}",1)[0].format(b=b)
    prompt="U: "+pattern.format(a=a,b=b)+"\nA: "
    return dict(prompt=prompt,answer=a+".",family=family,referent=a,foil=b,source=3+len(pre),style=6)

def panel(split="dev"):
    rng=random.Random(6363 if split=="dev" else 18443)
    pairs=[]
    for form in DEV if split=="dev" else TEST:
        for length in (1,2,3):
            pool=value_pool(length,split)
            for a,b in zip(*(iter(rng.sample(pool,4)),)*2):
                pairs.append((render(form,a,b),render(form,b,a)))
    assert len({r["prompt"] for pair in pairs for r in pair})==2*len(pairs)
    return pairs

POOLS={n:value_pool(n,"train") for n in (1,2,3)}

def train_pairs(rng,stage):
    lengths={"atomic":[1,1,1,1,2],"mixed":[1,1,2,2,3],"span":[1,2,2,3,3]}[stage]
    pairs=[]
    for form in TRAIN:
        for _ in range(2):
            n=rng.choice(lengths)
            a,b=rng.sample(POOLS[n],2)
            pairs.append((render(form,a,b),render(form,b,a)))
    return pairs

def role_train_pairs(rng):
    """Vary the query while keeping both source spans and their positions fixed."""
    formats=(
        ("bind","Mark A [{a}]. Mark B [{b}]. What is A?","Mark A [{b}]. Mark B [{a}]. What is B?"),
        ("correct","Pending [{a}]. Revised [{b}]. Read version 1.","Pending [{b}]. Revised [{a}]. Read version 2."),
    )
    pairs=[]
    for family,left,right in formats:
        for _ in range(4):
            a,b=rng.sample(POOLS[rng.choice((1,2,3))],2)
            pairs.append((render((family,left),a,b),render((family,right),b,a)))
    return pairs

RICH_ROLE_FORMS=(
    ("bind","I wrote [{a}] on card X and [{b}] on card Y. Read card X.",
            "I wrote [{b}] on card X and [{a}] on card Y. Read card Y."),
    ("bind","Nia's band is [{a}]. Sol's band is [{b}]. Name Nia's band.",
            "Nia's band is [{b}]. Sol's band is [{a}]. Name Sol's band."),
    ("correct","First plan [{a}], later plan [{b}]. Repeat plan one.",
               "First plan [{b}], later plan [{a}]. Repeat plan two."),
    ("compose","Map is in box [{a}]. Note is in box [{b}]. Which box holds the map?",
               "Map is in box [{b}]. Note is in box [{a}]. Which box holds the note."),
)

def rich_role_pairs(rng):
    pairs=[]
    for family,left,right in RICH_ROLE_FORMS:
        for _ in range(2):
            a,b=rng.sample(POOLS[rng.choice((1,2,2,3))],2)
            pair=(render((family,left),a,b),render((family,right),b,a))
            # All labels refer to actual prompt spans. Adding the same preface to
            # both prompts preserves the counterfactual.
            preface=rng.choice(("","Quick note. ","Please listen. "))
            enriched=[]
            for row in pair:
                p=row["prompt"]
                n=p.index("U: ")+3
                q=dict(row,prompt=p[:n]+preface+p[n:],source=row["source"]+len(preface),role_switch=True)
                assert len(q["prompt"]+q["answer"])<128
                enriched.append(q)
            pairs.append(tuple(enriched))
    return pairs
