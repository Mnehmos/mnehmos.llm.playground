"""Counterbalanced grounding examples and a separate development panel."""
import json
import random
import re
import sys
from pathlib import Path

TRAIN_FORMS = (
    ("retrieve", "The gate code is {a}. What's the gate code?", "{a}."),
    ("retrieve", "I wrote {a} on the yellow card. What did I write?", "You wrote {a}."),
    ("bind", "Lee's marker says {a}; Jo's says {b}. Read Lee's marker.", "It says {a}."),
    ("bind", "Lee's marker says {b}; Jo's says {a}. Read Jo's marker.", "It says {a}."),
    ("correct", "My code was {b}.\nA: Okay.\nU: It changed to {a}. What's the current code?", "It's {a}."),
    ("correct", "I said {b}.\nA: Got it.\nU: I meant {a}. What did I mean?", "You meant {a}."),
    ("compose", "The box holds the slip. The slip reads {a}. What's written on the slip?", "It reads {a}."),
    ("compose", "The cup is in the bin. The bin is labeled {a}. Which bin holds the cup?", "The bin labeled {a}."),
    ("retrieve", "I'll be beside the {a}. Where should we meet?", "Beside the {a}."),
    ("bind", "Ren took the {a}. Pia took the {b}. What did Ren take?", "The {a}."),
    ("correct", "Use the {b}.\nA: Okay.\nU: Switch to the {a}. Which should I use?", "The {a}."),
    ("compose", "The map is in my bag. My bag sits by the {a}. Where is the map?", "By the {a}."),
)
DEV_FORMS = (
    ("retrieve", "My ticket shows {a}. Can you read the number on it?", "{a}."),
    ("bind", "Kit got tag {b} and Sam got tag {a}. Which tag belongs to Sam?", "Tag {a}."),
    ("correct", "I wrote {b} before.\nA: Okay.\nU: Replace it with {a}. What should it say?", "It should say {a}."),
    ("compose", "Look for the sticker on the crate. The sticker says {a}. Read it aloud.", "It says {a}."),
)
FAMILIES=("retrieve","bind","correct","compose")

def render(form, a, b):
    family,text,answer=form
    return dict(family=family,prompt="U: "+text.format(a=a,b=b)+"\nA: ",
                answer=answer.format(a=a,b=b),referent=a,style=5,
                source=3+len(text.split("{a}",1)[0].format(b=b)))

def training_pairs(rng, width, covered=False):
    alphabet = ("abcdefghijklmnopqrstuvwxyz0123456789" if covered else
                "abcdfghijklmnpqrtvwxyz234567")
    heldout={row["referent"] for row in panel()} if covered else set()
    words = {
        "retrieve": "shed porch barn loft desk yard hall den".split(),
        "bind": "cup scarf tray mug bowl hat book pen".split(),
        "correct": "shed porch barn loft desk yard hall den".split(),
        "compose": "shed porch barn loft desk yard hall den".split(),
    }
    pairs=[]
    for family in FAMILIES:
        for _ in range(width):
            candidates=[(i,f) for i,f in enumerate(TRAIN_FORMS) if f[0]==family]
            i,form=rng.choice(candidates)
            if i>=8:
                a,b=rng.sample(words[family],2)
            else:
                length=rng.choice((2,3,4))
                a,b=("".join(rng.choices(alphabet,k=length)) for _ in range(2))
                while a==b or a in b or b in a or a in heldout or b in heldout:
                    if a in heldout:
                        a="".join(rng.choices(alphabet,k=length))
                    b="".join(rng.choices(alphabet,k=length))
            pairs.append((render(form,a,b),render(form,b,a)))
    return pairs

BRIDGE_FORMS = (
    ("retrieve", "Read back the code on this card: {a}.", "{a}."),
    ("bind", "Left tag: {b}. Right tag: {a}. Read the right tag.", "{a}."),
    ("correct", "Replace {b} with {a}. Repeat the new value.", "{a}."),
    ("compose", "The key is in the slot labeled {a}. Which slot holds the key?", "{a}."),
)

def bridge_pairs(rng):
    alphabet="abcdefghijklmnopqrstuvwxyz0123456789"
    rows=[]
    for form in BRIDGE_FORMS:
        for length in (1,2):
            pairs=["".join(rng.choices(alphabet,k=length)) for _ in range(2)]
            while pairs[0]==pairs[1]:
                pairs[1]="".join(rng.choices(alphabet,k=length))
            a,b=pairs
            rows.append((render(form,a,b),render(form,b,a)))
    return rows

def concise_pairs(rng, pairs, fraction):
    result=[]
    for a,b in pairs:
        if rng.random()<fraction:
            a,b=(dict(row,answer=row["referent"]+".") for row in (a,b))
        result.append((a,b))
    return result

def native_prefix_loss(model, rows, x, y, logits):
    import torch
    # Teach continuation after one plausible wrong byte in the answer prefix.
    replacements=[]
    for i,row in enumerate(rows):
        if "source" not in row or len(row["referent"])<2:
            continue
        t=len(row["prompt"])-1+row["answer"].index(row["referent"])
        candidate=int(logits[i,t].detach().argmax())
        if candidate and 32<=candidate<127:
            replacements.append((i,t+1,candidate))
    altered=x.clone()
    follow=torch.full_like(y,-100)
    for i,t,candidate in replacements:
        altered[i,t]=candidate
        follow[i,t]=y[i,t]
    if not replacements:
        return logits.sum()*0
    return torch.nn.functional.cross_entropy(model(altered).transpose(1,2),follow)

def panel():
    rng=random.Random(90823)
    rows=[]
    for form in DEV_FORMS:
        for i in range(7):
            if i<4:
                a,b=("".join(rng.choices("eosuv0189",k=3)) for _ in range(2))
                if a==b:
                    b="u00" if a!="u00" else "u01"
            else:
                a,b=rng.sample(("beam","ramp","pier","trail","chair","rail"),2)
            rows.extend((render(form,a,b),render(form,b,a)))
    return rows

def measure(model, generate=True):
    import torch
    from lab import collate, evaluate
    rows=panel()
    x,y,_=collate(rows)
    mask=torch.zeros_like(x,dtype=torch.bool)
    for i,row in enumerate(rows):
        start=len(row["prompt"])-1+row["answer"].index(row["referent"])
        mask[i,start:start+len(row["referent"])]=True
    with torch.no_grad():
        logits=model(x)[mask]
        loss=float(torch.nn.functional.cross_entropy(logits,y[mask]))
        acc=float((logits.argmax(-1)==y[mask]).float().mean())
    result=dict(grounded_nll=loss,grounded_byte_accuracy=acc,n=len(rows))
    if generate:
        native=evaluate(model,rows,generate=True)
        outputs={row["prompt"]:row for row in native["examples"]}
        hits=[]
        for i,row in enumerate(rows):
            generation=outputs[row["prompt"]]["generated"]
            target,other=row["referent"],rows[i^1]["referent"]
            has=lambda term: bool(re.search(r"(?<![A-Za-z0-9])"+re.escape(term)+r"(?![A-Za-z0-9])",generation))
            hits.append(has(target) and not has(other))
        result.update(entity_hits=sum(hits),both=sum(hits[i] and hits[i+1] for i in range(0,len(rows),2)),exact=native["exact"],
                      examples=native["examples"])
    return result

def main(step):
    from lab import load, save_json
    d=Path(f"evidence/step-{step:03d}")
    checkpoint=d/"parent.pt"
    save_json(d/"transfer.json",measure(load(checkpoint)[0]))

if __name__=="__main__":
    main(int(sys.argv[1]))
