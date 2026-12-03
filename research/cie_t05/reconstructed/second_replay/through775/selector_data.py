"""Role-selector scaffold with crossed role queries and held-out names."""

from fresh_corpus import POOLS, render, value_pool
import random

TRAIN_NAMES=(("R","S"),("red","tan"),("fox","jay"),("pen","jar"),("one","two"),("desk","sill"))
DEV_NAMES=(("E","F"),("oak","elm"),("kite","drum"),("sun","fog"))

def selector_groups(rng, split):
    names=TRAIN_NAMES if split=="train" else DEV_NAMES
    patterns=(
        ("{left} [{a}], {right} [{b}]. Give {query}.",
         "At {left} I kept [{a}]. At {right} I kept [{b}]. Read {query}."),
        ("{left} = [{a}] and {right} = [{b}]. What is {query}?",
         "Label {left} reads [{a}]. Label {right} reads [{b}]. Which value matches {query}?"),
    )[split!="train"]
    groups=[]
    for n in (1,2,3):
        for j in range(4 if split=="train" else 6):
            l,r=rng.choice(names)
            a,b=rng.sample(POOLS[n] if split=="train" else value_pool(n,"dev"),2)
            fmt=patterns[j%len(patterns)]
            # Vary the context order independently of which role is queried.
            if j%2:
                l,r=r,l
            def format_query(left,right,query,swap):
                f=fmt.format(left=left,right=right,query=query,
                             a="{b}" if swap else "{a}",b="{a}" if swap else "{b}")
                return ("bind",f)
            group=(
                render(format_query(l,r,l,False),a,b),
                render(format_query(l,r,r,True),b,a),
                render(format_query(r,l,l,True),a,b),
                render(format_query(r,l,r,False),b,a),
            )
            annotated=[]
            for row,role,foil in zip(group,(l,r,l,r),(r,l,r,l),strict=True):
                prompt=row["prompt"]
                fs=prompt.index("["+row["foil"]+"]")+1
                sr=prompt.rfind(role,0,row["source"])+len(role)-1
                fr=prompt.rfind(foil,0,fs)+len(foil)-1
                assert prompt[sr-len(role)+1:sr+1]==role
                assert prompt[fr-len(foil)+1:fr+1]==foil
                annotated.append(dict(row,role_end=sr,foil_role_end=fr,foil_source=fs))
            groups.append(tuple(annotated))
    return groups

def training_pairs(rng):
    return [pair for g in selector_groups(rng,"train") for pair in (g[:2],g[2:])]

def development_groups():
    return selector_groups(random.Random(633508),"dev")
