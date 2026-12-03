"""Manual checkpoint training and matched grounding trials."""
import argparse
import hashlib
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

import fresh_corpus as corpus
from lab import assign, balanced, collate, evaluate, grad, load, losses, pack, read, save_json, scalar_loss, vparam

ROUTE={"route","joint","shifted","distill","strong_route","strong_shift","strong_joint",
       "strong_joint_shift","strong_joint_replay","strong_joint_anchor",
       "context_joint","context_dual","context_control","context_shift",
       "context_rich_joint","context_rich_margin","context_rich_sham","context_rich_ce",
       "context_rich_first","context_rich_first_sham",
       "context_rich_rollout","context_rich_gold","context_rich_stop",
       "context_rich_sequence","context_rich_reverse","context_rich_route_sham",
       "context_rich_pair_worst","context_rich_pair_mean","context_rich_selector_ce",
       "context_rich_selector_route","context_rich_selector_shift","context_rich_selector_margin",
       "context_rich_selector_cue","context_rich_selector_cue_sham","context_rich_selector_cue_only",
       "context_rich_selector_relay","context_rich_selector_relay_key","context_rich_selector_relay_sham",
       "context_rich_selector_geometry","context_rich_selector_geometry_sham","context_rich_selector_geometry_keys",
       "context_rich_selector_bridge","context_rich_selector_bridge_control"}

def indices(rows,shifted=False):
    examples,receivers,sources=[],[],[]
    for i,row in enumerate(rows):
        if row.get("style")!=6:
            continue
        for j in range(len(row["referent"])):
            end=len(row["prompt"])-1
            src=row["source"]+j
            if shifted:
                src=(src+end//2)%(end+1)
            examples.append(i)
            receivers.append(end+j)
            sources.append(src)
    return examples,receivers,sources

def oracle_edit(examples,receivers,sources,head):
    def edit(layer,where,a,v):
        if where!="routing":
            return a
        if layer!=head[0]:
            return a,v
        aligned=a.clone()
        aligned[examples,head[1],receivers]=0
        aligned[examples,head[1],receivers,sources]=1
        return aligned,v
    return edit

def rollout_loss(model,rows,supplied):
    rows=[r for r in rows if r.get("style")==6]
    x,y,pos=collate(rows)
    targets=[len(r["answer"])+1 for r in rows]
    terms=[]
    for step in range(max(targets)):
        use=[i for i,length in enumerate(targets) if step<length]
        t=(pos[use]+step).tolist()
        cutoff=max(t)+1
        logits=model(x[:,:cutoff])[use,t]
        correct=y[use,t]
        terms.append(F.cross_entropy(logits,correct,reduction="sum"))
        if not supplied and step+1<max(targets):
            # Recurrent input history stays detached; gradients supervise the
            # next token on the prefix produced by the current model.
            grow=[j for j,i in enumerate(use) if step+1<targets[i]]
            pred=logits.argmax(-1)
            x=x.clone()
            x[[use[j] for j in grow],[t[j]+1 for j in grow]]=pred[grow]
    return torch.stack(terms).sum()/sum(targets)

def objective(model,rows,arm,head):
    x,y,_=collate(rows)
    traces=[{},{}] if arm in ROUTE else None
    z=model(x,traces)
    i,t,s=indices(rows,arm in ("shifted","strong_shift","strong_joint_shift"))
    loss=F.cross_entropy(z.transpose(1,2),y,reduction="none")
    weight=(y!=-100).float()
    weight[i,t]+=2
    main=(loss*weight).sum()/weight.sum()
    if traces is None:
        return main
    if arm.startswith("context_rich_"):
        suffix=arm.removeprefix("context_rich_")
        if suffix.startswith("selector_"):
            method=suffix.removeprefix("selector_")
            if method=="ce":
                return main
            marked={j for j,row in enumerate(rows) if row.get("selector")}
            ii,tt,ss=[list(values) for values in zip(*[(j,k,r) for j,k,r in zip(i,t,s) if j in marked])]
            attention=traces[1]["a"][:,2]
            other=[rows[j]["prompt"].index("["+rows[j]["foil"]+"]")+1+
                  send-rows[j]["source"] for j,send in zip(ii,ss)]
            target=other if method=="shift" else ss
            route=attention[ii,tt,target].clamp_min(1e-10).log()
            main=main-0.7*route.mean()
            if method.startswith("cue") or method.startswith("relay"):
                selected=sorted(marked)
                ends=[len(rows[j]["prompt"])-1 for j in selected]
                cue=[max(rows[j]["prompt"].rfind("."),rows[j]["prompt"].rfind("?"))-1 for j in selected]
                labels=[rows[j]["source"] for j in selected]
                query=traces[1]["q"][:,2]
                key=traces[1]["k"][selected,2]
                mask=torch.arange(x.shape[1])[None,:]>torch.tensor(cue)[:,None]
                origin=query[selected,cue]
                if method=="cue_sham":
                    origin=origin[torch.arange(len(selected))^1]
                mentor=(torch.einsum("bd,btd->bt",origin,key)/4).masked_fill(mask,-1e4)
                pupil=(torch.einsum("bd,btd->bt",query[selected,ends],key)/4).masked_fill(mask,-1e4)
                main=main+0.45*F.cross_entropy(mentor,torch.tensor(labels))
                if method in ("cue","cue_sham"):
                    main=main+0.30*F.kl_div(pupil.log_softmax(-1),mentor.detach().softmax(-1),reduction="batchmean")
                if method.startswith("relay"):
                    relay=traces[0]["a"][:,3]
                    sham=method=="relay_sham"
                    send=[rows[j]["foil_role_end"] for j in selected] if sham else cue
                    supervision=[relay[selected,ends,send]]
                    if method!="relay":
                        for position,anchor in (("source","role_end"),("foil_source","foil_role_end")):
                            send=[max(0,rows[j][anchor]-4) if sham else rows[j][anchor] for j in selected]
                            receive=[rows[j][position] for j in selected]
                            supervision.append(relay[selected,receive,send])
                    main=main-0.45*torch.cat(supervision).clamp_min(1e-10).log().mean()
            if method.startswith("geometry"):
                # The latent cue is defined in the existing key coordinates.
                # Supply it as an auxiliary reference during training only.
                selected=sorted(marked)
                head=traces[1]
                key=head["k"][:,2]
                query=head["q"][:,2]
                good=[rows[j]["role_end"] for j in selected]
                bad=[rows[j]["foil_role_end"] for j in selected]
                if method.endswith("sham"):
                    good,bad=bad,good
                gold=F.normalize(key[selected,good].detach(),dim=-1)
                foil_reference=F.normalize(key[selected,bad].detach(),dim=-1)
                ends=[len(rows[j]["prompt"])-1 for j in selected]
                starts=[rows[j]["source"] for j in selected]
                sender=F.normalize(key[selected,starts],dim=-1)
                sender_gap=((gold-foil_reference)*sender).sum(-1)
                components=[F.softplus(-3*sender_gap).mean()]
                if not method.endswith("keys"):
                    receiver=F.normalize(query[selected,ends],dim=-1)
                    receiver_gap=((gold-foil_reference)*receiver).sum(-1)
                    components.append(F.softplus(-3*receiver_gap).mean())
                main=main+0.6*torch.stack(components).mean()
            if method=="margin":
                foil=attention[ii,tt,other].clamp_min(1e-10).log()
                main=main+0.4*F.softplus(foil-route).mean()
            return main
        if suffix in ("ce","sequence","reverse"):
            if suffix=="ce":
                return main
            candidates=[r for r in rows if r.get("style")==6]
            foils=[dict(r,answer=r["foil"]+".") for r in candidates]
            lengths=[dict(r,answer=(r["referent"][:-1] if len(r["referent"])>1
                                            else 2*r["referent"])+".") for r in candidates]
            good,count,_=losses(model,candidates)
            wrong,wcount,_=losses(model,foils+lengths)
            advantage=wrong/wcount-(good/count).repeat(2)
            sign=-1 if suffix=="reverse" else 1
            return main+0.4*F.softplus(-sign*advantage).mean()
        eligible=[j for j,row in enumerate(rows) if row.get("style")==6]
        offsets={j:len(rows[j]["prompt"])-1 for j in eligible}
        first=[k for k,(j,n) in enumerate(zip(i,t)) if offsets[j]==n]
        if suffix.startswith("first"):
            i,t,s=([items[k] for k in first] for items in (i,t,s))
        if suffix.endswith("sham"):
            s=[(p+offsets[j]//2)%(offsets[j]+1) for j,p in zip(i,s)]
        layer,h=1,2
        route=traces[layer]["a"][i,h,t,s]
        main=main-0.70*route.clamp_min(1e-10).log().mean()
        forced=model(x,edit=oracle_edit(i,t,s,(layer,h)))
        main=main+0.35*F.cross_entropy(forced[i,t],y[i,t])
        if suffix=="stop":
            fresh=[j for j,r in enumerate(rows) if r.get("style")==6]
            terminals=[offsets[j]+len(rows[j]["answer"]) for j in fresh]
            main=main+0.2*F.cross_entropy(z[fresh,terminals],y[fresh,terminals])
        if suffix in ("rollout","gold"):
            main=main+0.35*rollout_loss(model,rows,supplied=suffix=="gold")
        if suffix.startswith("pair_"):
            source_losses={}
            for j,row in enumerate(rows):
                if row.get("role_switch"):
                    foil=row["prompt"].index("["+row["foil"]+"]")+1
                    pos=len(row["prompt"])-1
                    terms=[]
                    for offset in range(len(row["referent"])):
                        w=traces[layer]["a"][j,h,pos+offset]
                        ratio=w[row["source"]+offset].clamp_min(1e-10).log()-w[foil+offset].clamp_min(1e-10).log()
                        terms.append(F.softplus(-ratio))
                    source_losses[j]=torch.stack(terms).mean()
            pair_losses=[torch.stack((left,source_losses[j+1])) for j,left in source_losses.items() if j%2==0]
            score=torch.stack(pair_losses)
            main=main+0.4*(score.max(-1).values if suffix.endswith("worst") else score.mean(-1)).mean()
        if suffix in ("margin","stop","rollout","gold","route_sham"):
            # Use only counterfactuals whose foil appears in its own bracket.
            target_log=[]; foil_log=[]
            true_s=indices(rows)[2] if suffix=="route_sham" else s
            for j,receive,send in zip(i,t,true_s):
                foil=rows[j]["prompt"].find("["+rows[j]["foil"]+"]")
                if foil>=0:
                    shift=send-rows[j]["source"]
                    target_log.append(traces[layer]["a"][j,h,receive,send])
                    foil_log.append(traces[layer]["a"][j,h,receive,foil+1+shift])
            if target_log:
                delta=torch.stack(target_log).clamp_min(1e-10).log()-torch.stack(foil_log).clamp_min(1e-10).log()
                main=main+0.4*F.softplus(delta if suffix=="route_sham" else -delta).mean()
        return main
    if arm.startswith("context_"):
        # Training-only supervision. At test time the model receives prompt bytes alone.
        paths=[((1,2),arm=="context_shift")] if arm!="context_control" else [(head,False)]
        if arm in ("context_dual","context_shift"):
            paths.append((head,False))
        for (layer,h),shifted in paths:
            _,_,src=indices(rows,shifted)
            route=traces[layer]["a"][i,h,t,src]
            forced=model(x,edit=oracle_edit(i,t,src,(layer,h)))
            main=main+(-0.70*route.clamp_min(1e-10).log().mean()
                       +0.35*F.cross_entropy(forced[i,t],y[i,t]))/len(paths)
        return main
    l,h=head
    a=traces[l]["a"][i,h,t,s]
    main=main-(0.70 if arm.startswith("strong_") else 0.16)*a.clamp_min(1e-10).log().mean()
    if arm not in ("route","strong_route","strong_shift"):
        q=model(x,edit=oracle_edit(i,t,s,head))
        main=main+0.35*F.cross_entropy(q[i,t],y[i,t])
        if arm=="distill":
            teacher=q[i,t].detach().softmax(-1)
            main=main+0.35*F.kl_div(z[i,t].log_softmax(-1),teacher,reduction="batchmean")
    return main

def state_fingerprint(model,opt,state):
    h=hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().numpy().tobytes())
    for key,slots in opt.state_dict()["state"].items():
        h.update(str(key).encode())
        for name,value in sorted(slots.items()):
            h.update(name.encode())
            h.update(value.numpy().tobytes())
    h.update(state["rng"].numpy().tobytes())
    return h.hexdigest()

@torch.no_grad()
def native_panel(model,split):
    pairs=corpus.panel(split)
    rows=[r for pair in pairs for r in pair]
    native=evaluate(model,rows,generate=True)
    x,y,_=collate(rows)
    trace=[{},{}]
    z=model(x,trace)
    i,t,s=indices(rows)
    logits=z[i,t]
    labels=y[i,t]
    mx=trace[0]["a"][i,:,t].argmax(-1)
    route_acc=(mx==torch.tensor(s)[:,None]).float().mean(0).tolist()
    l,n,_=losses(model,rows)
    swapped=[dict(row,answer=rows[j^1]["answer"]) for j,row in enumerate(rows)]
    q,m,_=losses(model,swapped)
    preference=q/m-l/n
    results={r["prompt"]:r for r in native["examples"]}
    by_length=defaultdict(lambda:[0,0,0])
    hits=[]
    for row in rows:
        reply=results[row["prompt"]]["generated"]
        def found(code):
            return bool(re.search(r"(?<![a-z0-9])"+re.escape(code)+r"(?![a-z0-9])",reply))
        hit=found(row["referent"]) and not found(row["foil"])
        hits.append(hit)
        bucket=by_length[len(row["referent"])]
        bucket[0]+=int(hit)
        bucket[1]+=int(results[row["prompt"]]["exact"])
        bucket[2]+=1
    return dict(rows=len(rows),exact=native["exact"],hits=sum(hits),
        both=sum(hits[i] and hits[i+1] for i in range(0,len(hits),2)),by_length=dict(by_length),
        entity_nll=float(F.cross_entropy(logits,labels)),entity_bytes=len(labels),
        entity_correct=int((logits.argmax(-1)==labels).sum()),
        forced_joint_preference=int(((preference[::2]>0)&(preference[1::2]>0)).sum()),
        source_argmax_rate_block0=route_acc,examples=native["examples"])

@torch.no_grad()
def transplant_reader(model,step,sham):
    """Fit a second-block value map to the first-block reader's source representation."""
    rng=random.Random(1946+step)
    form=("retrieve","Barcode notation lists [{a}]. Which value is listed?")
    rows=[]
    for token in corpus.ALPHABET:
        for length in (1,2,3):
            suffix="" if length==1 else rng.choice(corpus.POOLS[length])[1:]
            value=token+suffix
            while len(value)>1 and value not in corpus.POOLS[length]:
                value=token+rng.choice(corpus.POOLS[length])[1:]
            rows.append(corpus.render(form,value,value))
    x,_,_=collate(rows)
    trace=[{},{}]
    model(x,trace)
    i,_,src=indices(rows)
    z=trace[1]["z"][i,src].double()
    z=torch.cat((z,torch.ones(len(z),1,dtype=z.dtype)),dim=1)
    desired=trace[0]["v"][i,2,src].double()
    if sham:
        desired=desired.roll(23,0)
    dims=slice(32,48)
    receiver=model.blocks[1].v
    current=torch.cat((receiver.weight[dims],receiver.bias[dims,None]),dim=1).double()
    gram=z.T@z
    ridge=0.02*float(gram.trace())/len(gram)
    fitted=torch.linalg.solve(gram+ridge*torch.eye(len(gram),dtype=gram.dtype),
                             z.T@(desired-z@current.T)).T
    dv=fitted.float()*(0.35/fitted.norm().clamp_min(1e-20))
    receiver.weight[dims].add_(dv[:,:-1])
    receiver.bias[dims].add_(dv[:,-1])
    output=model.blocks[1].o.weight[:,dims]
    difference=model.blocks[0].o.weight[:,dims]-output
    output.add_(difference*(0.45/difference.norm().clamp_min(1e-20)))
    return {"fit_rows":len(rows),"v_displacement":float(dv.norm()),"o_displacement":0.45,
            "shuffled_target":sham,"fit_prompts":[r["prompt"] for r in rows]}

def sprint(model,opt,step,arm,updates,stage,head):
    rng=random.Random(76421+step)
    replay_rng=random.Random(157201+step)
    original=read("train")
    stamp=time.process_time()
    trace=[]
    exposure=[]
    initial=vparam(model)
    lrs=[g["lr"] for g in opt.param_groups]
    behavior=arm.removeprefix("half_")
    balanced_bytes=behavior in ("byte_balance","byte_balance_margin")
    if balanced_bytes:
        behavior="context_rich_ce" if behavior=="byte_balance" else "context_rich_margin"
    isolated=behavior.startswith("qk_isolate_")
    snapshots=None
    if isolated:
        # Only the query and key parameters of the contextual reader can move.
        behavior={"qk_isolate_true":"context_rich_margin",
                  "qk_isolate_sham":"context_rich_route_sham",
                  "qk_isolate_ce":"context_rich_ce"}[behavior]
        block=model.blocks[1]
        editable={block.q.weight,block.q.bias,block.k.weight,block.k.bias}
        snapshots=[]
        for p in model.parameters():
            mask=torch.ones_like(p,dtype=torch.bool)
            if p in editable:
                mask[32:48]=False
            state=opt.state[p]
            snapshots.append((p,mask,p.detach().clone(),{
                name:v.detach().clone() for name,v in state.items() if name in ("exp_avg","exp_avg_sq","step")
            }))
    project=behavior in ("retain_project","retain_sham","fit_project","fit_sham")
    guard_rng=random.Random(670021+step)
    fit=read("fit") if behavior.startswith("fit_") else None
    projection_trace=[]
    if project:
        behavior="context_rich_ce"
    repair=None
    if behavior in ("selector_edit","selector_edit_sham"):
        from fit_router import edit_router
        repair=edit_router(model,step,behavior=="selector_edit_sham")
        behavior="context_rich_selector_cue_only"
    if behavior in ("transplant_reader","transplant_sham"):
        repair=transplant_reader(model,step,behavior=="transplant_sham")
        behavior="context_joint"
    if arm.startswith("half_"):
        for group in opt.param_groups:
            group["lr"]*=0.5
    reference=load(Path("evidence/step-400/parent.pt"))[0] if behavior=="strong_joint_anchor" or behavior.startswith("context_") else None
    for _ in range(updates):
        def generate():
            pairs=corpus.train_pairs(rng,stage)
            if behavior.startswith("context_rich_selector_"):
                from selector_data import selector_groups
                groups=selector_groups(rng,"train")
                chosen=[rng.choice(groups[j:j+4]) for j in range(0,len(groups),4)]
                chosen.append(rng.choice(groups))
                for group in chosen:
                    marked=[dict(r,selector=True) for r in group]
                    if behavior in ("context_rich_selector_bridge","context_rich_selector_bridge_control") and rng.random()<0.5:
                        shortened=behavior=="context_rich_selector_bridge"
                        suffix=" " if shortened else ".\nA:  "
                        marked=[dict(r,prompt=r["prompt"].removesuffix(".\nA: ").removesuffix("?\nA: ")+suffix)
                                for r in marked]
                    pairs.extend((marked[:2],marked[2:]))
            elif behavior.startswith("context_"):
                pairs+=(corpus.rich_role_pairs(rng) if behavior.startswith("context_rich_")
                        else corpus.role_train_pairs(rng))
            return pairs
        pairs=generate()
        if balanced_bytes:
            def imbalance(batch):
                hist=[0]*len(corpus.ALPHABET)
                for pair in batch:
                    for row in pair:
                        for byte in row["referent"]:
                            hist[corpus.ALPHABET.index(byte)]+=1
                n=sum(hist)
                return sum((v/n-1/len(hist))**2 for v in hist)
            pairs=min([pairs]+[generate() for _ in range(11)],key=imbalance)
        rows=[r for pair in pairs for r in pair]
        replay=balanced(original,1,replay_rng)
        opt.zero_grad(set_to_none=True)
        if project:
            before=vparam(model)
            guard=balanced(fit,1,guard_rng) if fit is not None else replay
            legacy_grad=grad(scalar_loss(model,guard),model.parameters()).detach()
        loss=objective(model,rows+replay,behavior,head)
        if behavior in ("replay","strong_joint_replay"):
            loss=0.75*loss+0.25*scalar_loss(model,replay)
        if reference is not None:
            x,y,_=collate(replay)
            with torch.no_grad():
                old=reference(x)[y!=-100].softmax(-1)
            current=model(x)[y!=-100].log_softmax(-1)
            loss=0.75*loss+0.25*F.kl_div(current,old,reduction="batchmean")
        if not torch.isfinite(loss):
            raise ArithmeticError("Non-finite loss")
        loss.backward()
        g=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        if snapshots is not None:
            for p,mask,_,_ in snapshots:
                p.grad[mask]=0
        opt.step()
        if snapshots is not None:
            with torch.no_grad():
                for p,mask,frozen_weight,initial_slots in snapshots:
                    p[mask]=frozen_weight[mask]
                    for name,entry in initial_slots.items():
                        if name=="step":
                            if mask.all():
                                opt.state[p][name].copy_(entry)
                        else:
                            opt.state[p][name][mask]=entry[mask]
        if project:
            after=vparam(model)
            delta=after-before
            direction=legacy_grad/legacy_grad.norm().clamp_min(1e-20)
            signed=float(delta@direction)
            correction=max(0.,signed)
            if arm.endswith("_sham"):
                sham=direction.roll(137)
                sham=sham-(sham@direction)*direction
                direction=sham/sham.norm().clamp_min(1e-20)
            if correction:
                assign(model,after-correction*direction)
            actual=vparam(model)-before
            projection_trace.append(dict(signed_before=signed,signed_after=float(
                actual@legacy_grad/legacy_grad.norm().clamp_min(1e-20)),correction_norm=correction))
        trace.append([float(loss.detach()),float(g)])
        exposure.append([dict(prompt=r["prompt"],answer=r["answer"],family=r["family"]) for r in rows+replay])
    for group,lr in zip(opt.param_groups,lrs):
        group["lr"]=lr
    return dict(arm=arm,stage=stage,step=step,accepted_updates=updates,head=head,
                train_cpu_s=time.process_time()-stamp,loss_and_grad_norm=trace,
                displacement=float((vparam(model)-initial).norm()),exposure=exposure,repair=repair,projection_trace=projection_trace,
                isolated_qk=isolated)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("probe","trial","accept","sealed"))
    p.add_argument("step",type=int)
    p.add_argument("--arm",default="plain")
    p.add_argument("--stage",default="atomic",choices=("atomic","mixed","span"))
    p.add_argument("--updates",type=int,default=25)
    p.add_argument("--head",nargs=2,type=int,default=(0,2))
    args=p.parse_args()
    d=Path(f"evidence/step-{args.step:03d}")
    model,opt,state=load(d/"parent.pt")
    assert state["step"]==args.step
    if args.action in ("probe","sealed"):
        split="dev" if args.action=="probe" else "test"
        save_json(d/f"fresh_{split}.json",native_panel(model,split))
        return
    updates=25 if args.action=="accept" else args.updates
    result=sprint(model,opt,args.step,args.arm,updates,args.stage,tuple(args.head))
    if args.action=="trial":
        tag=f"fresh-{args.arm}-{args.stage}-h{''.join(map(str,args.head))}-{updates}"
        save_json(d/f"{tag}.json",result|{"dev":native_panel(model,"dev")})
        pack(d/f"{tag}.pt",model,opt,args.step+updates,state["history"]+[result])
    else:
        target=Path(f"evidence/step-{args.step+25:03d}")
        target.mkdir(exist_ok=False)
        pack(target/"parent.pt",model,opt,args.step+25,state["history"]+[result])
        loaded=load(target/"parent.pt")
        digest=state_fingerprint(*loaded)
        assert digest==state_fingerprint(model,opt,loaded[2])
        save_json(target/"fresh_sprint.json",result|{"state_sha256":digest})

if __name__=="__main__":
    main()
