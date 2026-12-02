"""Measurements and explicitly selected experiments. No automatic promotion."""
import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from corpus import FAMILIES, contrasts
from model import initialize, LR, SEED, W, optimizer

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

def read(split):
    return [json.loads(line) for line in Path(f"corpus-v1/{split}.jsonl").read_text().splitlines()]

def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")

def balanced(rows, n, rng):
    return [rng.choice([row for row in rows if row["family"] == f]) for f in FAMILIES for _ in range(n)]

def collate(rows):
    encoded = [list((r["prompt"] + r["answer"]).encode("ascii")) + [0] for r in rows]
    width = max(map(len, encoded)) - 1
    x = torch.zeros(len(rows), width, dtype=torch.long)
    y = torch.full_like(x, -100)
    positions = []
    for i, (e, row) in enumerate(zip(encoded, rows)):
        start = len(row["prompt"]) - 1
        x[i, :len(e)-1] = torch.tensor(e[:-1])
        y[i, start:len(e)-1] = torch.tensor(e[start+1:])
        positions.append(start)
    return x, y, torch.tensor(positions)

def losses(model, rows, traces=None, edit=None):
    x, y, _ = collate(rows)
    logits = model(x, traces, edit)
    length = (y != -100).sum(1)
    ce = F.cross_entropy(logits.transpose(1,2), y, reduction="none")
    correct = ((logits.argmax(-1) == y) & (y != -100)).sum(1)
    return ce.sum(1), length, correct

@torch.no_grad()
def evaluate(model, rows, edit=None, generate=False):
    ce, lens, acc = losses(model, rows, edit=edit)
    result = {"nll": float(ce.sum()/lens.sum()), "byte_accuracy": float(acc.sum()/lens.sum()), "families": {}}
    for family in FAMILIES:
        i = [j for j, r in enumerate(rows) if r["family"] == family]
        if i:
            result["families"][family] = float(ce[i].sum()/lens[i].sum())
    if generate:
        examples = []
        groups = {}
        for row in rows:
            groups.setdefault(len(row["prompt"]), []).append(row)
        for chunk in groups.values():
            n = len(chunk)
            prefix = torch.tensor([list(row["prompt"].encode("ascii")) for row in chunk])
            outputs = [[] for _ in chunk]
            done = torch.zeros(n, dtype=torch.bool)
            for _ in range(min(32, 129-prefix.shape[1])):
                nxt = model(prefix)[:, -1].argmax(-1)
                for i, token in enumerate(nxt.tolist()):
                    if token != 0 and not done[i]:
                        outputs[i].append(token)
                done |= nxt == 0
                if done.all():
                    break
                prefix = torch.cat([prefix, nxt[:, None]], 1)
            for row, out, eos in zip(chunk, outputs, done.tolist()):
                predicted = bytes(out).decode("ascii")
                examples.append(dict(row, generated=predicted, eos=eos,
                                     exact=predicted == row["answer"] and eos))
        result["exact"] = sum(e["exact"] for e in examples)
        result["examples"] = examples
    return result

def grad(loss, parameters):
    return parameters_to_vector(torch.autograd.grad(loss, parameters))

def vparam(model):
    return parameters_to_vector(model.parameters()).detach().clone()

def assign(model, vec):
    with torch.no_grad():
        vector_to_parameters(vec.detach().clone(), model.parameters())

def set_grads(params, vec):
    offset = 0
    for p in params:
        p.grad = vec[offset:offset+p.numel()].reshape_as(p).clone()
        offset += p.numel()

def spectrum(x):
    s = torch.linalg.svdvals(x.double())
    p = s.square()/s.square().sum().clamp_min(1e-30)
    return dict(s=s.tolist(), numerical=int((s>s[0]*1e-5).sum()),
                effective=float(torch.exp(-(p*p.clamp_min(1e-30).log()).sum())))

def basis(x, k):
    return torch.linalg.svd(x.double(), full_matrices=False).Vh[:k].T.float()

def angles(p, q):
    return torch.rad2deg(torch.linalg.svdvals(p.T @ q).clamp(0,1).acos()).tolist()

def centered(x):
    return x-x.mean(0,keepdim=True)

def select_rows(rows, kind):
    return [r for r in rows if (r["referent"] is not None) == (kind == "grounded")]

def objective_grads(model, rows):
    params = tuple(model.parameters())
    values = []
    for kind in ("grounded", "other"):
        ce, n, _ = losses(model, select_rows(rows, kind))
        values.append(grad(ce.sum()/n.sum(), params))
    return values

@torch.no_grad()
def geometry(model, rows):
    x, y, pos = collate(rows)
    traces = [{}, {}]
    i = torch.arange(len(rows))
    grounded = torch.tensor([r["referent"] is not None for r in rows])
    reverse = torch.tensor([list(r["referent"].encode("ascii"))[0] if r["referent"] else 0 for r in rows])
    out = model(x, traces)
    report = {}
    for l, (block, trace) in enumerate(zip(model.blocks, traces)):
        pathways = {}
        for k in ("z","attention","residual","ff"):
            pathways[k] = spectrum(centered(trace[k][i,pos]))
            pathways[k]["norm"] = float(trace[k][i,pos].norm(dim=-1).mean())
        layer = dict(pathways=pathways, heads={})
        report[str(l)] = layer
        for h in range(4):
            dims = slice(h*W,(h+1)*W)
            features = trace["h"][i,h,pos]
            p = basis(centered(features[grounded]),4)
            q = basis(centered(features[~grounded]),4)
            o = block.o.weight[:,dims]
            read = model.token.weight[reverse[grounded]] @ o
            prob = trace["a"][i,h,pos]
            realized = []
            for j, row in enumerate(rows):
                name = row["referent"]
                if name:
                    start = row["prompt"].rfind(name)
                    if start >= 0:
                        realized.append([float(prob[j,start:start+len(name)].sum()),len(name)/(int(pos[j])+1)])
            layer["heads"][str(h)] = {
                "activation": {k:spectrum(centered(trace[k][:,h].reshape(-1,W)[x.flatten()!=0])) for k in ("q","k","v","h")},
                "answer_state":spectrum(centered(features)),
                "projection": {k:spectrum(getattr(block,k).weight[dims]) for k in ("q","k","v")} | {"o":spectrum(o)},
                "principal_angles_deg":angles(p,q),
                "consumer_on_grounded_basis":spectrum(o@p),
                "direct_readout_norm":float(read.norm(dim=-1).mean()),
                "attention_entropy":float(-(prob*prob.clamp_min(1e-30).log()).sum(-1).mean()),
                "source_mass_vs_uniform":realized,
            }
    report["baseline_logit_std"] = float(out[y!=-100].std())
    return report, traces, pos

def pack(path, model, opt, step, history):
    torch.save(dict(step=step, model=model.state_dict(), optimizer=opt.state_dict(),
                    rng=torch.get_rng_state(), seed=SEED, history=history), path)

def load(path):
    state = torch.load(path, weights_only=True)
    model, opt = initialize()
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    return model,opt,state

def parse():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["init","audit","trial","train","sealed"])
    p.add_argument("--step",type=int,default=0)
    p.add_argument("--strategy",default="adam")
    p.add_argument("--head",nargs=2,type=int,default=(1,0))
    p.add_argument("--trial-updates",type=int,default=5)
    return p.parse_args()

def cosine(a,b):
    return float(F.cosine_similarity(a,b,dim=0))

def scalar_loss(model, rows, grounded_weight=0, boundary_weight=0):
    if not (grounded_weight or boundary_weight):
        ce,n,_ = losses(model, rows)
        return ce.sum()/n.sum()
    x,y,_ = collate(rows)
    weight = (y != -100).float()
    for i,row in enumerate(rows):
        start = len(row["prompt"])-1
        weight[i,start] += boundary_weight
        weight[i,start+len(row["answer"])] += boundary_weight
        token = row["referent"]
        if token:
            start = len(row["prompt"])-1+row["answer"].index(token)
            weight[i,start:start+len(token)] += grounded_weight
    ce = F.cross_entropy(model(x).transpose(1,2),y,reduction="none")
    return (ce*weight).sum()/weight.sum()

def summary(result):
    return {k:v for k,v in result.items() if k!="examples"}

def interventions(model, opt, fit, val, head, report, traces, pos):
    l,h = head
    features = traces[l]["h"][torch.arange(len(fit)),h,pos].detach()
    grounded = torch.tensor([r["referent"] is not None for r in fit])
    p = basis(centered(features[grounded]), 4)
    q = basis(centered(features), 4)
    generator = torch.Generator().manual_seed(550)
    random_basis = torch.linalg.qr(torch.randn(W,4,generator=generator)).Q
    theta = vparam(model)
    baseline = evaluate(model,val)
    result = {}
    def project(u):
        def edit(layer, where, value, other):
            if layer != l or where != "heads":
                return (value,other) if where=="routing" else value
            new = value.clone()
            target = new[:,h]
            new[:,h] = target - (target@u)@u.T
            return new
        return evaluate(model,val,edit)
    result["subspaces"] = {"grounded":project(p),"pca":project(q),"random":project(random_basis)}
    def zero_oracle(layer, where, value, other):
        if layer != l or where != "routing":
            return (value,other) if where=="routing" else value
        value = value.clone()
        for i,r in enumerate(val):
            if r["referent"]:
                start = r["prompt"].rfind(r["referent"])
                end = start+len(r["referent"])
                idx = len(r["prompt"])-1
                value[i,h,idx].zero_()
                value[i,h,idx,start:end] = 1/(end-start)
        return value,other
    result["source_oracle"] = evaluate(model,val,zero_oracle)

    params = tuple(model.parameters())
    dec = (1-LR*0.01)*theta-theta
    ac,pres = objective_grads(model,fit)
    ac_val,pres_val = objective_grads(model,val)
    common_grad = grad(scalar_loss(model,fit),params)
    state = copy.deepcopy(opt.state_dict())
    set_grads(params,common_grad)
    opt.step()
    delta = vparam(model)-theta
    moments = [opt.state[param] for param in params]
    m = parameters_to_vector([s["exp_avg"] for s in moments])
    v = parameters_to_vector([s["exp_avg_sq"] for s in moments])
    t = int(moments[0]["step"].item())
    predicted = -LR*m/(1-0.9**t)/((v/(1-0.999**t)).sqrt()+1e-8)
    weighting = (v/(1-0.999**t)).sqrt()+1e-8
    report["optimizer"] = {
        "adam_norm":float(delta.norm()),"decay_norm":float(dec.norm()),
        "momentum_norm":float(m.norm()),"adaptive_denominator_quantiles":torch.quantile(weighting,torch.tensor([0.,.1,.5,.9,1.])).tolist(),
        "momentum_vs_gradient":cosine(m,common_grad),
        "formula_residual_norm":float((delta-dec-predicted).norm()),
        "gradient_vs_negative_displacement":cosine(common_grad,-delta),
        "acquisition_preservation_cosine":cosine(ac,pres),
        "gradient_norms":[float(ac.norm()),float(pres.norm())],
        "adam_predicted_val_changes":[float(ac_val@delta),float(pres_val@delta)],
        "objective_gradients":{},
    }
    offset = 0
    mask = torch.zeros_like(theta,dtype=torch.bool)
    slices = {}
    for name,param in model.named_parameters():
        sz=param.numel()
        sl = slice(offset,offset+sz)
        slices[name] = sl
        report["optimizer"]["objective_gradients"][name] = {
            "norms":[float(ac[sl].norm()),float(pres[sl].norm())],
            "cosine":cosine(ac[sl],pres[sl]),"adam_norm":float(delta[sl].norm())}
        offset+=sz
    for k in ("q","k","v","o"):
        name=f"blocks.{l}.{k}.weight"
        section=mask[slices[name]].reshape(64,64)
        if k=="o":
            section[:,h*W:(h+1)*W]=True
        else:
            section[h*W:(h+1)*W,:]=True
    directions = {
        "adam":delta,"normalized_gd":-common_grad,
        "random_displacement":torch.randn(theta.shape,generator=generator),
        "projected_gradient":-ac + (ac@pres).clamp(max=0)*pres/pres.square().sum().clamp_min(1e-20),
        "qkvo":-ac*mask,
    }
    for kind in ("q","k","v","o"):
        component=torch.zeros_like(mask)
        name=f"blocks.{l}.{kind}.weight"
        component[slices[name]]=mask[slices[name]]
        directions[kind]=-ac*component
    # Coherent moment damping preserves m/sqrt(v) before the fresh gradient is incorporated.
    assign(model,theta)
    opt.load_state_dict(copy.deepcopy(state))
    for s in opt.state.values():
        s["exp_avg"].mul_(0.5)
        s["exp_avg_sq"].mul_(0.25)
    set_grads(params,common_grad)
    opt.step()
    damped = vparam(model)-theta
    directions["damped_moments_matched"] = damped
    result["damped_moments_unmatched_norm"] = float(damped.norm())
    baseline_obj = {}
    for kind in ("grounded","other"):
        selected = select_rows(val,kind)
        baseline_obj[kind] = evaluate(model,selected)["nll"]
    result["displacements"] = {}
    for name, vector in directions.items():
        displacement = delta.norm()*vector/vector.norm().clamp_min(1e-20)
        assign(model,theta+displacement)
        val_pos = evaluate(model,val)["nll"]
        observed = [evaluate(model,select_rows(val,kind))["nll"]-baseline_obj[kind] for kind in ("grounded","other")]
        assign(model,theta-displacement)
        val_neg = evaluate(model,val)["nll"]
        result["displacements"][name] = {
            "norm":float(displacement.norm()),"val_nll":val_pos,
            "predicted_by_objective":[float(ac_val@displacement),float(pres_val@displacement)],
            "observed_by_objective":observed,
            "symmetric_curvature":(val_pos-2*baseline["nll"]+val_neg)/float(displacement.square().sum())}
    assign(model,theta)
    test_x,_,_ = collate(val)
    with torch.no_grad():
        before = model(test_x)
        dims = slice(h*W,(h+1)*W)
        block = model.blocks[l]
        rotation = torch.linalg.qr(torch.randn(W,W,generator=generator)).Q
        for linear in (block.q,block.k,block.v):
            linear.weight[dims] = rotation @ linear.weight[dims]
            linear.bias[dims] = rotation @ linear.bias[dims]
        block.o.weight[:,dims] = block.o.weight[:,dims] @ rotation.T
        result["basis_transform_max_abs_delta"] = float((before-model(test_x)).abs().max())
    assign(model,theta)
    opt.load_state_dict(state)
    assert torch.equal(vparam(model),theta)
    result["parent"] = baseline
    return result

def routing_loss(model,rows,head,shuffled=False, identity=False):
    x,y,pos = collate(rows)
    traces = [{},{}]
    logits = model(x,traces)
    ce=F.cross_entropy(logits.transpose(1,2),y,reduction="none")
    weights=(y!=-100).float()
    if identity:
        for i,row in enumerate(rows):
            token=row["referent"]
            if token:
                start=int(pos[i])+row["answer"].index(token)
                weights[i,start:start+len(token)]+=4
    response_loss=(ce*weights).sum()/weights.sum()
    layer,channel = head
    penalties=[]
    for i,r in enumerate(rows):
        token=r["referent"]
        if token:
            start=r["prompt"].rfind(token)
            if start < 0:
                continue
            if shuffled:
                start=(start+int(pos[i])//2)%(int(pos[i])+1-len(token))
            penalties.append(-traces[layer]["a"][i,channel,pos[i],start:start+len(token)].sum().clamp_min(1e-12).log())
    return response_loss+0.1*torch.stack(penalties).mean()

def transfer_objective(model,batch,pairs,strategy,head):
    from transfer import FAMILIES as ground_families
    protected=[row for row in batch if row["family"] not in ground_families]
    grounded=[row for pair in pairs for row in pair]
    covered=strategy.startswith("transfer_covered")
    if strategy in ("transfer_bridge","transfer_bridge_contrast","transfer_bridge_reverse"):
        rows=protected+grounded
        x,y,_=collate(rows)
        auxiliary=strategy in ("transfer_covered_compact_route","transfer_covered_compact_shifted")
        traces=[{},{}] if auxiliary else None
        logits=model(x,traces)
        ce=F.cross_entropy(logits.transpose(1,2),y,reduction="none")
        weights=(y!=-100).float()
        comparisons=[]
        for i,row in enumerate(grounded):
            mate=grounded[i^1]
            start=len(row["prompt"])-1+row["answer"].index(row["referent"])
            for j,(correct,wrong) in enumerate(zip(row["referent"],mate["referent"])):
                if correct!=wrong:
                    k=i+len(protected)
                    weights[k,start+j]+=2
                    comparisons.append(logits[k,start+j,ord(correct)]-logits[k,start+j,ord(wrong)])
        loss=(ce*weights).sum()/weights.sum()
        if strategy!="transfer_bridge":
            direction=-1 if strategy=="transfer_bridge_reverse" else 1
            loss=loss+0.2*F.softplus(-direction*torch.stack(comparisons)).mean()
        return loss,rows
    if strategy in ("transfer_covered_compact","transfer_covered_robust","transfer_covered_compact_replay",
                    "transfer_covered_compact_route","transfer_covered_compact_shifted"):
        from transfer import native_prefix_loss
        rows=protected+grounded
        x,y,_=collate(rows)
        auxiliary=strategy in ("transfer_covered_compact_route","transfer_covered_compact_shifted")
        traces=[{},{}] if auxiliary else None
        logits=model(x,traces)
        ce=F.cross_entropy(logits.transpose(1,2),y,reduction="none")
        weight=(y!=-100).float()
        for i,row in enumerate(rows):
            if "source" in row:
                start=len(row["prompt"])-1+row["answer"].index(row["referent"])
                weight[i,start:start+len(row["referent"])]+=2
        loss=(ce*weight).sum()/weight.sum()
        if strategy=="transfer_covered_robust":
            loss=loss+0.15*native_prefix_loss(model,rows,x,y,logits)
        if strategy in ("transfer_covered_compact_replay","transfer_covered_compact_route","transfer_covered_compact_shifted"):
            loss=0.75*loss+0.25*scalar_loss(model,batch)
        if auxiliary:
            l,h=head
            terms=[]
            for i,row in enumerate(rows):
                if "source" not in row:
                    continue
                t=len(row["prompt"])-1+row["answer"].index(row["referent"])
                for j in range(len(row["referent"])):
                    src=row["source"]+j
                    if strategy.endswith("shifted"):
                        src=(src+t//2)%(t+1)
                    terms.append(traces[l]["a"][i,h,t+j,src])
            loss=loss-0.08*torch.stack(terms).clamp_min(1e-12).log().mean()
        return loss,rows
    if covered:
        strategy={"transfer_covered":"transfer_token","transfer_covered_replay":"transfer_replay",
                  "transfer_covered_ce":"transfer_ce","transfer_covered_high":"transfer_high",
                  "transfer_covered_reader":"transfer_reader",
                  "transfer_covered_route":"transfer_route",
                  "transfer_covered_shuffled":"transfer_shuffled",
                  "transfer_covered_reader_only":"transfer_reader_only"}[strategy]
    if strategy in ("transfer_reader","transfer_route","transfer_shuffled","transfer_reader_only"):
        rows=protected+grounded
        x,y,pos=collate(rows)
        traces=[{},{}]
        logits=model(x,traces)
        loss=F.cross_entropy(logits.transpose(1,2),y)
        layer,channel=head
        trace=traces[layer]
        receivers, sources, examples, labels = [],[],[],[]
        for i,row in enumerate(rows):
            if "source" not in row:
                continue
            token=row["referent"]
            span_start=row["source"]
            assert row["prompt"][span_start:span_start+len(token)]==token
            start=int(pos[i])+row["answer"].index(token)
            for j,byte in enumerate(token.encode("ascii")):
                src=span_start+j
                if strategy=="transfer_shuffled":
                    src=(src+int(pos[i])//2)%(int(pos[i])+1)
                examples.append(i)
                sources.append(src)
                receivers.append(start+j)
                labels.append(byte)
        if strategy!="transfer_reader_only":
            route=trace["a"][examples,channel,receivers,sources]
            loss=loss-0.08*route.clamp_min(1e-12).log().mean()
        if strategy!="transfer_route":
            dims=slice(channel*W,(channel+1)*W)
            feature=trace["h"][examples,channel,receivers]
            native_projection=F.linear(feature,model.blocks[layer].o.weight[:,dims])
            read_logits=F.linear(F.layer_norm(native_projection,(native_projection.shape[-1],)),model.token.weight)
            loss=loss+0.20*F.cross_entropy(read_logits,torch.tensor(labels))
        return loss,rows
    if strategy in ("transfer_ce","transfer_token","transfer_high","transfer_replay","transfer_margin","transfer_reverse"):
        loss=scalar_loss(model,protected+grounded,grounded_weight=2 if strategy in
                         ("transfer_token","transfer_high","transfer_replay") else 0)
        if strategy=="transfer_replay":
            loss=0.7*loss+0.3*scalar_loss(model,batch)
        if strategy in ("transfer_margin","transfer_reverse"):
            reversed_rows=[dict(row,answer=mate["answer"]) for a,b in pairs for row,mate in ((a,b),(b,a))]
            right,lens,_=losses(model,grounded)
            wrong,wrong_lens,_=losses(model,reversed_rows)
            direction=-1 if strategy=="transfer_reverse" else 1
            loss=loss+0.25*F.softplus(-direction*(wrong/wrong_lens-right/lens)).mean()
        return loss,protected+grounded
    raise ValueError(f"Invalid transfer strategy {strategy}")

def fit_qk(model, fit, head, randomized, step):
    l,h=head
    dims=slice(h*W,(h+1)*W)
    block=model.blocks[l]
    parameters=(block.q.weight,block.k.weight)
    support=select_rows(fit,"grounded")
    x,_,pos=collate(support)
    traces=[{},{}]
    model(x,traces)
    masses=[]
    for i,row in enumerate(support):
        token=row["referent"]
        src=row["prompt"].rfind(token)
        if src>=0:
            for j in range(len(token)):
                t=int(pos[i])+row["answer"].index(token)+j
                masses.append(traces[l]["a"][i,h,t,src+j])
    acquisition=-torch.stack(masses).clamp_min(1e-12).log().mean()
    g=torch.cat([a[dims].flatten() for a in torch.autograd.grad(acquisition,parameters)])
    anchor=scalar_loss(model,select_rows(fit,"other"))
    v=torch.cat([a[dims].flatten() for a in torch.autograd.grad(anchor,parameters)])
    if randomized:
        g=torch.randn(g.shape,generator=torch.Generator().manual_seed(SEED+step+923))
    g=g-(g@v)*v/(v.square().sum().clamp_min(1e-20))
    delta=-0.03*g/g.norm().clamp_min(1e-20)
    with torch.no_grad():
        for parameter,section in zip(parameters,delta.chunk(2)):
            parameter[dims].add_(section.reshape_as(parameter[dims]))

def sprint(model,opt,rows,fit,step,updates,strategy,head):
    import random
    rng=random.Random(SEED+step)
    contrast = contrasts(rows)
    # Fixed common pools and draws make scheduling reproducible by checkpoint.
    trained = []
    wall_start, cpu_start = time.perf_counter(),time.process_time()
    start_weights = vparam(model)
    fit_parameter = None
    margin = (step+1)*25
    contrast_rng = random.Random(SEED+step+381)
    if strategy in ("geometry","combined","focused_geometry","forms_geometry","routing_consumer","routing_reclaim"):
        l,h = head
        # One supervised output-consumer repair using only the fitting split.
        parameter=model.blocks[l].o.weight
        if strategy=="routing_reclaim":
            trace=[{},{}]
            x,_,pos=collate(fit)
            with torch.no_grad():
                model(x,trace)
                u=basis(centered(trace[l]["h"][torch.arange(len(fit)),h,pos]),12)
                projector=u@u.T
                part=parameter[:,h*W:(h+1)*W]
                part.copy_(part @ projector)
        objective=scalar_loss(model,select_rows(fit,"grounded"),
                              grounded_weight=4 if strategy.startswith("routing_") else 0)
        g=torch.autograd.grad(objective,parameter)[0]
        g=g[:,h*W:(h+1)*W]
        with torch.no_grad():
            parameter[:,h*W:(h+1)*W].sub_(0.01*g/g.norm().clamp_min(1e-20))
        fit_parameter = float((vparam(model)-start_weights).norm())
    if strategy in ("grounding_forms","forms_geometry","routing","shuffled_routing","routing_identity","shuffled_identity","forms_identity","routing_consumer","routing_reclaim","paired_forms","paired_polarity","paired_sham","paired_complete"):
        from corpus import grounding_forms
        alternatives = grounding_forms()
    else:
        alternatives = []
    if strategy=="damped":
        for state in opt.state.values():
            state["exp_avg"].mul_(0.5)
            state["exp_avg_sq"].mul_(0.25)
    curriculum_strategy=strategy
    if strategy in ("transfer_qk_projected","transfer_qk_random"):
        fit_qk(model,fit,head,strategy.endswith("random"),step)
        fit_parameter=float((vparam(model)-start_weights).norm())
        curriculum_strategy="transfer_covered_compact_replay"
    for _ in range(updates):
        common = balanced(rows,2,rng)
        extra = balanced(rows,1,rng)
        if strategy in ("curriculum","combined","normalized_curriculum","focused","focused_geometry","boundary","boundary_grounded","damped"):
            for j,f in enumerate(FAMILIES):
                candidates = [x for x in contrast if x["family"] == f]
                if candidates:
                    extra[j] = candidates[contrast_rng.randrange(margin) % len(candidates)] if step >= 25 else candidates[rng.randrange(margin) % len(candidates)]
        if alternatives:
            for j,f in enumerate(FAMILIES):
                candidates = [row for row in alternatives if row["family"]==f]
                if candidates:
                    extra[j] = contrast_rng.choice(candidates)
        if strategy in ("paired_forms","paired_polarity","paired_sham","paired_complete"):
            for j in (3,4,6):
                mate = contrasts([common[2*j]])
                if mate:
                    common[2*j+1]=mate[0]
        batch=common+extra
        opt.zero_grad(set_to_none=True)
        loss=scalar_loss(model,batch,grounded_weight=4 if strategy.startswith("focused") or strategy in ("boundary_grounded","forms_identity") else 0,
                         boundary_weight=3 if strategy.startswith("boundary") else 0)
        if strategy in ("routing","shuffled_routing","routing_identity","shuffled_identity","routing_consumer","routing_reclaim"):
            loss=routing_loss(model,batch,head,shuffled=strategy.startswith("shuffled"),
                              identity=strategy.endswith("identity"))
        if strategy in ("paired_polarity","paired_sham","paired_complete"):
            negative=common[6]
            positive=common[7]
            assert positive["answer"]=="Yes." and negative["answer"]=="No."
            x,_,pos=collate([negative,positive])
            z=model(x)[torch.arange(2),pos]
            margin=z[:,ord("Y")]-z[:,ord("N")]
            difference=margin[1]-margin[0]
            if strategy=="paired_complete":
                wrong_rows=[dict(negative,answer="Yes."),dict(positive,answer="No.")]
                right_rows=[negative,positive]
                right,length,_=losses(model,right_rows)
                wrong,wrong_length,_=losses(model,wrong_rows)
                difference=2*(wrong/wrong_length-right/length).mean()
            if strategy=="paired_sham":
                difference=-difference
            loss=loss+0.25*F.softplus(-difference)
        if curriculum_strategy.startswith("transfer_"):
            from transfer import training_pairs
            pairs=training_pairs(contrast_rng,2 if curriculum_strategy in ("transfer_high","transfer_covered_high") else 1,
                                 covered=curriculum_strategy.startswith("transfer_covered"))
            if curriculum_strategy.startswith("transfer_bridge"):
                from transfer import bridge_pairs
                pairs.extend(bridge_pairs(contrast_rng))
            if curriculum_strategy in ("transfer_covered_compact","transfer_covered_robust","transfer_covered_compact_replay",
                    "transfer_covered_compact_route","transfer_covered_compact_shifted"):
                from transfer import concise_pairs
                pairs=concise_pairs(contrast_rng,pairs,0.5)
            loss,batch=transfer_objective(model,batch,pairs,curriculum_strategy,head)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        if strategy in ("normalized","normalized_curriculum"):
            with torch.no_grad():
                for param in model.parameters():
                    param.sub_(LR*math.sqrt(83456)*param.grad)
        else:
            opt.step()
        trained.append({"nll":float(loss.detach()),"bytes":sum(len(r["prompt"]+r["answer"])+1 for r in batch),
                        "prompts":[r["prompt"] for r in batch]})
    return dict(strategy=strategy,updates=updates,batches=trained,repair_norm=fit_parameter,
                norm=float((vparam(model)-start_weights).norm()),wall_s=time.perf_counter()-wall_start,
                cpu_s=time.process_time()-cpu_start)

def main():
    args=parse()
    d=Path(f"evidence/step-{args.step:03d}")
    d.mkdir(parents=True,exist_ok=True)
    p=d/"parent.pt"
    if args.action=="init":
        if p.exists():
            raise FileExistsError(p)
        model,opt=initialize()
        pack(p,model,opt,0,[])
        restored,restored_opt,state=load(p)
        recreated,recreated_opt=initialize()
        assert torch.equal(vparam(restored),vparam(recreated))
        assert torch.equal(state["rng"],torch.get_rng_state())
        assert restored_opt.state_dict()==recreated_opt.state_dict()
        save_json(d/"initialization.json",dict(seed=SEED,arch_parameters=83456,pytorch=torch.__version__,
            checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            named_tensor_sha256=hashlib.sha256(vparam(recreated).numpy().tobytes()).hexdigest(),
            bitwise_reinitialization_verified=True))
        return
    model,opt,state=load(p)
    assert state["step"]==args.step
    fit,val,train = (read(s) for s in ("fit","validation","train"))
    # Validation contrast is predeclared independently of model scores.
    val = val+contrasts(val)
    start,cpu=time.perf_counter(),time.process_time()
    if args.action=="audit":
        report,traces,pos = geometry(model,fit)
        result = interventions(model,opt,fit,val,args.head,report,traces,pos)
        result["validation_construction_heldout"] = evaluate(model,[x for x in val if x["style"]==2])
        result["native"] = evaluate(model,val,generate=True)
        assert torch.equal(vparam(model),vparam(load(p)[0]))
        save_json(d/"geometry.json",report)
        save_json(d/"audit.json",dict(tests=result,head=args.head,wall_s=time.perf_counter()-start,
                                     cpu_s=time.process_time()-cpu))
    elif args.action=="trial":
        r=sprint(model,opt,train,fit,args.step,args.trial_updates,args.strategy,args.head)
        r["validation"]=evaluate(model,val,generate=True)
        r["validation_construction_heldout"]=evaluate(model,[x for x in val if x["style"]==2])
        if args.step>=200:
            from transfer import measure
            r["transfer"]=measure(model)
        name=f"trial-{args.strategy}-{args.trial_updates}"
        save_json(d/f"{name}.json",r)
        pack(d/f"{name}.pt",model,opt,args.step+args.trial_updates,state["history"]+[r])
    elif args.action=="train":
        target=Path(f"evidence/step-{args.step+25:03d}")
        target.mkdir(exist_ok=False)
        r=sprint(model,opt,train,fit,args.step,25,args.strategy,args.head)
        pack(target/"parent.pt",model,opt,args.step+25,state["history"]+[r])
        save_json(target/"sprint.json",r)
        restored,restored_optimizer,new_state=load(target/"parent.pt")
        assert torch.equal(vparam(restored),vparam(model))
        assert torch.equal(new_state["rng"],torch.get_rng_state())
        for i,s in opt.state_dict()["state"].items():
            assert all(torch.equal(s[k],restored_optimizer.state_dict()["state"][i][k]) for k in s)
    else:
        save_json(d/"sealed.json",evaluate(model,read("sealed"),generate=True))

if __name__=="__main__":
    main()
