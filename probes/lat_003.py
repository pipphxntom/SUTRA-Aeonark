# Sutra LAT-003. One new cell in the existing private 004 GPU session.
# Public synthetic timing exercise. No hidden benchmark examples or model changes.
LANGS = ("en", "hi", "hinglish")
ITEMS = [
    ("T4","R2","art workshop","कला कार्यशाला","art workshop"),
    ("A2","B7","puppet show","कठपुतली का खेल","puppet show"),
    ("C3","D8","pottery class","मिट्टी के बर्तन बनाने की कक्षा","pottery class"),
    ("E4","F9","dance rehearsal","नृत्य का अभ्यास","dance rehearsal"),
    ("G5","H1","robotics demo","रोबोट का प्रदर्शन","robotics demo"),
    ("J6","K2","chess tournament","शतरंज प्रतियोगिता","chess tournament"),
    ("L7","M3","book exhibition","पुस्तक प्रदर्शनी","book exhibition"),
]


def question(item,lang,task):
    old,new,en,hi,hg = ITEMS[item]
    if lang == "en":
        fact = (f"The {en} has moved from room {old} to room {new}." if item in (1,2,5) else
                f"The {en} is now in room {new} instead of room {old}.")
        ask = ("Return only the new room code." if task=="code" else
               "Write one short notice in English naming the event and both rooms. Keep the codes unchanged.")
    elif lang == "hi":
        fact = (f"{hi} के लिए कमरा {old} से बदलकर {new} कर दिया गया है।" if item in (1,2,5) else
                f"{hi} के लिए अब कमरा {new} है, पहले कमरा {old} था।")
        ask = ("सिर्फ नए कमरे का कोड लिखें।" if task=="code" else
               "कार्यक्रम का नाम और दोनों कमरों का ज़िक्र करते हुए हिंदी में एक छोटी सूचना लिखें। कोड ज्यों के त्यों रखें।")
    else:
        fact = (f"{hg} ka room {old} se badal kar {new} ho gaya hai." if item in (1,2,5) else
                f"{hg} ka room ab {new} hai, pehle {old} tha.")
        ask = ("Sirf naye room ka code likho." if task=="code" else
               "Event ka naam aur dono rooms batate hue Roman Hinglish mein ek short notice likho. Codes same rakho.")
    return fact+" "+ask


def schedule():
    import itertools
    import random
    rng = random.Random(1303)
    orders = list(itertools.permutations(LANGS))
    rng.shuffle(orders)
    for item in range(7):
        for j in range(2):
            task = ("code","notice")[(item+j)%2]
            order = LANGS
            # Use each order once per task, with a different order on the second task.
            if item:
                order = orders[(item-1+(3 if task=="notice" else 0))%6]
            for lang in order:
                yield item,lang,task


def summary(rows):
    from statistics import median
    results = {}
    for task in ("code","notice"):
        for lang in LANGS:
            group = [r for r in rows if r["item"] and r["task"]==task and r["lang"]==lang]
            if group:
                results[task+"_"+lang] = dict(n=len(group),
                    capped=sum(r["finish"]=="length" for r in group),
                    exact=sum(r["exact"] for r in group) if task=="code" else None,
                    median_first_ms=median(r["token_ms"][0] for r in group),
                    median_total_ms=median(r["total_ms"] for r in group))
    return results


def run_latency():
    import hashlib
    import json
    import sys
    import time
    import re
    import uuid
    from datetime import datetime, timezone
    from pathlib import Path

    if "google.colab" not in sys.modules or not all(k in globals() for k in
            ("sutra_model", "tok", "report", "torch")):
        raise RuntimeError("Original 004 kernel required. Stop without reloading.")
    from google.colab import files
    model = sutra_model
    parent = report["run_id"]
    if not re.fullmatch("[a-f0-9]{32}", parent):
        raise RuntimeError("Invalid parent ID")
    source = Path("/content") / f"004-{parent}.json"
    raw = source.read_bytes()
    base = json.loads(raw)
    if (not re.fullmatch("[a-f0-9]{32}", parent) or base["run_id"] != parent
            or base["status"] != "inference_ok" or base["stage"] != "complete"
            or base["model"] != "Qwen/Qwen3.5-9B" or not base["nf4_double_fp16"]
            or base["revision"] != "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
            or base["template_sha256"] != hashlib.sha256(tok.get_chat_template().encode()).hexdigest()
            or model.training or getattr(model, "peft_config", None)
            or not getattr(model, "is_loaded_in_4bit", False)
            or not torch.cuda.is_available() or torch.cuda.get_device_name() != base["device"]
            or not all(p.is_cuda for p in model.parameters())):
        raise RuntimeError("Unexpected parent, model, device or tokenizer. Stop.")
    # Version counters catch ordinary in-place updates, not every possible mutation.
    def versions():
        return [(name, id(p), None if torch.is_inference(p) else p._version)
                for name, p in model.named_parameters()]

    before = versions()
    if not before or any(v is None for _, _, v in before):
        raise RuntimeError("No reliable version counters. Stop without changing weights.")
    uid = uuid.uuid4().hex
    out = Path("/content") / f"LAT-003-{uid}.json"
    data = dict(schema="LAT-003-v1", run_id=uid, utc=datetime.now(timezone.utc).isoformat(),
                parent=parent, parent_sha256=hashlib.sha256(raw).hexdigest(), revision=base["revision"],
                model=base["model"], device=base["device"], template_sha256=base["template_sha256"],
                versions_004=base["versions"], seed=1303, max_new_tokens=48, do_sample=False, use_cache=True, thinking=False,
                status="partial", rows=[], planned=42)
    start = time.monotonic()

    def save():
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(out)

    clock = time.perf_counter
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tok.eos_token_id
    eos = eos if isinstance(eos,(list,tuple)) else [eos]

    class Timing:
        def __init__(self):
            self.events = []

        def put(self,value):
            self.events.append((clock(),value.numel(),value.device.type))

        def end(self):
            pass

    try:
        with torch.inference_mode():
            for item,lang,task in schedule():
                data["active"] = [item,lang,task]
                if time.monotonic()-start>240 or torch.cuda.mem_get_info()[0]<2*2**30:
                    raise RuntimeError("Time or memory guard. Keep the partial report.")
                q = question(item,lang,task)
                stream = Timing()
                torch.cuda.synchronize()
                t0 = clock()
                rendered = tok.apply_chat_template([dict(role="user",content=q)],tokenize=False,
                                                   add_generation_prompt=True,enable_thinking=False)
                batch = tok(rendered,add_special_tokens=False,return_tensors="pt").to("cuda")
                size = batch.input_ids.shape[1]
                if not 1<size<=160:
                    raise RuntimeError("Input budget")
                torch.cuda.synchronize()
                t1 = clock()
                output = model.generate(**batch,do_sample=False,num_beams=1,use_cache=True,
                                        max_new_tokens=48,streamer=stream)
                torch.cuda.synchronize()
                t2 = clock()
                ids = output[0,size:].tolist()
                answer = tok.decode(ids,skip_special_tokens=True).strip()
                t3 = clock()
                if not ids or versions()!=before:
                    raise RuntimeError("Empty output or parameter changes")
                finish = "eos" if ids[-1] in eos else "length" if len(ids)==48 else "other"
                events = stream.events
                if events and events[0][1]==size:
                    events = events[1:]
                if len(events)!=len(ids) or any(k!=1 or dev!="cpu" for _,k,dev in events):
                    raise RuntimeError("Token timing alignment")
                times = [(t-t1)*1000 for t,_,_ in events]
                visible = None
                for i,ms in enumerate(times,1):
                    prefix = tok.decode(ids[:i],skip_special_tokens=True).strip()
                    if prefix and "\ufffd" not in prefix and answer.startswith(prefix):
                        visible = ms
                        break
                data["rows"].append(dict(item=item,lang=lang,task=task,answer=answer,
                    exact=(finish=="eos" and answer==ITEMS[item][1]) if task=="code" else None,
                    prompt_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
                    input_tokens=size,tokens=len(ids),finish=finish,token_ms=times,
                    first_visible_ms=visible,prep_ms=(t1-t0)*1000,
                    generate_ms=(t2-t1)*1000,total_ms=(t3-t0)*1000,
                    elapsed_s=time.monotonic()-start,session_peak_GiB=torch.cuda.max_memory_allocated()/2**30))
                del output,batch
                save()
                print(len(data["rows"]),"/ 42",lang,task,finish,round((t3-t0)*1000),"ms",flush=True)
        data.pop("active")
        data["status"] = "complete_pending_review"
    except Exception as exc:
        data["error_type"] = type(exc).__name__
        raise
    finally:
        data["parameter_versions_unchanged"] = versions()==before
        data["summary"] = summary(data["rows"])
        save()
        print(data["summary"])
        print(out, hashlib.sha256(out.read_bytes()).hexdigest())
        try:
            files.download(str(out))
        except Exception:
            print("Save the JSON from Colab Files.")


if __name__ == "__main__":
    run_latency()

