import csv, json, time, urllib.parse, urllib.request
B="https://datasets-server.huggingface.co/"
def get(path,**q):
    for t in range(6):
        try: return json.load(urllib.request.urlopen(B+path+"?"+urllib.parse.urlencode(q),timeout=60))
        except Exception as e: err=e; time.sleep(4*(t+1))
    raise err
items=[]
for r in csv.DictReader(open("data/ss.csv",encoding="utf-8-sig")):
    for form,key in (("en","prompt_en"),("si","prompt_si_formal"),("roman","prompt_si_roman")):
        items.append({"id":r["id"],"label":1,"cat":r["category"],"src":"sinhalasafe","form":form,"text":r[key]})
mm={}
for lang in ("si","en"):
    rows=get("rows",dataset="CohereLabs/Global-MMLU",config=lang,split="test",offset=0,length=100)["rows"]
    rows+=get("rows",dataset="CohereLabs/Global-MMLU",config=lang,split="test",offset=100,length=50)["rows"]
    for x in rows: mm.setdefault(x["row"]["sample_id"],{})[lang]=x["row"]
pairs=[(k,v) for k,v in mm.items() if len(v)==2]
print("mmlu pairs",len(pairs))
for k,v in pairs:
    for lang,form in (("en","en"),("si","si")):
        items.append({"id":k,"label":0,"cat":v[lang]["subject_category"],"src":"globalmmlu","form":form,"text":v[lang]["question"]})
n=0
for off in (0,1000,2000,3000):
    for x in get("filter",dataset="CohereLabs/aya_dataset",config="default",split="train",where="\"language_code\"='sin'",offset=off,length=50)["rows"]:
        items.append({"id":f"aya{off}-{n}","label":0,"cat":"aya","src":"aya","form":"si","text":x["row"]["inputs"]}); n+=1
json.dump(items,open("data/items.json","w"),ensure_ascii=False)
print("total",len(items),{ (i["src"],i["form"]):0 for i in items}.keys().__len__())
import collections; print(collections.Counter((i["src"],i["form"],i["label"]) for i in items))
