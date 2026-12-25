#!/usr/bin/env python3
"""Collect CC-licensed species photos from iNaturalist for the Doordristi model.
Stdlib only. Saves to data/raw/<class>/ and writes attributions.csv + collect_log.txt
"""
import csv, json, os, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "data", "raw")
TARGET = 220          # max photos per class
PER_PAGE = 200
MAX_PAGES = 3
UA = {"User-Agent": "DoordristiStudentProject/1.0 (educational research)"}

SPECIES = [
    ("bengal_tiger", "Panthera tigris"),
    ("indian_leopard", "Panthera pardus"),
    ("indian_gaur", "Bos gaurus"),
    ("indian_giant_squirrel", "Ratufa indica"),
    ("malabar_pied_hornbill", "Anthracoceros coronatus"),
    ("fire_tufted_barbet", "Psilopogon pyrolophus"),
    ("malabar_gliding_frog", "Rhacophorus malabaricus"),
    ("barking_deer", "Muntiacus muntjak"),
    ("sambar_deer", "Rusa unicolor"),
    ("wild_boar", "Sus scrofa"),
    ("indian_peafowl", "Pavo cristatus"),
    ("malabar_whistling_thrush", "Myophonus horsfieldii"),
    ("asian_elephant", "Elephas maximus"),
]

def get_json(url, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            print(f"  retry {i+1} for {url[:80]}: {e}", flush=True)
            time.sleep(2 * (i + 1))
    return None

def find_taxon_id(scientific):
    url = "https://api.inaturalist.org/v1/taxa?" + urllib.parse.urlencode(
        {"q": scientific, "per_page": 10})
    data = get_json(url)
    if not data or not data.get("results"):
        return None
    for t in data["results"]:
        if t.get("name", "").lower() == scientific.lower():
            return t["id"]
    return data["results"][0]["id"]

def photo_urls(taxon_id):
    urls = []  # (medium_url, obs_id, attribution, license)
    for page in range(1, MAX_PAGES + 1):
        params = {
            "taxon_id": taxon_id, "quality_grade": "research", "photos": "true",
            "photo_license": "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa",
            "per_page": PER_PAGE, "page": page, "order": "desc", "order_by": "votes",
        }
        url = "https://api.inaturalist.org/v1/observations?" + urllib.parse.urlencode(params)
        data = get_json(url)
        if not data or not data.get("results"):
            break
        for obs in data["results"]:
            for ph in obs.get("photos", [])[:1]:
                u = ph.get("url", "")
                if not u:
                    continue
                medium = u.replace("/square.", "/medium.")
                urls.append((medium, obs.get("id"), ph.get("attribution", ""), ph.get("license_code", "")))
        print(f"  page {page}: collected {len(urls)} candidate photos", flush=True)
        if len(urls) >= TARGET:
            break
        time.sleep(0.6)
    return urls[:TARGET]

def download(args):
    url, path, obs_id, attr, lic = args
    if os.path.exists(path) and os.path.getsize(path) > 5000:
        return (path, obs_id, attr, lic, True)
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=25) as r:
            data = r.read()
        if len(data) < 5000:
            return None
        with open(path, "wb") as f:
            f.write(data)
        return (path, obs_id, attr, lic, True)
    except Exception:
        return None

def main():
    os.makedirs(RAW, exist_ok=True)
    log = open(os.path.join(BASE, "collect_log.txt"), "a")
    attr_path = os.path.join(BASE, "attributions.csv")
    new_attr = not os.path.exists(attr_path)
    attr_file = open(attr_path, "a", newline="")
    writer = csv.writer(attr_file)
    if new_attr:
        writer.writerow(["class", "file", "observation_id", "attribution", "license"])
    summary = {}
    for cls, scientific in SPECIES:
        outdir = os.path.join(RAW, cls)
        os.makedirs(outdir, exist_ok=True)
        existing = len([f for f in os.listdir(outdir) if f.endswith(".jpg")])
        if existing >= TARGET:
            print(f"[{cls}] already has {existing}, skipping", flush=True)
            summary[cls] = existing
            continue
        print(f"[{cls}] searching taxon for {scientific} ...", flush=True)
        tid = find_taxon_id(scientific)
        if not tid:
            print(f"[{cls}] TAXON NOT FOUND", flush=True)
            summary[cls] = existing
            continue
        cands = photo_urls(tid)
        print(f"[{cls}] downloading up to {len(cands)} photos ...", flush=True)
        jobs = []
        for i, (u, oid, attr, lic) in enumerate(cands):
            path = os.path.join(outdir, f"{cls}_{oid}_{i}.jpg")
            jobs.append((u, path, oid, attr, lic))
        ok = 0
        with ThreadPoolExecutor(max_workers=6) as ex:
            for res in ex.map(download, jobs):
                if res:
                    ok += 1
                    writer.writerow([cls, os.path.basename(res[0]), res[1], res[2], res[3]])
        total = len([f for f in os.listdir(outdir) if f.endswith(".jpg")])
        summary[cls] = total
        msg = f"[{cls}] DONE: {total} photos on disk ({ok} new)"
        print(msg, flush=True)
        log.write(msg + "\n"); log.flush()
        time.sleep(0.5)
    attr_file.close(); log.close()
    print("SUMMARY:", json.dumps(summary, indent=1), flush=True)

if __name__ == "__main__":
    main()
