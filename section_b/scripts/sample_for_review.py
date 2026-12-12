"""Pick the rows for the manual review (60 train, 20 val, 20 test) with a fixed seed."""
import json, random, sys
rng = random.Random(2026)
picked = []
for split, k in (("train", 60), ("val", 20), ("test", 20)):
    rows = [json.loads(l) for l in open(f"data/{split}.jsonl", encoding="utf-8")]
    picked += rng.sample(rows, k)
json.dump([r["id"] for r in picked], open("data/manual_review_ids.json", "w"))
start, end = int(sys.argv[1]), int(sys.argv[2])
for r in picked[start:end]:
    o = r["output"]
    print(f"=== {r['id']} | {o['doc_type']} | {o['payment_mode']} | {o['vendor_name']} | {o['gstin']} | {o['invoice_date']} | {o['total_inr']}")
    print(" ".join(r["input"].split()))
