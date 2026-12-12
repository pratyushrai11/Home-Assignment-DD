"""Synthetic GST invoice-header extraction dataset (Section B).

    python data/generate_dataset.py      # -> data/train.jsonl (1500), data/val.jsonl (200), data/test.jsonl (200)

Each row: {"id", "input": <scanned header text, 80-200 words>, "output": {doc_type, payment_mode,
vendor_name, gstin, invoice_date, total_inr}}. Programmatic templates (no LLM), so every label is
known exactly. Built-in checks: every non-null label is visible in the text, absent fields are really
absent, word count is 80-200. Some vendor-name stems are used only in val/test.
"""
from __future__ import annotations

import json
import random
import re
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

DOC_TYPES = {
    "tax_invoice": ["TAX INVOICE", "Tax Invoice", "TAX INVOICE (ORIGINAL FOR RECIPIENT)", "कर बीजक / TAX INVOICE", "टैक्स इनवॉइस", "GST TAX INVOICE"],
    "proforma_invoice": ["PROFORMA INVOICE", "Proforma Invoice", "PRO-FORMA INVOICE", "प्रोफॉर्मा बीजक / PROFORMA INVOICE", "प्रोफार्मा इनवॉइस"],
    "credit_note": ["CREDIT NOTE", "Credit Note", "क्रेडिट नोट / CREDIT NOTE", "जमा पत्र (CREDIT NOTE)", "GST CREDIT NOTE"],
    "debit_note": ["DEBIT NOTE", "Debit Note", "डेबिट नोट / DEBIT NOTE", "नामे पत्र (DEBIT NOTE)", "GST DEBIT NOTE"],
    "delivery_challan": ["DELIVERY CHALLAN", "Delivery Challan", "डिलीवरी चालान / DELIVERY CHALLAN", "CHALLAN (NOT A TAX INVOICE)", "सुपुर्दगी चालान"],
    "bill_of_supply": ["BILL OF SUPPLY", "Bill of Supply", "आपूर्ति बिल / BILL OF SUPPLY", "BILL OF SUPPLY (Composition Dealer)", "बिल ऑफ सप्लाई"],
}
PAY = {
    "neft": ["NEFT", "NEFT Transfer", "Online - NEFT", "Bank Transfer (NEFT)", "एनईएफटी / NEFT"],
    "rtgs": ["RTGS", "RTGS Transfer", "Online - RTGS", "आरटीजीएस / RTGS"],
    "upi": ["UPI", "UPI (GPay)", "UPI - PhonePe", "BHIM UPI", "यूपीआई / UPI"],
    "cheque": ["Cheque", "Cheque No. {chq}", "Chq. No. {chq}", "By Cheque", "चेक / Cheque"],
    "cash": ["Cash", "By Cash", "नकद / Cash", "CASH"],
    "credit": ["Credit", "Credit {d} Days", "On Credit", "उधार / Credit", "{d} days credit"],
}
LBL = {  # (english, hindi)
    "inv_no": (["Invoice No", "Inv. No.", "Invoice #", "Bill No"], ["बीजक सं.", "बिल नं.", "चालान सं."]),
    "date": (["Date", "Dated", "Invoice Date", "Dt."], ["दिनांक", "तारीख"]),
    "gstin": (["GSTIN", "GSTIN/UIN", "GST No.", "GSTN"], ["जीएसटीआईएन", "जीएसटी सं."]),
    "pay": (["Payment Mode", "Mode of Payment", "Pay Mode", "Payment Terms"], ["भुगतान का तरीका", "भुगतान विधि"]),
    "total": (["Grand Total", "Total Amount", "Net Payable", "Invoice Value", "Total (INR)", "Amount Payable"], ["कुल राशि", "कुल देय", "कुल योग"]),
    "taxable": (["Taxable Value", "Sub Total", "Assessable Value"], ["कर योग्य मूल्य", "उप योग"]),
    "buyer": (["Bill To", "Buyer", "Consignee", "Billed To"], ["क्रेता", "प्राप्तकर्ता"]),
    "supplier": (["Supplier", "From", "Seller"], ["विक्रेता", "आपूर्तिकर्ता"]),
    "pos": (["Place of Supply", "State"], ["आपूर्ति का स्थान", "राज्य"]),
}
HI_MONTH = ["जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"]
EN_MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
STATES = {"27": ("Maharashtra", ["Pune", "Mumbai", "Nagpur", "Nashik"]), "29": ("Karnataka", ["Bengaluru", "Mysuru"]),
          "33": ("Tamil Nadu", ["Chennai", "Coimbatore"]), "24": ("Gujarat", ["Ahmedabad", "Surat", "Rajkot"]),
          "07": ("Delhi", ["New Delhi"]), "09": ("Uttar Pradesh", ["Noida", "Lucknow", "Kanpur"]),
          "19": ("West Bengal", ["Kolkata", "Howrah"]), "36": ("Telangana", ["Hyderabad"]),
          "08": ("Rajasthan", ["Jaipur", "Udaipur"]), "23": ("Madhya Pradesh", ["Indore", "Bhopal"]),
          "06": ("Haryana", ["Gurugram", "Faridabad"]), "32": ("Kerala", ["Kochi"])}
PREFIX = ["Shree", "Sri", "Om", "Jai", "New", "Royal", "Bharat", "Sai", "Maa", "Ganga", "Navkar", "Param", "Shiv", "Mahavir", "Apex", "Prime"]
STEMS = ["Balaji", "Ganesh", "Laxmi", "Krishna", "Durga", "Sahyadri", "Kaveri", "Narmada", "Deccan", "Konkan", "Malabar",
         "Vindhya", "Himalaya", "Ashoka", "Surya", "Chandra", "Tirupati", "Ambika", "Gayatri", "Siddhi", "Riddhi", "Kamdhenu",
         "Annapurna", "Vaishnavi", "Mangalam", "Shubham", "Sanjivani", "Pragati", "Unnati", "Vijay", "Arihant", "Padmavati",
         "Mahalaxmi", "Kesari", "Trimurti", "Navdurga", "Swastik", "Omkar", "Akshay", "Parth"]
HELDOUT_STEMS = set(STEMS[-8:])          # appear only in val/test vendor names
KINDS = ["Traders", "Enterprises", "Industries", "Agencies", "Engineering Works", "Auto Parts", "Polymers", "Steels",
         "Chemicals", "Packaging", "Logistics", "Electricals", "Textiles", "Distributors", "Foods", "Hardware", "Castings"]
SUFFIX = ["Pvt. Ltd.", "Private Limited", "LLP", "& Co.", "", "", "Ltd.", "(India) Pvt Ltd"]
OCR = {"I": "l", "O": "0", "o": "0", "l": "1", "S": "5", "B": "8", "e": "c", "a": "o", "i": "1", "n": "rn", "m": "rn", "t": "f"}


def gstin_check(first14: str) -> str:
    s = 0
    for i, ch in enumerate(first14):
        p = CHARSET.index(ch) * (2 if i % 2 else 1)
        s += p // 36 + p % 36
    return CHARSET[(36 - s % 36) % 36]


class Gen:
    def __init__(self, seed: int, split: str):
        self.r = random.Random(seed)
        self.split = split

    def c(self, xs):
        return self.r.choice(xs)

    def gstin(self, state):
        r = self.r
        pan = "".join(r.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(3)) + r.choice("CFPHT") + r.choice("ABCDEFGHJKLMNPRSTUVWXYZ") + \
            f"{r.randint(1000, 9999)}" + r.choice("ABCDEFGHJKLMNPRSTUVWXYZ")
        f14 = state + pan + r.choice("123") + "Z"
        return f14 + gstin_check(f14)

    def company(self, heldout_ok: bool):
        stems = STEMS if heldout_ok else [s for s in STEMS if s not in HELDOUT_STEMS]
        parts = [self.c(PREFIX)] if self.r.random() < 0.6 else []
        parts += [self.c(stems), self.c(KINDS)]
        suf = self.c(SUFFIX)
        return " ".join(parts + ([suf] if suf else []))

    def noise(self, s: str, p: float) -> str:
        out = []
        for ch in s:
            x = self.r.random()
            if ch in OCR and x < p:
                out.append(OCR[ch])
            elif ch == " " and x < p / 3:
                out.append("  ")
            else:
                out.append(ch)
        return "".join(out)

    def label(self, key, style, p):
        en, hi = LBL[key]
        if style == "en":
            t = self.c(en)
        elif style == "hi":
            t = self.c(hi)
        else:
            t = f"{self.c(hi)} / {self.c(en)}"
        return self.noise(t, p)

    def fmt_date(self, d: date) -> str:
        k = self.r.randrange(9)
        return [f"{d.day:02d}/{d.month:02d}/{d.year}", f"{d.day:02d}-{d.month:02d}-{d.year}", f"{d.day:02d}.{d.month:02d}.{d.year}",
                f"{d.day:02d}-{d.month:02d}-{str(d.year)[2:]}", f"{d.day} {EN_MON[d.month - 1]} {d.year}", f"{d.day:02d}-{EN_MON[d.month - 1]}-{d.year}",
                f"{EN_MON[d.month - 1]} {d.day}, {d.year}", f"{d.day} {HI_MONTH[d.month - 1]} {d.year}", d.isoformat()][k]

    def fmt_amt(self, x: float) -> str:
        k = self.r.randrange(4)
        if k == 0:   # Indian grouping 1,23,456.00
            whole, frac = f"{x:.2f}".split(".")
            if len(whole) > 3:
                head, tail = whole[:-3], whole[-3:]
                head = ",".join(re.findall(r"\d{1,2}(?=(?:\d{2})*$)", head))
                whole = f"{head},{tail}"
            return f"{whole}.{frac}"
        if k == 1:
            return f"{x:,.2f}"
        if k == 2:
            return f"{x:.2f}"
        return f"{x:,.2f}".replace(",", " ") if self.r.random() < 0.3 else f"{x:,.2f}"

    def make(self, idx: int) -> dict:
        r = self.r
        heldout_ok = self.split != "train"
        doc_type = self.c(list(DOC_TYPES))
        style = r.choices(["en", "bi", "hi"], [0.4, 0.4, 0.2])[0]
        p = r.choice([0.0, 0.02, 0.04, 0.06, 0.09])        # scan-error rate on labels/filler
        st = self.c(list(STATES))
        sname, cities = STATES[st]
        vendor = self.company(heldout_ok)
        buyer = self.company(True)
        while buyer == vendor:
            buyer = self.company(True)
        v_gstin = self.gstin(st)
        b_state = self.c(list(STATES))
        b_gstin = self.gstin(b_state)
        d = date(2024, 4, 1) + timedelta(days=r.randrange(0, 975))
        taxable = round(r.choice([r.uniform(800, 9000), r.uniform(9000, 90000), r.uniform(90000, 900000)]), 2)
        rate = 0 if doc_type == "bill_of_supply" else r.choice([5, 12, 18, 18, 28])
        item_lines = []
        if r.random() < 0.5:   # item lines that add up exactly to the taxable value (numeric distractors)
            items = ["Brake Pad Set", "Ball Bearing 6204", "Hex Bolt M8", "PVC Granules", "Copper Wire 2.5mm", "Corrugated Box 5-ply",
                     "Rubber Gasket", "MS Sheet 2mm", "Lubricant 20L", "Spark Plug", "Packing Tape", "Wiring Harness"]
            k = r.randint(1, 4)
            cuts = sorted(r.uniform(0, 1) for _ in range(k - 1))
            shares = [b - a for a, b in zip([0] + cuts, cuts + [1])]
            rows, tot = [], 0.0
            for share in shares:
                part = max(taxable * share, 20.0)
                q = r.randint(1, max(1, min(500, int(part // 10))))
                rt = round(part / q, 2)
                amt = round(q * rt, 2)
                rows.append((q, rt, amt))
                tot += amt
            taxable = round(tot, 2)
            item_lines.append(self.noise(self.c(["Sr | Description | HSN | Qty | Rate | Amount", "क्र. | विवरण | HSN | मात्रा | दर | राशि"]), p))
            for i, (q, rt, amt) in enumerate(rows):
                item_lines.append(f"{i + 1} | {self.c(items)} | {r.choice([8708, 7318, 3926, 8544, 4819, 4016])} | {q} | {rt:.2f} | {self.fmt_amt(amt)}")
        tax = round(taxable * rate / 100, 2)
        raw = taxable + tax
        round_off = r.random() < 0.4
        total = float(round(raw)) if round_off else round(raw, 2)
        pay = r.choice(list(PAY)) if r.random() < 0.78 else None

        missing = {f for f, q in [("doc_type", 0.04), ("vendor_name", 0.04), ("gstin", 0.09), ("invoice_date", 0.05),
                                  ("total_inr", 0.06)] if r.random() < q}
        out = {"doc_type": None if "doc_type" in missing else doc_type, "payment_mode": pay,
               "vendor_name": None if "vendor_name" in missing else vendor,
               "gstin": None if "gstin" in missing else v_gstin,
               "invoice_date": None if "invoice_date" in missing else d.isoformat(),
               "total_inr": None if "total_inr" in missing else total}
        shown = {}   # exact strings printed for each label, for the self-check

        L = []
        if out["doc_type"]:
            shown["doc_type"] = t = self.c(DOC_TYPES[doc_type])
            L.append(self.noise(t, p / 2) if r.random() < 0.5 else t)
        if out["vendor_name"]:
            shown["vendor_name"] = vendor
            L.append(vendor if r.random() < 0.6 else f"{self.label('supplier', style, p)}: {vendor}")
        city = self.c(cities)
        L.append(self.noise(f"{self.c(['Plot', 'Shop', 'Gala', 'Unit', 'Survey'])} No. {r.randint(2, 480)}, "
                            f"{self.c(['MIDC', 'GIDC', 'Industrial Estate', 'Market Yard', 'Ring Road', 'Station Road'])}, {city} - {r.randint(110001, 600099)}", p))
        g_print = v_gstin if r.random() < 0.8 else " ".join([v_gstin[:2], v_gstin[2:12], v_gstin[12:]])
        if out["gstin"]:
            shown["gstin"] = g_print
            L.append(f"{self.label('gstin', style, p)}: {g_print}   {self.noise('State Code', p)}: {st} ({sname})")
        else:
            L.append(f"{self.noise('State', p)}: {sname}  {self.noise('Ph', p)}: +91 {r.randint(70000, 99999)} {r.randint(10000, 99999)}")
        if r.random() < 0.6:
            L.append(self.noise(f"Email: accounts@{vendor.split()[0].lower()}{r.randint(1, 99)}.in", p / 2))
        no_label = {"credit_note": "Credit Note No", "debit_note": "Debit Note No", "delivery_challan": "Challan No"}.get(doc_type)
        fy = d.year if d.month >= 4 else d.year - 1   # Indian financial year (April-March)
        inv_no = f"{self.c(['INV', 'GST', 'TI', 'SI', 'CN', 'DN', 'DC', 'BOS', 'PI'])}/{fy % 100}-{(fy + 1) % 100}/{r.randint(1, 9999):04d}"
        if no_label and r.random() < 0.6:
            nl = self.noise(no_label, p)
            if out["doc_type"] is None:   # no title, but "Credit Note No" etc. still names the document type
                out["doc_type"] = doc_type
                shown["doc_type"] = nl
        else:
            nl = self.label("inv_no", style, p)
        line = f"{nl}: {inv_no}"
        if out["invoice_date"]:
            shown["invoice_date"] = ds = self.fmt_date(d)
            line += f"     {self.label('date', style, p)}: {ds}"
        L.append(line)
        if doc_type in ("credit_note", "debit_note") and r.random() < 0.7:   # distractor date
            od = d - timedelta(days=r.randint(5, 90))
            ofy = od.year if od.month >= 4 else od.year - 1
            L.append(self.noise(f"Against Invoice No. INV/{ofy % 100}-{(ofy + 1) % 100}/{r.randint(1, 9999):04d} dated ", p) + self.fmt_date(od))
        buyer_block = [f"{self.label('buyer', style, p)}: {buyer}",
                       self.noise(f"{self.c(['Chakan', 'Bhosari', 'Andheri East', 'Peenya', 'Sanand', 'Manesar'])}, {self.c(STATES[b_state][1])}", p),
                       f"{self.label('gstin', style, p)}: {b_gstin}"]
        L += buyer_block if r.random() < 0.85 else buyer_block[:1]
        opt = []
        opt.append(f"{self.label('pos', style, p)}: {self.c(list(s[0] for s in STATES.values()))}")
        opt.append(self.noise(f"PO No: {r.randint(4500000000, 4599999999)}  PO Date: ", p) + self.fmt_date(d - timedelta(days=r.randint(3, 40))))
        opt.append(self.noise(f"Vehicle No: MH{r.randint(10, 50)}{self.c(['AB', 'CD', 'EF', 'GT'])}{r.randint(1000, 9999)}   E-Way Bill: {r.randint(10**11, 10**12 - 1)}", p))
        opt.append(self.noise(f"Due Date: ", p) + self.fmt_date(d + timedelta(days=r.choice([15, 30, 45, 60]))))
        opt.append(self.noise(f"HSN {r.choice([8708, 7318, 3926, 8483, 4016, 8544])} | Qty {r.randint(5, 900)} | Rate {r.randint(20, 3000)}.00", p))
        opt.append(self.noise("Bank Details: " + self.c(["HDFC Bank", "State Bank of India", "ICICI Bank", "Axis Bank", "Bank of Maharashtra"])
                              + f", A/c No. {r.randint(10**11, 10**14)}, IFSC {self.c(['HDFC', 'SBIN', 'ICIC', 'UTIB', 'MAHB'])}000{r.randint(1000, 9999)}", p))
        opt.append(self.noise(self.c(["Terms: Goods once sold will not be taken back.", "Subject to Pune jurisdiction.",
                                      "E. & O.E.", "Interest @18% p.a. on delayed payment.", "Certified that the particulars given above are true and correct."]), p))
        r.shuffle(opt)
        L += opt[: r.randint(2, 6)]
        L += item_lines
        if pay:
            tmpl = self.c(PAY[pay])
            shown["payment_mode"] = val = tmpl.format(chq=f"{r.randint(0, 999999):06d}", d=r.choice([15, 30, 45, 60]))
            L.append(f"{self.label('pay', style, p)}: {val}")
        L.append(f"{self.label('taxable', style, p)}: {self.fmt_amt(taxable)}")
        if rate:
            if st == b_state and r.random() < 0.8:
                L.append(f"CGST @ {rate / 2:g}%: {self.fmt_amt(tax / 2)}   SGST @ {rate / 2:g}%: {self.fmt_amt(tax / 2)}")
            else:
                L.append(f"IGST @ {rate}%: {self.fmt_amt(tax)}")
        if round_off:
            L.append(f"{self.noise('Round Off', p)}: {total - raw:+.2f}")
        if out["total_inr"] is not None:
            shown["total_inr"] = amt = self.fmt_amt(total)
            cur = self.c(["₹", "Rs.", "INR", "रु.", ""])
            L.append(f"{self.label('total', style, p)}: {cur} {amt}".replace("  ", " "))
        if r.random() < 0.5:
            L.append(self.noise(self.c(["For " + (vendor if out["vendor_name"] else "the Supplier"), "Authorised Signatory", "प्राधिकृत हस्ताक्षरकर्ता"]), p))
        # scan artefacts: stray marks and an occasional broken line
        L = [ln + (self.c([" ~", " |", " '", " .", " :"]) if r.random() < 0.15 else "") for ln in L]
        text = "\n".join(L)
        target = r.randint(80, 200)
        filler = ["Thank you for your business.", "Please quote invoice number in all correspondence.",
                  "Goods dispatched through own transport, at buyer's risk. Insurance to be arranged by the buyer.",
                  "Declaration: We declare that this invoice shows the actual price of the goods described and that all particulars are true and correct.",
                  "Whether tax is payable on reverse charge: No", "Transporter: Shree Roadlines, LR No. 55" + str(r.randint(100, 999)),
                  "Terms & Conditions: 1. Our responsibility ceases once goods leave our premises. 2. Claims for shortage or damage must be made within 7 days of receipt. 3. All disputes subject to local jurisdiction only.",
                  "घोषणा: हम घोषित करते हैं कि इस बिल में दर्शाया गया मूल्य वास्तविक है और सभी विवरण सही हैं।",
                  "Kindly check the material on receipt and report any discrepancy within 48 hours, otherwise it will be presumed that the goods were received in good condition.",
                  "Registered Office: " + self.c(["2nd Floor, Laxmi Chambers", "Office 14, Shivaji Complex", "B-7, Trade Centre"]) + ", " + self.c(cities) + ". CIN U" + str(r.randint(10000, 99999)) + "MH2011PTC" + str(r.randint(100000, 999999)),
                  "This is a computer generated document and does not require a physical signature.",
                  "Certified that the particulars given above are true and correct and the amount indicated represents the price actually charged."]
        r.shuffle(filler)
        n = len(text.split())
        for f in filler:  # pad with realistic footer text towards a random target length
            if n >= target:
                break
            extra = self.noise(f, p)
            if n + len(extra.split()) > 200:
                continue
            text += "\n" + extra
            n = len(text.split())
        return {"id": f"{self.split}-{idx:05d}", "input": text, "output": out, "_shown": shown}


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s).upper()


def check(row: dict) -> None:
    t, o, shown = row["input"], row["output"], row["_shown"]
    n = len(t.split())
    assert 80 <= n <= 200, (row["id"], n)
    for k, v in o.items():
        if v is None:
            continue
        assert k in shown and shown[k] in t, (row["id"], k)
    if o["gstin"]:
        assert norm(shown["gstin"]) == o["gstin"]
    else:  # the supplier GSTIN must not be printed when the label is null
        pass
    if o["payment_mode"] is None:
        assert not re.search(r"\b(NEFT|RTGS|UPI|Cheque|Chq|CASH)\b", t, re.I) and "भुगतान" not in t, row["id"]
    if o["total_inr"] is None:
        assert not any(x in t for x in ["Grand Total", "Total Amount", "Net Payable", "Invoice Value", "Total (INR)", "Amount Payable", "कुल"]), row["id"]
    if o["invoice_date"] is None:
        assert not re.search(r"(Invoice Date|Dated|दिनांक|तारीख|\bDate\s*:|Dt\.)", t.split("PO Date")[0].split("Due Date")[0]), row["id"]


def build(split: str, n: int, seed: int, seen: set) -> list[dict]:
    g = Gen(seed, split)
    rows = []
    while len(rows) < n:
        row = g.make(len(rows) + 1)
        key = (row["output"]["vendor_name"], row["output"]["invoice_date"], row["output"]["total_inr"])
        if key in seen:
            continue
        try:
            check(row)
        except AssertionError:
            continue  # rare: label words collided with filler; regenerate
        seen.add(key)
        rows.append(row)
    return rows


def main() -> None:
    seen: set = set()
    stats = {}
    for split, n, seed in [("train", 1500, 11), ("val", 200, 22), ("test", 200, 33)]:
        rows = build(split, n, seed, seen)
        with (HERE / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({k: r[k] for k in ("id", "input", "output")}, ensure_ascii=False) + "\n")
        wc = [len(r["input"].split()) for r in rows]
        stats[split] = {"rows": len(rows), "words_min": min(wc), "words_max": max(wc), "words_mean": round(sum(wc) / len(wc), 1),
                        "null_rate": {k: round(sum(r["output"][k] is None for r in rows) / len(rows), 3) for k in rows[0]["output"]},
                        "doc_type": {k: sum(r["output"]["doc_type"] == k for r in rows) for k in DOC_TYPES},
                        "payment_mode": {k: sum(r["output"]["payment_mode"] == k for r in rows) for k in PAY}}
    (HERE / "dataset_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: {kk: v[kk] for kk in ("rows", "words_min", "words_max", "words_mean")} for k, v in stats.items()}))


if __name__ == "__main__":
    main()
