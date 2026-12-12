"""Generate the synthetic GST-invoice-header dataset for Section B.

Usage:
    python scripts/generate_dataset.py --out data --train 1500 --val 200 --test 200 --seed 7

How the data is made (also explained in README.md):
* Every document is built from a *label first*: we sample the 6 target fields (some set
  to None on purpose), then render a header that contains exactly those facts, plus
  realistic distractors (buyer GSTIN, PO date, due date, taxable value, tax amounts,
  amount in words, bank details).
* Labels and field captions are drawn from English, Hindi (Devanagari) and Hinglish
  variants, and the rendered text gets OCR-style noise (character swaps, merged/split
  words, stray pipes, broken lines). Noise is never applied to the characters that make
  up a target value, except for reversible formatting (spaces inside a GSTIN, Indian vs
  western digit grouping, Devanagari digits in dates), so every label is recoverable
  from the text.
* A field whose label is null is genuinely absent from the text (validate_dataset.py
  checks this).
* Vendor name prefixes and a few cores are held out for the test split so that test
  measures generalisation, not memorisation.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import FIELDS, GST_CHARS, gstin_checksum  # noqa: E402

STATES = {"27": "Maharashtra", "29": "Karnataka", "33": "Tamil Nadu", "24": "Gujarat",
          "07": "Delhi", "09": "Uttar Pradesh", "06": "Haryana", "08": "Rajasthan",
          "19": "West Bengal", "36": "Telangana", "23": "Madhya Pradesh", "03": "Punjab",
          "32": "Kerala", "21": "Odisha", "10": "Bihar", "37": "Andhra Pradesh"}
CITIES = {"27": ["Pune", "Nashik", "Aurangabad", "Mumbai", "Chakan"], "29": ["Bengaluru", "Hosur Rd", "Mysuru"],
          "33": ["Chennai", "Coimbatore", "Sriperumbudur"], "24": ["Rajkot", "Ahmedabad", "Vadodara"],
          "07": ["New Delhi", "Okhla"], "09": ["Noida", "Kanpur", "Ghaziabad"], "06": ["Gurugram", "Manesar", "Faridabad"],
          "08": ["Jaipur", "Bhiwadi", "Neemrana"], "19": ["Kolkata", "Howrah"], "36": ["Hyderabad", "Medak"],
          "23": ["Indore", "Pithampur"], "03": ["Ludhiana", "Jalandhar"], "32": ["Kochi"], "21": ["Cuttack"],
          "10": ["Patna"], "37": ["Visakhapatnam", "Sri City"]}

PREFIX_TRAIN = ["Shree", "Sri", "New", "Maa Durga", "Jai Bharat", "Om Sai", "Patel", "Sharma", "Kumar",
                "Ganesh", "Laxmi", "Balaji", "Royal", "Sunrise", "Precision", "Apex", "Metro", "Deccan",
                "Ganga", "Kaveri", "Indus", "Mahalaxmi", "Annapurna", "Bharat", "National", "Supreme",
                "Unique", "Vishwakarma", "Hindustan", "Galaxy", "Star", "Pioneer", "Prime", "Agarwal",
                "Bansal", "Gupta", "Reddy", "Iyer", "Desai", "Kulkarni", "Joshi", "Mehta", "Rathi"]
PREFIX_TEST = ["Narmada", "Tirupati", "Sahyadri", "Chamunda", "Venkateshwara", "Khandelwal",
               "Nair", "Banerjee", "Siddhi Vinayak", "Orbit", "Zenith", "Vertex"]
CORE_TRAIN = ["Auto Parts", "Forgings", "Castings", "Engineering Works", "Rubber Products", "Fasteners",
              "Industries", "Polymers", "Steel Traders", "Electricals", "Bearings", "Tools & Dies",
              "Enterprises", "Auto Components", "Plastics", "Springs", "Precision Machining", "Gears",
              "Wire Products", "Hydraulics", "Pressings", "Sheet Metal", "Paints", "Packaging"]
CORE_TEST = ["Alloys", "Filters", "Gaskets & Seals", "Die Casting"]
SUFFIX = ["Pvt. Ltd.", "Pvt Ltd", "Private Limited", "LLP", "& Co.", "(India) Pvt. Ltd.", "Limited", "",
          "Industries", "Enterprises", "Works"]
HINDI_VENDORS = ["श्री गणेश ऑटो पार्ट्स", "जय भारत फोर्जिंग्स", "महालक्ष्मी इंजीनियरिंग वर्क्स", "ओम साई रबर उद्योग",
                 "बालाजी स्टील ट्रेडर्स", "शर्मा ऑटो कंपोनेंट्स", "गंगा कास्टिंग्स प्रा. लि.", "अन्नपूर्णा प्लास्टिक्स"]
HINDI_VENDORS_TEST = ["नर्मदा फास्टनर्स", "तिरुपति ऑटो पार्ट्स प्रा. लि."]
BUYERS = ["Vridhi Components Pvt Ltd", "Vridhi Components Private Limited", "VRIDHI COMPONENTS PVT. LTD.",
          "Kesari Motors Ltd", "Sahana Auto Systems", "Trident Vehicle Parts Pvt Ltd"]

TITLES = {
    "tax_invoice": ["TAX INVOICE", "Tax Invoice", "TAX INVOICE / कर बीजक", "कर बीजक (Tax Invoice)", "TAX lNVOICE",
                    "Tax lnvoice - Original for Recipient", "GST TAX INVOICE", "कर चालान / TAX INVOICE"],
    "proforma_invoice": ["PROFORMA INVOICE", "Proforma Invoice", "PRO-FORMA INVOICE", "प्रोफार्मा इनवॉइस",
                         "Pro Forma lnvoice", "PROFORMA INV0ICE (Not a Tax Invoice)"],
    "credit_note": ["CREDIT NOTE", "Credit Note", "क्रेडिट नोट / Credit Note", "CREDlT NOTE", "जमा पत्र (Credit Note)",
                    "GST Credit Note"],
    "debit_note": ["DEBIT NOTE", "Debit Note", "डेबिट नोट / DEBIT NOTE", "DEBlT N0TE", "नामे पत्र (Debit Note)",
                   "Supplementary Invoice / Debit Note"],
    "delivery_challan": ["DELIVERY CHALLAN", "Delivery Challan", "डिलीवरी चालान", "DELlVERY CHALLAN",
                         "Delivery Challan (Job Work)", "माल सुपुर्दगी चालान / Delivery Challan"],
    "bill_of_supply": ["BILL OF SUPPLY", "Bill of Supply", "आपूर्ति का बिल / Bill of Supply", "BlLL OF SUPPLY",
                       "Bill of Supply (Composition Dealer)", "Bill 0f Supply"],
}
NUM_LABEL = {"tax_invoice": ["Invoice No", "Inv No.", "बीजक सं.", "Invoice #", "बिल नं."],
             "proforma_invoice": ["PI No", "Proforma No.", "Ref No."],
             "credit_note": ["CN No", "Credit Note No.", "क्रेडिट नोट सं."],
             "debit_note": ["DN No", "Debit Note No.", "डेबिट नोट सं."],
             "delivery_challan": ["Challan No", "DC No.", "चालान सं."],
             "bill_of_supply": ["Bill No", "BoS No.", "बिल सं."],
             None: ["Doc No.", "Ref No.", "No."]}
DATE_LABEL = ["Date", "Dated", "Dt.", "दिनांक", "तारीख", "Invoice Date", "Date / दिनांक", "Doc Date", "Dt"]
GSTIN_LABEL = ["GSTIN", "GSTIN/UIN", "GST No.", "जीएसटीआईएन", "GSTIN No", "GST Regn No", "GSTlN", "जीएसटी नं."]
TOTAL_LABEL = ["Grand Total", "Total Amount", "कुल राशि", "Net Payable", "Invoice Total", "Total (INR)",
               "कुल योग / Grand Total", "Amount Payable", "TOTAL", "Total Value"]
PAY_TEXT = {
    "neft": ["Payment Mode: NEFT", "Mode of Pmt - N.E.F.T", "भुगतान माध्यम: NEFT", "Paid via NEFT, UTR N{n}",
             "Bank Transfer (NEFT)", "Pymt Mode : neft"],
    "rtgs": ["Payment Mode: RTGS", "Mode of Payment - R.T.G.S", "भुगतान: RTGS", "RTGS UTR No. {n}",
             "Paid through RTGS", "Pmt mode RTGS"],
    "upi": ["Payment Mode: UPI", "UPI ID: {u}", "Paid by UPI / GPay", "भुगतान का तरीका: यूपीआई (UPI)",
            "Pmt: UPI Ref {n}", "Mode - upi"],
    "cheque": ["Payment Mode: Cheque", "Chq No. {c}", "By Cheque", "भुगतान: चेक", "Cheque No {c} dt as above",
               "Pymt mode - CHQ"],
    "cash": ["Payment Mode: Cash", "Cash", "भुगतान: नकद", "Paid in Cash", "Mode: CASH", "नकद भुगतान"],
    "credit": ["Payment Terms: 30 days credit", "Credit", "उधार (Credit)", "Terms: Net 45 (Credit)",
               "Payment Mode: Credit", "Credit - 60 days"],
}
WORDS_UNITS = ["", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven",
               "Twelve", "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen"]
WORDS_TENS = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"]
ITEMS = ["Brake Pad Set", "Clutch Plate", "Oil Seal 35x52", "Hex Bolt M10", "Bearing 6204ZZ", "Gear Blank",
         "Rubber Bush", "Spring Washer", "Piston Ring", "Fuel Filter", "Wiring Harness", "Radiator Hose",
         "Engine Mount", "Ball Joint", "Tie Rod End", "Gasket Kit", "Al Die Cast Housing", "CRCA Sheet 1.2mm"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTHS_FULL = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
               "October", "November", "December"]
DEV_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")
OCR_SWAPS = {"o": "0", "O": "0", "l": "1", "i": "l", "I": "l", "S": "5", "B": "8", "e": "c", "a": "o",
             "m": "rn", "rn": "m", "u": "v", "t": "f", "g": "q"}


def words_below_1000(n: int) -> str:
    parts = []
    if n >= 100:
        parts.append(WORDS_UNITS[n // 100] + " Hundred")
        n %= 100
    if n >= 20:
        parts.append(WORDS_TENS[n // 10] + ("" if n % 10 == 0 else " " + WORDS_UNITS[n % 10]))
    elif n > 0:
        parts.append(WORDS_UNITS[n])
    return " ".join(parts)


def amount_in_words(x: float) -> str:
    n = int(x)
    parts = []
    for div, name in ((10_000_000, "Crore"), (100_000, "Lakh"), (1000, "Thousand")):
        if n >= div:
            parts.append(words_below_1000(n // div) + " " + name)
            n %= div
    if n:
        parts.append(words_below_1000(n))
    paise = round((x - int(x)) * 100)
    s = "Rupees " + " ".join(parts)
    if paise:
        s += " and " + words_below_1000(paise) + " Paise"
    return s + " Only"


def indian_group(n: int) -> str:
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join(groups + [tail])


def fmt_amount(rng: random.Random, x: float) -> str:
    rupees, paise = int(x), round((x - int(x)) * 100)
    style = rng.random()
    if style < 0.45:
        body = indian_group(rupees)
    elif style < 0.65:
        body = f"{rupees:,}"
    else:
        body = str(rupees)
    if paise or rng.random() < 0.5:
        body += f".{paise:02d}"
    elif rng.random() < 0.4:
        body += "/-"
    prefix = rng.choice(["Rs. ", "Rs.", "₹ ", "₹", "INR ", "", "Rs ", "रु. "])
    if rng.random() < 0.06:  # OCR splits the number with a space
        cut = rng.randint(1, max(1, len(body) - 1))
        body = body[:cut] + " " + body[cut:]
    return prefix + body


def fmt_date(rng: random.Random, d: date) -> str:
    style = rng.randrange(11)
    if style == 0:
        s = d.strftime("%d/%m/%Y")
    elif style == 1:
        s = d.strftime("%d-%m-%Y")
    elif style == 2:
        s = d.strftime("%d.%m.%y")
    elif style == 3:
        s = f"{d.day:02d}-{MONTHS[d.month - 1]}-{d.year}"
    elif style == 4:
        s = f"{d.day} {MONTHS_FULL[d.month - 1]} {d.year}"
    elif style == 5:
        s = f"{MONTHS[d.month - 1]} {d.day}, {d.year}"
    elif style == 6:
        s = d.isoformat()
    elif style == 7:
        suf = "th" if 11 <= d.day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(d.day % 10, "th")
        s = f"{d.day}{suf} {MONTHS[d.month - 1]} '{d.year % 100:02d}"
    elif style == 8:
        s = d.strftime("%d/%m/%y")
    elif style == 9:
        s = f"{d.day:02d}-{MONTHS[d.month - 1].upper()}-{d.year % 100:02d}"
    else:
        s = d.strftime("%d/%m/%Y").translate(DEV_DIGITS)
    return s


def make_gstin(rng: random.Random, state: str) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    pan = ("".join(rng.choice(letters) for _ in range(3)) + rng.choice("CPFHAT") + rng.choice(letters)
           + f"{rng.randint(0, 9999):04d}" + rng.choice(letters))
    first14 = state + pan + rng.choice("123456789") + "Z"
    return first14 + gstin_checksum(first14)


def fmt_gstin(rng: random.Random, g: str) -> str:
    r = rng.random()
    if r < 0.08:
        return f"{g[:2]} {g[2:7]} {g[7:11]} {g[11]} {g[12:]}"
    if r < 0.14:
        return f"{g[:2]}-{g[2:12]}-{g[12:]}"
    return g


def ocr_noise(rng: random.Random, text: str, level: float) -> str:
    out = []
    i = 0
    while i < len(text):
        ch = text[i]
        if rng.random() < level:
            two = text[i:i + 2]
            if two in OCR_SWAPS and rng.random() < 0.5:
                out.append(OCR_SWAPS[two]); i += 2; continue
            op = rng.random()
            if ch in OCR_SWAPS and op < 0.55:
                out.append(OCR_SWAPS[ch])
            elif op < 0.7 and ch == " ":
                pass  # merged words
            elif op < 0.8:
                out.append(ch + ch)
            elif op < 0.9 and ch.isalpha():
                out.append(ch.swapcase())
            else:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def vendor_name(rng: random.Random, split: str) -> str:
    if rng.random() < 0.06:
        pool = HINDI_VENDORS_TEST if split == "test" and rng.random() < 0.6 else HINDI_VENDORS
        return rng.choice(pool)
    prefixes = PREFIX_TEST if split == "test" and rng.random() < 0.6 else PREFIX_TRAIN
    cores = CORE_TEST + CORE_TRAIN if split == "test" else CORE_TRAIN
    name = f"{rng.choice(prefixes)} {rng.choice(cores)} {rng.choice(SUFFIX)}".strip()
    return name.upper() if rng.random() < 0.25 else name


class Doc:
    """Collects lines; protected spans (target values) are never noised."""

    def __init__(self, rng: random.Random, noise: float):
        self.rng, self.noise, self.lines = rng, noise, []

    def add(self, *parts: tuple[str, bool]):
        """parts: (text, protected)."""
        rendered = "".join(t if prot else ocr_noise(self.rng, t, self.noise) for t, prot in parts)
        self.lines.append(rendered)

    def text(self) -> str:
        sep_choices = ["\n", "\n", "\n", " | ", "  ", "\n\n"]
        out = self.lines[0]
        for ln in self.lines[1:]:
            out += self.rng.choice(sep_choices) + ln
        return out


def sample_label(rng: random.Random, split: str) -> tuple[dict, dict]:
    doc_type = rng.choices(list(TITLES), weights=[40, 12, 12, 10, 13, 13])[0]
    state = rng.choice(list(STATES))
    d = date(2024, 4, 1) + timedelta(days=rng.randint(0, 1000))
    taxable = round(rng.choice([rng.uniform(800, 20000), rng.uniform(20000, 300000), rng.uniform(300000, 2500000)]),
                    rng.choice([0, 2, 2]))
    rate = 0 if doc_type == "bill_of_supply" else rng.choice([5, 12, 18, 18, 28])
    tax = round(taxable * rate / 100, 2)
    total = round(taxable + tax, 2)
    if rng.random() < 0.3:  # rounded-off grand total
        total = float(round(total))
    pay = rng.choices(PAYMENT_MODES_W, weights=[22, 10, 14, 14, 6, 34])[0]
    if doc_type == "delivery_challan" and rng.random() < 0.6:
        pay = None
    label = {
        "doc_type": doc_type if rng.random() > 0.04 else None,
        "payment_mode": pay if rng.random() > 0.18 else None,
        "vendor_name": vendor_name(rng, split) if rng.random() > 0.04 else None,
        "gstin": make_gstin(rng, state) if rng.random() > 0.08 else None,
        "invoice_date": d.isoformat() if rng.random() > 0.05 else None,
        "total_inr": total if rng.random() > 0.05 else None,
    }
    aux = {"state": state, "taxable": taxable, "rate": rate, "tax": tax, "total": total, "date": d,
           "igst": state != "27"}
    return label, aux


PAYMENT_MODES_W = ["neft", "rtgs", "upi", "cheque", "cash", "credit"]


FILLERS = [
    lambda r: f"Place of Supply: {r.choice(list(STATES.values()))} | Reverse Charge: No",
    lambda r: f"Vehicle No: MH{r.randint(10, 50)} {r.choice('ABCDEFGH')}{r.choice('XYZQ')} {r.randint(1000, 9999)}  "
              f"Transporter: {r.choice(['VRL Logistics', 'Gati Ltd', 'Safexpress', 'Om Roadlines', 'self'])}",
    lambda r: f"E-Way Bill No. {r.randint(10**11, 10**12 - 1)}  LR No. {r.randint(1000, 99999)}",
    lambda r: "Terms & Conditions: 1. Interest @18% p.a. will be charged on overdue bills. "
              "2. Our responsibility ceases once goods leave our premises. 3. All disputes subject to local jurisdiction.",
    lambda r: f"Contact: {r.choice(['sales', 'accounts', 'dispatch'])}@{r.choice(['mail', 'corp', 'biz'])}.in  "
              f"Mob: 9{r.randint(100000000, 999999999)}",
    lambda r: f"Delivery Address / डिलीवरी पता: Plot {r.randint(1, 99)}, Gate No {r.randint(1, 9)}, Chakan MIDC Phase "
              f"{r.choice(['I', 'II', 'III'])}, Pune 410501, Maharashtra",
    lambda r: f"CIN: U{r.randint(10000, 99999)}MH{r.randint(1990, 2022)}PTC{r.randint(100000, 999999)}  "
              f"PAN: {''.join(r.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ') for _ in range(5))}{r.randint(1000, 9999)}"
              f"{r.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ')}",
    lambda r: "Declaration: We declare that this document shows the actual price of the goods described and that all "
              "particulars are true and correct. / घोषणा: विवरण सत्य एवं सही है।",
    lambda r: f"Packing: {r.randint(1, 40)} boxes, Gross Wt {r.randint(10, 900)} kg, Net Wt {r.randint(5, 800)} kg",
    lambda r: f"Remarks / टिप्पणी: {r.choice(['Urgent dispatch', 'Against your schedule', 'Partial supply', 'Rate as per agreement', 'Material inspected OK'])}",
    lambda r: f"Your Ref: Schedule {r.choice(MONTHS)}-{r.randint(24, 27)}, Vendor Code V{r.randint(1000, 9999)}",
]


def render(rng: random.Random, label: dict, aux: dict, target_words: int = 100) -> str:
    noise = rng.choice([0.0, 0.01, 0.02, 0.03, 0.05])
    doc = Doc(rng, noise)
    state = aux["state"]
    city = rng.choice(CITIES[state])
    blocks: list[list] = []

    # 1. title
    if label["doc_type"]:
        title = [(rng.choice(TITLES[label["doc_type"]]), True)]
        if rng.random() < 0.3:
            title.append((rng.choice(["   ORIGINAL FOR RECIPIENT", "  (Duplicate for Transporter)",
                                      "  मूल प्रति"]), False))
        blocks.append(["title", [title]])
    # 2. vendor
    vend = []
    if label["vendor_name"]:
        vend.append([(label["vendor_name"], True)])
    vend.append([(f"{rng.randint(1, 250)}, {rng.choice(['MIDC', 'Industrial Area', 'Phase II', 'GIDC', 'Sector 5'])}, "
                  f"{city}, {STATES[state]} - {rng.randint(400000, 799999)}", False)])
    if label["gstin"]:
        vend.append([(rng.choice(GSTIN_LABEL) + rng.choice([": ", " : ", " - ", " "]), False),
                     (fmt_gstin(rng, label["gstin"]), True)])
    if rng.random() < 0.5:
        vend.append([(f"State Code: {state}  Ph: 0{rng.randint(20, 99)}-{rng.randint(2000000, 9999999)}", False)])
    blocks.append(["vendor", vend])
    # 3. buyer (distractor GSTIN)
    buyer = rng.choice(BUYERS)
    bg = make_gstin(rng, "27")
    blocks.append(["buyer", [[(rng.choice(["Bill To: ", "Buyer / खरीदार: ", "Consignee: ", "Billed to - ",
                                           "प्राप्तकर्ता: "]) + buyer + ", Chakan, Pune", False)],
                             [("Buyer " + rng.choice(["GSTIN", "GST No", "GSTIN/UIN"]) + ": ", False), (bg, True)]]])
    # 4. number + date + distractor dates
    nl = rng.choice(NUM_LABEL[label["doc_type"]])
    num = f"{rng.choice(['', 'INV/', 'VC/', 'SG-', 'GST/', 'B'])}{rng.randint(1, 9999):04d}"
    if rng.random() < 0.5:
        num += f"/{aux['date'].year % 100}-{aux['date'].year % 100 + 1}"
    meta = [[(f"{nl}: {num}", False)]]
    if label["invoice_date"]:
        meta[0] += [(f"   {rng.choice(DATE_LABEL)}: ", False), (fmt_date(rng, aux["date"]), True)]
    if rng.random() < 0.55:
        po_d = aux["date"] - timedelta(days=rng.randint(3, 60))
        meta.append([(f"PO No. {rng.randint(4500000000, 4599999999)}  PO Date: ", False), (fmt_date(rng, po_d), True)])
    if rng.random() < 0.35 and label["doc_type"] not in ("delivery_challan",):
        due = aux["date"] + timedelta(days=rng.choice([15, 30, 45, 60]))
        meta.append([(rng.choice(["Due Date: ", "देय तिथि: ", "Payment due by "]), False), (fmt_date(rng, due), True)])
    blocks.append(["meta", meta])
    # 5. payment
    if label["payment_mode"]:
        t = rng.choice(PAY_TEXT[label["payment_mode"]]).format(
            n=rng.randint(10**9, 10**10 - 1), c=f"{rng.randint(0, 999999):06d}",
            u=rng.choice(["vendor", "accounts", "sales"]) + "@ok" + rng.choice(["hdfcbank", "sbi", "icici", "axis"]))
        blocks.append(["pay", [[(t, True)]]])
    # 6. items (optional)
    if rng.random() < 0.6:
        items = []
        for _ in range(rng.randint(1, 3)):
            items.append([(f"{rng.choice(ITEMS)} HSN {rng.choice(['8708', '7318', '4016', '8482', '8409'])} "
                           f"Qty {rng.randint(1, 500)} {rng.choice(['Nos', 'PCS', 'Set'])} @ "
                           f"{rng.uniform(5, 5000):.2f}", False)])
        blocks.append(["items", items])
    # 7. amounts
    amt = []
    if rng.random() < 0.8:
        amt.append([(rng.choice(["Taxable Value", "Sub Total", "कर योग्य मूल्य", "Assessable Value"]) + ": ", False),
                    (fmt_amount(rng, aux["taxable"]), True)])
    if aux["rate"]:
        if aux["igst"]:
            amt.append([(f"IGST @{aux['rate']}%: ", False), (fmt_amount(rng, aux["tax"]), True)])
        else:
            half = round(aux["tax"] / 2, 2)
            amt.append([(f"CGST @{aux['rate'] / 2:g}%: ", False), (fmt_amount(rng, half), True),
                        (f"  SGST @{aux['rate'] / 2:g}%: ", False), (fmt_amount(rng, half), True)])
    if label["total_inr"] is not None:
        amt.append([(rng.choice(TOTAL_LABEL) + rng.choice([": ", " : ", " "]), False),
                    (fmt_amount(rng, label["total_inr"]), True)])
        if rng.random() < 0.45:
            amt.append([(amount_in_words(label["total_inr"]), True)])
    elif rng.random() < 0.5:
        amt.append([(rng.choice(["[bottom of page torn]", "--- page 1 of 2 ---", "(continued overleaf)"]), True)])
    blocks.append(["amounts", amt])
    # 8. bank / footer
    if rng.random() < 0.5:
        blocks.append(["bank", [[(f"Bank: {rng.choice(['HDFC Bank', 'SBI', 'ICICI Bank', 'Bank of Maharashtra'])} "
                                  f"A/c {rng.randint(10**10, 10**12)} IFSC {rng.choice(['HDFC', 'SBIN', 'ICIC', 'MAHB'])}"
                                  f"0{rng.randint(10000, 99999)}", False)]]])
    foot = [[(rng.choice(["E.&O.E.", "Subject to Pune jurisdiction", "Goods once sold will not be taken back",
                          "यह कंप्यूटर जनित दस्तावेज़ है", "Certified that the particulars given above are true and correct"]),
              False)]]
    if label["vendor_name"] and rng.random() < 0.5:
        foot.append([("For ", False), (label["vendor_name"], True), ("  Authorised Signatory", False)])
    else:
        foot.append([("Authorised Signatory / अधिकृत हस्ताक्षरकर्ता", False)])
    blocks.append(["footer", foot])

    # filler lines so that lengths spread over the 80-200 word range
    base_words = sum(len(t.split()) for _, lines in blocks for parts in lines for t, _p in parts)
    misc, pool = [], FILLERS[:]
    rng.shuffle(pool)
    while base_words < target_words - 6 and pool:
        line = pool.pop()(rng)
        base_words += len(line.split())
        misc.append([(line, False)])
    if rng.random() < 0.4 and base_words < target_words - 10:
        for _ in range(rng.randint(1, 3)):
            misc.append([(f"{rng.choice(ITEMS)} HSN 8708 Qty {rng.randint(1, 300)} Nos @ {rng.uniform(5, 3000):.2f}",
                          False)])
    for m in misc:
        blocks.append(["misc", [m]])

    # shuffle mid blocks a little (scans differ in layout); title stays near the top
    head = [b for b in blocks if b[0] in ("title", "vendor")]
    if rng.random() < 0.3:
        head.reverse()
    mid = [b for b in blocks if b[0] in ("buyer", "meta", "pay", "items", "misc")]
    rng.shuffle(mid)
    tail = [b for b in blocks if b[0] in ("amounts", "bank", "footer")]
    for _, lines in head + mid + tail:
        for parts in lines:
            doc.add(*parts)
    return doc.text()


def word_count(t: str) -> int:
    return len(t.split())


def make_row(rng: random.Random, split: str, idx: int) -> dict:
    for _ in range(50):
        label, aux = sample_label(rng, split)
        text = render(rng, label, aux, target_words=rng.randint(80, 195))
        if 80 <= word_count(text) <= 200:
            return {"id": f"{split}-{idx:05d}", "input": text, "output": {k: label[k] for k in FIELDS}}
    raise RuntimeError("could not hit word range")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--train", type=int, default=1500)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--test", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    for split, n, off in (("train", args.train, 0), ("val", args.val, 1), ("test", args.test, 2)):
        rng = random.Random(args.seed * 1000 + off)
        rows = []
        while len(rows) < n:
            row = make_row(rng, split, len(rows))
            if row["input"] in seen:
                continue
            seen.add(row["input"])
            rows.append(row)
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{split}: {len(rows)} rows -> {out / (split + '.jsonl')}")


if __name__ == "__main__":
    main()
