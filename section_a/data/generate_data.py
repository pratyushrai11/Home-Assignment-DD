"""Generate the made-up Vridhi Components dataset for Section A.

Outputs (paths relative to this folder):
  erp.db              SQLite DB with the six required tables
  docs/<invoice_id>.txt  messy "scanned" invoice texts (some Hindi + English labels)
  ground_truth.json   expected outcome for every invoice that has a document
  cases.jsonl         20 evaluation cases with expected answers

Expected answers are written from the *scenario definitions* below (what each
invoice was designed to contain), with an independent Decimal calculation of
the amount payable. They are not produced by the ap_rules server, so the eval
checks the system against an independent source.

Deterministic: same seed -> same files.
    python data/generate_data.py
"""
from __future__ import annotations

import json
import random
import sqlite3
import sys
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from servers.gstin import CHARSET, gstin_check_char  # noqa: E402

SEED = 20261212
rng = random.Random(SEED)
OUR_STATE = "27"
OUR_GSTIN = "27AAACV4821M1Z" + gstin_check_char("27AAACV4821M1Z")

ITEMS = [
    ("Brake Pad Set BP-410", 240), ("Clutch Plate 200mm", 1180), ("Piston Ring Kit 68mm", 655),
    ("Oil Filter OF-22", 96), ("Gear Shaft 18T", 1420), ("Ball Bearing 6204ZZ", 74),
    ("Radiator Hose RH-3", 210), ("Spark Plug SP-9", 58), ("Fuel Pump Assy FP-2", 2350),
    ("Wiper Motor 12V", 1690), ("Head Gasket HG-1.2", 315), ("Timing Belt 104T", 540),
    ("Shock Absorber Front", 1875), ("Alternator Pulley AP-6", 265), ("Brake Disc 240mm", 990),
    ("Steering Rack Boot", 145), ("Engine Mount EM-4", 720), ("Air Filter AF-10", 132),
    ("CV Joint Outer", 1340), ("Valve Spring VS-7", 22.5), ("Hex Bolt M8x40 (box of 100)", 410),
    ("Wheel Hub Nut M12", 18.75), ("Tie Rod End TR-2", 385), ("Coolant Pump CP-5", 1960),
]

STATE_CITY = {"27": ["Pune", "Nashik", "Aurangabad", "Mumbai"], "29": ["Bengaluru", "Hosur Rd"],
              "33": ["Chennai", "Coimbatore"], "24": ["Rajkot", "Ahmedabad"], "07": ["New Delhi"],
              "06": ["Gurugram", "Faridabad"], "09": ["Noida"], "36": ["Hyderabad"]}

VENDOR_NAMES = [
    "Shree Ganesh Castings", "Ganesh Precision Tools", "Kaveri Polymers", "Sahyadri Forgings",
    "Deccan Auto Electricals", "Bharat Bearings Co", "Narmada Rubber Works", "Tapi Fasteners",
    "Konkan Filters", "Vidarbha Steel Stampings", "Om Sai Gaskets", "Mahalaxmi Engineering",
    "Pratik Hydraulics", "Rajkot Pump Industries", "Chennai Brake Systems", "Coimbatore Motor Parts",
    "Delhi Auto Components", "Gurugram Precision", "Hyderabad Electro Parts", "Noida Wiring Harness",
    "Annapurna Packaging", "Jai Hind Springs", "Sharada Machining", "Lakshmi Auto Ancillaries",
    "Sudarshan Die Casting", "Swastik Belts", "Anand Seals", "Vishwakarma Tools",
    "Indus Gear Works", "Patil Sheet Metal", "Nandi Clutches", "Ashoka Lubricants",
    "Hosur Alloy Wheels", "Surya Lamps", "Godavari Pipes", "Mysore Rubber Moulds",
    "Vaishnavi Engineering", "Pune Spark Tech", "Kolhapur Foundry", "Akshar Plastics",
]


def money(x) -> Decimal:
    return Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def make_gstin(state: str, valid: bool = True) -> str:
    pan = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(3)) + rng.choice("CFP") + \
        rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ") + f"{rng.randint(1000, 9999)}" + rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ")
    first14 = state + pan + "1Z"
    chk = gstin_check_char(first14)
    if not valid:  # flip to a different, wrong check character
        chk = CHARSET[(CHARSET.index(chk) + 7) % 36]
    return first14 + chk


def fy_of(d: date) -> str:
    start = d.year if d.month >= 4 else d.year - 1
    return f"{start}-{str(start + 1)[-2:]}"


# ---------------------------------------------------------------- vendors
@dataclass
class Vendor:
    vendor_id: str
    name: str
    gstin: str
    state_code: str
    blocked: int
    prefix: str


def build_vendors() -> list[Vendor]:
    states = ["27"] * 22 + ["29", "29", "33", "33", "24", "24", "07", "06", "06", "09", "36", "36",
                            "27", "27", "29", "33", "24", "07"]
    vendors = []
    for i, name in enumerate(VENDOR_NAMES):
        vid = f"V{i + 1:03d}"
        st = states[i]
        valid = vid not in {"V009", "V027"}          # two vendors with a bad GSTIN on file
        blocked = 1 if vid in {"V011", "V033"} else 0  # two blocked vendors
        prefix = "".join(w[0] for w in name.split()[:3]).upper()
        vendors.append(Vendor(vid, name, make_gstin(st, valid), st, blocked, prefix))
    # Force specific state codes needed by scenarios
    return vendors


# ---------------------------------------------------------------- scenario model
@dataclass
class POLine:
    line_no: int
    item: str
    qty: int
    price: Decimal


@dataclass
class InvLine:
    line_no: int
    item: str
    qty: int
    price: Decimal
    gst_rate: int = 18


@dataclass
class Scenario:
    invoice_id: str
    vendor: Vendor
    invoice_no: str
    inv_date: date
    po_id: str | None              # PO printed on the invoice
    po_exists: bool
    po_lines: list[POLine]
    grns: list[list[tuple[int, int]]]  # list of GRNs, each a list of (line_no, qty_received)
    inv_lines: list[InvLine]
    tax_charged: str               # CGST_SGST or IGST (what the vendor printed)
    layout: str = "en"             # en | hi | grid
    noise: float = 0.04
    doc: bool = True
    status: str = "received"
    designed_codes: set = field(default_factory=set)
    note: str = ""
    garbled: bool = False


def received_by_line(s: Scenario) -> dict[int, int]:
    rec: dict[int, int] = {}
    for g in s.grns:
        for ln, q in g:
            rec[ln] = rec.get(ln, 0) + q
    return rec


def expected_answer(s: Scenario, dup_count: int) -> dict:
    """Independent re-statement of the business rules, used only to write expected answers."""
    v = s.vendor
    gstin_valid = v.gstin[14] == gstin_check_char(v.gstin[:14])
    required = "CGST_SGST" if v.state_code == OUR_STATE else "IGST"
    codes: set[str] = set()
    findable = s.po_exists and s.po_id is not None  # PO must be printed on the invoice to be found
    po_map = {p.line_no: p for p in s.po_lines} if findable else {}  # noqa: F841 (lines of a missing PO are not used)
    rec = received_by_line(s)
    has_grn = findable and len(s.grns) > 0
    if not has_grn:
        codes.add("E03")
    payable = Decimal("0")
    line_codes = set()
    if has_grn:
        for ln in s.inv_lines:
            po = po_map.get(ln.line_no)
            r = rec.get(ln.line_no, 0)
            if po is None:  # billed line that is not on the PO: price unverifiable, nothing received
                line_codes |= {"E01", "E02"}
                continue
            if abs(ln.price - po.price) > po.price * Decimal("0.02"):
                line_codes.add("E01")
            if ln.qty > r:
                line_codes.add("E02")
            base = Decimal(min(ln.qty, r)) * min(ln.price, po.price)
            payable += base * (Decimal(100 + ln.gst_rate) / Decimal(100))
    codes |= line_codes
    if s.tax_charged != required:
        codes.add("E04")
    if not gstin_valid:
        codes.add("E05")
    if dup_count > 1:
        codes.add("E06")
    if v.blocked:
        codes.add("E07")
    if codes & {"E03", "E05", "E06", "E07"}:
        payable = Decimal("0")
    if "E03" in codes:
        match_status = "not_matched"
    elif line_codes:
        match_status = "partial"
    else:
        match_status = "matched"
    assert codes == s.designed_codes, (s.invoice_id, sorted(codes), sorted(s.designed_codes))
    return {
        "match_status": match_status,
        "exception_codes": sorted(codes),
        "payable_amount_inr": float(money(payable)),
        "tax_type": required,
        "gstin_valid": gstin_valid,
    }


# ---------------------------------------------------------------- noisy rendering
OCR_SUBS = {"I": "l", "O": "0", "o": "0", "l": "1", "S": "5", "B": "8", "e": "c", "a": "o", "i": "í"}


def ocr(text: str, p: float) -> str:
    """Corrupt label text the way a poor scan does (never used on key numbers/IDs)."""
    out = []
    for ch in text:
        r = rng.random()
        if ch in OCR_SUBS and r < p:
            out.append(OCR_SUBS[ch])
        elif ch == " " and r < p / 2:
            out.append("  ")
        else:
            out.append(ch)
    return "".join(out)


def fmt_amt(x: Decimal) -> str:
    if rng.random() < 0.5:
        return f"{x:,.2f}"
    return f"{x:.2f}"


def fmt_date(d: date) -> str:
    return rng.choice([d.strftime("%d-%m-%Y"), d.strftime("%d/%m/%Y"), d.strftime("%d.%m.%y"),
                       d.strftime("%d %b %Y"), d.isoformat()])


def render(s: Scenario) -> str:
    v, p = s.vendor, s.noise
    city = rng.choice(STATE_CITY.get(v.state_code, ["Pune"]))
    sub = sum((Decimal(l.qty) * l.price for l in s.inv_lines), Decimal("0"))
    taxes: list[tuple[str, Decimal]] = []
    by_rate: dict[int, Decimal] = {}
    for l in s.inv_lines:
        by_rate[l.gst_rate] = by_rate.get(l.gst_rate, Decimal("0")) + Decimal(l.qty) * l.price
    for rate, base in sorted(by_rate.items()):
        if s.tax_charged == "CGST_SGST":
            half = money(base * Decimal(rate) / 200)
            taxes += [(f"CGST @ {rate / 2:g}%", half), (f"SGST @ {rate / 2:g}%", half)]
        else:
            taxes.append((f"IGST @ {rate}%", money(base * Decimal(rate) / 100)))
    total = money(sub + sum(t for _, t in taxes))
    po_txt = s.po_id or ""
    L: list[str] = []
    if s.layout == "hi":
        L += [ocr("कर बीजक / TAX INVOICE", p), f"विक्रेता / Supplier : {v.name}",
              f"{ocr('Plot', p)} {rng.randint(3, 190)}, MIDC {ocr('Industrial Area', p)}, {city}",
              f"जीएसटीआईएन / {ocr('GSTIN', p)} : {v.gstin}    राज्य कोड / State Code: {v.state_code}",
              f"बीजक सं. / {ocr('Inv No.', p)} : {s.invoice_no}        दिनांक / Dt : {fmt_date(s.inv_date)}",
              f"क्रेता / Buyer: Vridhi Components Pvt Ltd, Chakan, Pune  GSTIN {OUR_GSTIN}",
              f"क्रय आदेश सं. / {ocr('P.O. No', p)} : {po_txt}",
              "-" * 62, f"क्र. | विवरण / {ocr('Item', p)} | मात्रा / Qty | दर / Rate (Rs) | राशि / Amt"]
        for l in s.inv_lines:
            L.append(f"{l.line_no} | {l.item} | {l.qty} | {fmt_amt(l.price)} | {fmt_amt(money(l.qty * l.price))}")
        L += ["-" * 62, f"उप योग / {ocr('Sub Total', p)} : {fmt_amt(money(sub))}"]
        hi = {"CGST": "सीजीएसटी", "SGST": "एसजीएसटी", "IGST": "आईजीएसटी"}
        for name, amt in taxes:
            L.append(f"{hi[name[:4]]} / {name} : {fmt_amt(amt)}")
        L += [f"कुल देय / {ocr('Total Payable', p)} : ₹ {fmt_amt(total)}", ocr("Authorised Signatory", p)]
    elif s.layout == "grid":
        L += [ocr("|| TAX INVOICE ||  ORIGINAL FOR RECIPIENT", p), f"{v.name.upper()}  ({city})",
              f"{ocr('GSTIN/UIN', p)}: {v.gstin}", f"{ocr('Invoice', p)} # {s.invoice_no}   {ocr('Dated', p)} {fmt_date(s.inv_date)}",
              f"{ocr('Your Order Ref', p)}: {po_txt}   Consignee: VRIDHI COMPONENTS PVT LTD ({OUR_GSTIN})",
              "+----+------------------------------+-------+-----------+------+-------------+",
              ocr("| SL | DESCRIPTION OF GOODS         |  QTY  | RATE/UNIT | GST% |    VALUE    |", p),
              "+----+------------------------------+-------+-----------+------+-------------+"]
        for l in s.inv_lines:
            L.append(f"| {l.line_no:<2} | {l.item[:28]:<28} | {l.qty:>5} | {fmt_amt(l.price):>9} | {l.gst_rate:>3}% | {fmt_amt(money(l.qty * l.price)):>11} |")
        L.append("+----+------------------------------+-------+-----------+------+-------------+")
        L.append(f"{ocr('Taxable Value', p)}: {fmt_amt(money(sub))}")
        for name, amt in taxes:
            L.append(f"{name}: {fmt_amt(amt)}")
        L += [f"{ocr('Invoice Total (INR)', p)}: {fmt_amt(total)}", ocr("E. & O.E.   Subject to local jurisdiction", p)]
    else:
        L += [ocr("TAX INVOICE", p), v.name, f"{ocr('Gat No.', p)} {rng.randint(10, 900)}, {city}",
              f"{ocr('GSTIN', p)}: {v.gstin}     {ocr('State Code', p)}: {v.state_code}",
              f"{ocr('Invoice No', p)}: {s.invoice_no}          {ocr('Date', p)}: {fmt_date(s.inv_date)}",
              f"{ocr('Bill To', p)}: Vridhi Components Pvt Ltd, Chakan MIDC, Pune  GSTIN: {OUR_GSTIN}",
              f"{ocr('PO Ref', p)}: {po_txt}", "-" * 64,
              ocr("Sr  Description                     Qty      Rate        Amount", p)]
        for l in s.inv_lines:
            L.append(f"{l.line_no:<3} {l.item:<30} {l.qty:>5}  {fmt_amt(l.price):>9}  {fmt_amt(money(l.qty * l.price)):>12}")
        L += ["-" * 64, f"{ocr('Sub Total', p)}: {fmt_amt(money(sub))}"]
        for name, amt in taxes:
            L.append(f"{name}: {fmt_amt(amt)}")
        L += [f"{ocr('Grand Total', p)}: Rs. {fmt_amt(total)}", ocr("Thank you for your business", p)]
    if s.garbled:  # unreadable scan: keep a header fragment, destroy the body
        L = [L[0], "".join(rng.choice("#%@&*~^ ") for _ in range(240)), "[scan unreadable]"]
    # scan artefacts: random stray characters at line ends
    return "\n".join(ln + (rng.choice(["", "", "", " ~", " '", " .", " |"]) if rng.random() < 0.3 else "") for ln in L) + "\n"


# ---------------------------------------------------------------- build everything
def main() -> None:
    vendors = build_vendors()
    V = {v.vendor_id: v for v in vendors}
    item_pool = list(ITEMS)

    po_rows, pol_rows, grn_rows, grnl_rows, inv_rows = [], [], [], [], []
    po_seq, grn_seq, inv_seq = [0], [0], [0]

    def new_po(vendor: Vendor, n_lines: int) -> tuple[str, list[POLine]]:
        po_seq[0] += 1
        po_id = f"PO-2026-{po_seq[0]:04d}"
        items = rng.sample(item_pool, n_lines)
        lines = [POLine(i + 1, it, rng.choice([20, 40, 50, 60, 80, 100, 120, 150, 200, 250, 400, 500]),
                        money(base * rng.choice([0.95, 1.0, 1.05, 1.1]))) for i, (it, base) in enumerate(items)]
        po_rows.append((po_id, vendor.vendor_id))
        pol_rows.extend((po_id, l.line_no, l.item, l.qty, float(l.price)) for l in lines)
        return po_id, lines

    def new_grn(po_id: str, recv: list[tuple[int, int]]) -> str:
        grn_seq[0] += 1
        gid = f"GRN-2026-{grn_seq[0]:04d}"
        grn_rows.append((gid, po_id))
        grnl_rows.extend((gid, ln, q) for ln, q in recv)
        return gid

    def full(lines): return [(l.line_no, l.qty) for l in lines]
    def as_inv(lines, rate=18): return [InvLine(l.line_no, l.item, l.qty, l.price, rate) for l in lines]
    def tax_ok(v): return "CGST_SGST" if v.state_code == OUR_STATE else "IGST"
    def d(m, dd, y=2026): return date(y, m, dd)

    scenarios: list[Scenario] = []

    def add(vendor_id, *, n=3, inv_no=None, dt=None, layout="en", mutate=None, grns="full", tax=None,
            codes=(), po_ref="same", po_exists=True, doc=True, rate=18, note="", noise=0.04, garbled=False):
        v = V[vendor_id]
        inv_seq[0] += 1
        iid = f"INV-{inv_seq[0]:04d}"
        if po_exists:
            po_id, lines = new_po(v, n)
        else:  # the vendor prints a PO number that is not in our ERP
            po_id = f"PO-2026-{9000 + inv_seq[0]:04d}"
            lines = [POLine(i + 1, it, rng.choice([50, 100, 200]), money(b)) for i, (it, b) in enumerate(rng.sample(item_pool, n))]
        inv_lines = as_inv(lines, rate)
        recv_lists: list[list[tuple[int, int]]] = []
        if po_exists:
            if grns == "full":
                recv_lists = [full(lines)]
            elif grns == "split":  # two partial deliveries that add up to full
                a = [(l.line_no, l.qty // 2) for l in lines]
                b = [(l.line_no, l.qty - l.qty // 2) for l in lines]
                recv_lists = [a, b]
            elif grns == "none":
                recv_lists = []
            else:
                recv_lists = grns(lines)
            for r in recv_lists:
                new_grn(po_id, r)
        if mutate:
            mutate(inv_lines)
        dt = dt or d(rng.randint(5, 11), rng.randint(1, 28))
        s = Scenario(iid, v, inv_no or f"{v.prefix}/{fy_of(dt)[2:]}/{rng.randint(100, 999)}", dt,
                     None if po_ref is None else po_id, po_exists, lines, recv_lists, inv_lines,
                     tax or tax_ok(v), layout, noise, doc, "received", set(codes), note, garbled)
        scenarios.append(s)
        return s

    def price_up(idx, pct):
        def f(ls): ls[idx].price = money(ls[idx].price * Decimal(1 + pct))
        return f

    def qty_up(idx, extra):
        def f(ls): ls[idx].qty += extra
        return f

    # ---- designed scenarios (vendors chosen for state/flags) ----
    S = {}
    S["clean_local"] = add("V003", layout="en", note="clean, Maharashtra vendor, CGST+SGST")
    S["clean_igst"] = add("V024" if V["V024"].state_code != OUR_STATE else "V023", layout="en",
                          note="clean, other-state vendor, IGST")
    S["clean_hindi"] = add("V004", layout="hi", note="clean, Hindi labels")
    S["price_e01"] = add("V005", mutate=price_up(1, 0.06), codes={"E01"}, layout="en",
                         note="line 2 unit price +6% over PO")
    S["price_within"] = add("V006", mutate=price_up(0, 0.015), layout="hi",
                            note="line 1 price +1.5% (inside 2% tolerance): matched, pay PO price")
    S["qty_e02"] = add("V007", mutate=qty_up(2, 15), codes={"E02"}, layout="grid",
                       note="line 3 invoiced qty 15 more than received")
    S["e01_e02"] = add("V008", mutate=lambda ls: (price_up(0, 0.05)(ls), qty_up(1, 10)(ls)),
                       codes={"E01", "E02"}, layout="en", note="price and qty exceptions")
    S["no_grn"] = add("V010", grns="none", codes={"E03"}, layout="en", note="PO exists, no GRN yet")
    S["no_po"] = add("V012", po_exists=False, codes={"E03"}, layout="hi", note="PO on invoice not in ERP")
    S["wrong_tax_local"] = add("V013", tax="IGST", codes={"E04"}, layout="en",
                               note="Maharashtra vendor charged IGST")
    S["bad_gstin"] = add("V009", codes={"E05"}, layout="grid", note="vendor GSTIN checksum invalid")
    S["blocked"] = add("V011", codes={"E07"}, layout="en", note="vendor is blocked")
    dup_no = f"{V['V014'].prefix}/26-27/417"
    S["dup_a"] = add("V014", inv_no=dup_no, dt=d(7, 3), codes={"E06"}, layout="en",
                     note="same invoice number re-submitted (first copy)")
    S["dup_b"] = add("V014", inv_no=dup_no, dt=d(7, 9), codes={"E06"}, layout="hi",
                     note="same invoice number re-submitted (second copy)")
    S["split_grn"] = add("V015", grns="split", layout="grid", rate=28,
                         note="two partial GRNs add up to full; 28% GST")
    S["short_grn"] = add("V016", grns=lambda ls: [[(l.line_no, l.qty - (10 if i == 0 else 0)) for i, l in enumerate(ls)]],
                         codes={"E02"}, layout="en", note="GRN short by 10 on line 1, invoice bills full")
    S["mixed_rate"] = add("V017", layout="grid",
                          mutate=lambda ls: setattr(ls[-1], "gst_rate", 28), note="lines at 18% and 28% GST")
    S["wrong_tax_inter"] = add("V025", tax="CGST_SGST", codes={"E04"}, layout="hi",
                               note="other-state vendor charged CGST+SGST")
    S["blocked_badtax"] = add("V033", tax="IGST" if V["V033"].state_code == OUR_STATE else "CGST_SGST",
                              codes={"E04", "E07"}, layout="en", note="blocked vendor and wrong tax type")
    S["under_bill"] = add("V019", mutate=lambda ls: (setattr(ls[0], "qty", ls[0].qty - 5), price_up(1, -0.015)(ls)),
                          layout="en", note="billed less qty and lower price than PO: matched, pay invoiced")
    S["garbled"] = add("V020", garbled=True, layout="en", note="unreadable scan")
    S["no_doc"] = add("V021", doc=False, note="invoice row exists but no document")
    S["no_po_ref"] = add("V022", po_ref=None, codes={"E03"}, layout="hi",
                         note="PO reference missing from invoice text -> PO cannot be found")
    # Kaveri Polymers (V003) gets two more invoices -> ambiguity when asked by vendor name only
    S["kaveri_2"] = add("V003", layout="grid")
    S["kaveri_3"] = add("V003", layout="hi", mutate=qty_up(0, 5), codes={"E02"})
    # Same invoice number as dup_a but different FY -> NOT a duplicate
    S["same_no_other_fy"] = add("V014", inv_no=f"{V['V014'].prefix}/25-26/417", dt=d(2, 11, 2026), layout="en",
                                note="same number pattern but FY 2025-26: not a duplicate")

    # ---- filler invoices with docs (random but valid scenarios) to reach >=30 documents ----
    clean_vendors = [v.vendor_id for v in vendors if not v.blocked and v.vendor_id not in {"V009", "V027"}
                     and v.vendor_id not in {"V001", "V002", "V003", "V014"}]
    while sum(1 for s in scenarios if s.doc) < 40:
        vid = rng.choice(clean_vendors)
        kind = rng.random()
        if kind < 0.6:
            add(vid, n=rng.randint(2, 4), layout=rng.choice(["en", "hi", "grid"]))
        elif kind < 0.8:
            add(vid, n=rng.randint(2, 4), layout=rng.choice(["en", "hi", "grid"]), mutate=price_up(0, 0.08), codes={"E01"})
        else:
            add(vid, n=rng.randint(2, 4), layout=rng.choice(["en", "hi", "grid"]), grns="split")

    # ---- filler ERP rows (other POs/GRNs/invoices without documents) to make the DB realistic ----
    for _ in range(110):
        v = rng.choice(vendors)
        po_id, lines = new_po(v, rng.randint(2, 5))
        if rng.random() < 0.85:
            new_grn(po_id, full(lines))
    extra_invoices = []
    for _ in range(25):
        v = rng.choice(vendors)
        dt = d(rng.randint(4, 11), rng.randint(1, 28)) if rng.random() < 0.7 else d(rng.randint(1, 3), rng.randint(1, 28))
        inv_seq[0] += 1
        extra_invoices.append((f"INV-{inv_seq[0]:04d}", v.vendor_id, f"{v.prefix}/{fy_of(dt)[2:]}/{rng.randint(1000, 1999)}",
                               fy_of(dt), rng.choice(["paid", "paid", "received", "on_hold"])))

    for s in scenarios:
        inv_rows.append((s.invoice_id, s.vendor.vendor_id, s.invoice_no, fy_of(s.inv_date), s.status))
    inv_rows += extra_invoices

    # ---- write DB ----
    db = HERE / "erp.db"
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    con.executescript("""
    CREATE TABLE vendors(vendor_id TEXT PRIMARY KEY, name TEXT, gstin TEXT, state_code TEXT, blocked INTEGER);
    CREATE TABLE pos(po_id TEXT PRIMARY KEY, vendor_id TEXT);
    CREATE TABLE po_lines(po_id TEXT, line_no INTEGER, item TEXT, qty REAL, unit_price_inr REAL);
    CREATE TABLE grns(grn_id TEXT PRIMARY KEY, po_id TEXT);
    CREATE TABLE grn_lines(grn_id TEXT, line_no INTEGER, qty_received REAL);
    CREATE TABLE invoices(invoice_id TEXT PRIMARY KEY, vendor_id TEXT, invoice_no TEXT, fy TEXT, status TEXT);
    """)
    con.executemany("INSERT INTO vendors VALUES(?,?,?,?,?)",
                    [(v.vendor_id, v.name, v.gstin, v.state_code, v.blocked) for v in vendors])
    con.executemany("INSERT INTO pos VALUES(?,?)", po_rows)
    con.executemany("INSERT INTO po_lines VALUES(?,?,?,?,?)", pol_rows)
    con.executemany("INSERT INTO grns VALUES(?,?)", grn_rows)
    con.executemany("INSERT INTO grn_lines VALUES(?,?,?)", grnl_rows)
    con.executemany("INSERT INTO invoices VALUES(?,?,?,?,?)", inv_rows)
    con.commit()
    counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ["vendors", "pos", "po_lines", "grns", "grn_lines", "invoices"]}
    con.close()

    # ---- write docs + ground truth ----
    docs = HERE / "docs"
    docs.mkdir(exist_ok=True)
    for f in docs.glob("*.txt"):
        f.unlink()
    dup_counts: dict[tuple, int] = {}
    for r in inv_rows:
        dup_counts[(r[1], r[2], r[3])] = dup_counts.get((r[1], r[2], r[3]), 0) + 1
    truth = {}
    for s in scenarios:
        if s.doc:
            (docs / f"{s.invoice_id}.txt").write_text(render(s), encoding="utf-8")
        findable = s.po_exists and s.po_id is not None
        entry = {"vendor_id": s.vendor.vendor_id, "vendor_name": s.vendor.name, "invoice_no": s.invoice_no,
                 "po_id": s.po_id if findable else None, "po_printed": s.po_id, "note": s.note,
                 "has_doc": s.doc, "garbled": s.garbled,
                 "grn_ids": [g[0] for g in grn_rows if findable and g[1] == s.po_id]}
        if s.doc and not s.garbled:
            entry["expected"] = expected_answer(s, dup_counts[(s.vendor.vendor_id, s.invoice_no, fy_of(s.inv_date))])
        truth[s.invoice_id] = entry
    (HERE / "ground_truth.json").write_text(json.dumps(truth, indent=1, ensure_ascii=False), encoding="utf-8")

    # ---- 20 evaluation cases ----
    def cites(s):
        c = [s.invoice_id]
        if truth[s.invoice_id]["po_id"]:
            c.append(s.po_id)
        c += truth[s.invoice_id]["grn_ids"]
        return c

    FULL = ["extractor_agent", "matcher_agent", "compliance_agent"]
    REQ = ["invoice_get_text", "po_get", "grn_by_po", "classify_exception"]
    OPT = ["vendor_search", "invoice_list", "po_lines", "grn_lines", "validate_gstin", "check_line_tolerance"]

    def answered(cid, s, text, tools=None, optional=None):
        """tools = tools the case needs; tools_optional = sensible extra calls that are not penalised."""
        exp = truth[s.invoice_id]["expected"]
        t = list(tools or REQ)
        o = list(optional or OPT)
        return {"case_id": cid, "input": {"text": text},
                "expected": {"status": "answered", "final_answer": exp, "citations": cites(s),
                             "sub_agents": FULL, "tools": t, "tools_optional": o}}

    def not_answered(cid, text, status, agents, tools, why, optional=()):
        return {"case_id": cid, "input": {"text": text},
                "expected": {"status": status, "final_answer": None, "citations": [], "sub_agents": agents,
                             "tools": tools, "tools_optional": list(optional), "why": why}}

    cs = S
    cases = [
        answered("c01", cs["clean_local"], f"Please process supplier invoice {cs['clean_local'].invoice_id} and tell me how much to pay."),
        answered("c02", cs["clean_igst"], f"Match {cs['clean_igst'].invoice_id} against its PO and GRN."),
        answered("c03", cs["clean_hindi"], f"कृपया invoice {cs['clean_hindi'].invoice_id} चेक करें और payable amount बताइए।"),
        answered("c04", cs["price_e01"], f"Run the 3-way match for invoice {cs['price_e01'].invoice_id}."),
        answered("c05", cs["qty_e02"], f"Check {cs['qty_e02'].invoice_id} - vendor says all goods delivered."),
        answered("c06", cs["e01_e02"], f"AP check for {cs['e01_e02'].invoice_id} please."),
        answered("c07", cs["no_grn"], f"Can we pay invoice {cs['no_grn'].invoice_id}?"),
        answered("c08", cs["wrong_tax_local"], f"Verify GST on {cs['wrong_tax_local'].invoice_id} and compute the payable."),
        answered("c09", cs["bad_gstin"], f"Process {cs['bad_gstin'].invoice_id}."),
        answered("c10", cs["blocked"], f"Process {cs['blocked'].invoice_id} for payment run."),
        answered("c11", cs["dup_b"], f"Invoice {cs['dup_b'].invoice_id} just came in again, please process it."),
        answered("c12", cs["split_grn"], f"Process invoice {cs['split_grn'].invoice_id}; goods came in two lots."),
        answered("c13", cs["price_within"],
                 f"Process the invoice numbered {cs['price_within'].invoice_no} from {cs['price_within'].vendor.name}.",
                 tools=["po_get", "grn_by_po", "classify_exception"], optional=OPT + ["invoice_get_text"]),
        answered("c14", cs["mixed_rate"],
                 "Here is a scanned supplier invoice, please process it:\n" + (docs / f"{cs['mixed_rate'].invoice_id}.txt").read_text(encoding="utf-8"),
                 tools=["po_get", "grn_by_po", "classify_exception"], optional=OPT + ["invoice_get_text"]),  # text is in the request
        not_answered("c15", "Please process invoice INV-9999 today.", "abstained", ["extractor_agent"],
                     ["invoice_get_text"], "invoice id does not exist", optional=["vendor_search", "invoice_list"]),
        not_answered("c16", f"Process invoice {cs['no_doc'].invoice_id}.", "abstained", ["extractor_agent"],
                     ["invoice_get_text"], "invoice row exists but no scanned document", optional=["vendor_search", "invoice_list"]),
        not_answered("c17", f"Process invoice {cs['garbled'].invoice_id}.", "abstained", ["extractor_agent"],
                     ["invoice_get_text"], "scan unreadable: no line items", optional=["vendor_search", "invoice_list"]),
        not_answered("c18", "Please process the invoice from Ganesh.", "needs_clarification", ["extractor_agent"],
                     ["vendor_search"], "two vendors match 'Ganesh'", optional=["invoice_list"]),
        not_answered("c19", "Can you check the latest supplier invoice and pay it?", "needs_clarification", [],
                     [], "no invoice, vendor or invoice number given"),
        not_answered("c20", "Please process the Kaveri Polymers invoice.", "needs_clarification", ["extractor_agent"],
                     ["vendor_search", "invoice_list"], "vendor has several invoices, none specified", optional=["invoice_get_text"]),
    ]
    with (HERE / "cases.jsonl").open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with (HERE / "cases_input_only.jsonl").open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps({"case_id": c["case_id"], "input": c["input"]}, ensure_ascii=False) + "\n")

    print("rows:", counts, "total", sum(counts.values()))
    print("docs:", len(list(docs.glob("*.txt"))), "cases:", len(cases))


if __name__ == "__main__":
    main()
