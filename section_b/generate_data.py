"""Generate synthetic noisy Hindi+English GST invoice header dataset for Section B.

Produces:
- section_b/data/train.jsonl (1,500 rows)
- section_b/data/val.jsonl (200 rows)
- section_b/data/test.jsonl (200 rows)
Each input is strictly 80-200 words with realistic OCR scan noise and mixed Hindi/English labels.
Disjoint vendor names and phrasing styles are held out for val and test splits.
"""

from __future__ import annotations

import json
import random
import re
from datetime import date, timedelta
from pathlib import Path

RNG = random.Random(202612)
OUT_DIR = Path(__file__).resolve().parent / "data"

DOC_TYPES = [
    ("tax_invoice", ["TAX INVOICE", "कर बीजक / TAX INVOICE", "G.S.T. TAX INVOICE", "ORIGINAL TAX INVOICE"]),
    ("proforma_invoice", ["PROFORMA INVOICE", "प्रोफार्मा बीजक / PROFORMA INVOICE", "PRO-FORMA QUOTATION INVOICE"]),
    ("credit_note", ["CREDIT NOTE", "क्रेडिट नोट / CREDIT NOTE", "GST CREDIT ADJUSTMENT NOTE"]),
    ("debit_note", ["DEBIT NOTE", "डेबिट नोट / DEBIT NOTE", "GST DEBIT SUPPLEMENTARY NOTE"]),
    ("delivery_challan", ["DELIVERY CHALLAN", "डिलीवरी चालान / DELIVERY CHALLAN", "GOODS DELIVERY CHALLAN"]),
    ("bill_of_supply", ["BILL OF SUPPLY", "आपूर्ति बिल / BILL OF SUPPLY", "COMPOSITION BILL OF SUPPLY"]),
]

PAYMENT_MODES = [
    ("neft", ["NEFT", "NEFT Bank Transfer", "एनईएफटी / NEFT"]),
    ("rtgs", ["RTGS", "RTGS Clearing", "आरटीजीएस / RTGS"]),
    ("upi", ["UPI", "UPI / BHIM QR", "यूपीआई / UPI Instant"]),
    ("cheque", ["Cheque", "A/c Payee Cheque", "चेक / Cheque"]),
    ("cash", ["Cash", "Cash Paid", "नकद / Cash"]),
    ("credit", ["Credit", "30 Days Credit", "उधार / Credit (Net 30)"]),
]

TRAIN_VENDORS = [
    "Shree Ganesh Auto Forge Pvt Ltd",
    "Mahalaxmi Industrial Fasteners",
    "Narmada Precision Castings LLP",
    "Kaveri Hydraulics & Valves",
    "Deccan Clutch Systems India",
    "Surya Sintered Components Pvt Ltd",
    "Chola Gear & Axle Works",
    "Vindhya Rubber & Gaskets",
    "Sahyadri Metal Stamping Co",
    "Aravalli Bearing House",
    "Panchganga CNC Turnings",
    "Godavari Alloy Foundry",
    "Sutlej Automotive Electricals",
    "Yamuna Piston Rings Pvt Ltd",
    "Hooghly Engineering Enterprises",
    "Sabarmati Brake Linings",
    "Malwa Drivetrain Forgings",
    "Koyna Sheet Metal Industries",
    "Vaigai Precision Tools LLP",
    "Krishna Die Castings Co",
    "Indrayani Polymer Seals",
    "Wardha Press & Tooling",
    "Periyar Elastomer Works",
    "Chambal Helical Springs",
    "Mahanadi Heat Treaters",
    "Konkan Precision Bolts",
    "Satpura Camshaft Tech",
    "Ambala Auto Gauges Pvt Ltd",
    "Palakkad Control Cables",
    "Kutch Bearing Housings",
]

VAL_VENDORS = [
    "Nizamabad Auto Castings Pvt Ltd",
    "Bhimashankar Axle Forgings",
    "Cauvery Valve & Bushings",
    "Tapi Industrial Seals LLP",
    "Mandovi Precision Gears",
    "Tungabhadra Spring Tech",
    "Gomti Polymer Components",
    "Pimpri Surface Coatings Co",
]

TEST_VENDORS = [
    "Navsari Precision Bearings Pvt Ltd",
    "Rourkela Forge & Alloys",
    "Coimbatore CNC Components LLP",
    "Nashik Auto Stampings Co",
    "Faridabad Clutch Assemblies",
    "Belgaum Cast Iron Works",
    "Hosur Transmission Gears",
    "Aurangabad Fastener Tech",
]

CITIES = [
    ("Pune", "Maharashtra", "27", "411019"),
    ("Ahmedabad", "Gujarat", "24", "380015"),
    ("Bengaluru", "Karnataka", "29", "560058"),
    ("Chennai", "Tamil Nadu", "33", "600032"),
    ("Gurugram", "Haryana", "06", "122015"),
    ("New Delhi", "Delhi", "07", "110020"),
    ("Hyderabad", "Telangana", "36", "500037"),
    ("Kolkata", "West Bengal", "19", "700053"),
    ("Indore", "Madhya Pradesh", "23", "452010"),
    ("Ludhiana", "Punjab", "03", "141003"),
]

GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _gstin_check(first14: str) -> str:
    factor, total, mod = 2, 0, 36
    for ch in reversed(first14):
        add = factor * GSTIN_CHARS.index(ch)
        factor = 1 if factor == 2 else 2
        total += (add // mod) + (add % mod)
    return GSTIN_CHARS[(mod - (total % mod)) % mod]


def make_gstin(state_code: str) -> str:
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    pan = (
        "".join(RNG.choice(letters) for _ in range(3))
        + RNG.choice("CPHF")
        + RNG.choice(letters)
        + f"{RNG.randint(1000, 9999)}"
        + RNG.choice(letters)
    )
    first14 = f"{state_code}{pan}{RNG.randint(1, 9)}Z"
    return first14 + _gstin_check(first14)


def format_date_variant(d: date) -> str:
    fmt = RNG.choice(["iso", "dmy_slash", "dmy_dash", "mon_text", "dot"])
    if fmt == "iso":
        return d.strftime("%Y-%m-%d")
    if fmt == "dmy_slash":
        return d.strftime("%d/%m/%Y")
    if fmt == "dmy_dash":
        return d.strftime("%d-%m-%Y")
    if fmt == "mon_text":
        return d.strftime("%d-%b-%Y")
    return d.strftime("%d.%m.%Y")


def format_inr_variant(val: float) -> str:
    style = RNG.choice(["plain", "comma_rs", "inr_sym", "indian_comma"])
    if style == "plain":
        return f"INR {val:.2f}"
    if style == "inr_sym":
        return f"Rs. {val:,.2f}"
    if style == "comma_rs":
        return f"₹ {val:,.2f}/-"
    # Indian lakh comma grouping
    whole, dec = f"{val:.2f}".split(".")
    if len(whole) > 3:
        last3 = whole[-3:]
        rest = whole[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        grouped = ",".join(groups) + "," + last3
    else:
        grouped = whole
    return f"INR {grouped}.{dec}"


def inject_label_ocr_noise(text: str) -> str:
    """Apply realistic OCR scan artifacts to labels/headers without corrupting target field values."""
    replacements = [
        ("TAX INVOICE", RNG.choice(["TAX INV0ICE", "TAX  INVOICE", "T4X INVOICE"])),
        ("Invoice", RNG.choice(["Invo1ce", "lnvoice", "Invoice"])),
        ("Supplier", RNG.choice(["Suppl1er", "Suppiier", "Supplier"])),
        ("GSTIN", RNG.choice(["GSTlN", "G5TIN", "GSTIN"])),
        ("Total", RNG.choice(["Tota1", "T0tal", "Total"])),
        ("Payment", RNG.choice(["Payrnent", "Payment", "Paym3nt"])),
        ("Receiver", RNG.choice(["Rece1ver", "Receiver"])),
        ("Account", RNG.choice(["Acc0unt", "Account"])),
    ]
    out = text
    for old, new in replacements:
        if old in out and RNG.random() < 0.45:
            out = out.replace(old, new, 1)
    # Random double spaces / pipe jitter on lines
    noisy_lines = []
    for line in out.splitlines():
        if RNG.random() < 0.25:
            line = line.replace(": ", " :  ")
        noisy_lines.append(line)
    return "\n".join(noisy_lines)


def make_row(row_id: str, vendors: list[str], split_style: str) -> dict:
    doc_type, doc_labels = RNG.choice(DOC_TYPES)
    doc_label = RNG.choice(doc_labels)
    pay_mode, pay_labels = RNG.choice(PAYMENT_MODES)
    pay_label = RNG.choice(pay_labels)
    vendor = RNG.choice(vendors)
    city, state_name, state_code, pin = RNG.choice(CITIES)
    gstin = make_gstin(state_code)
    inv_date = date(2025, 4, 1) + timedelta(days=RNG.randint(0, 600))
    date_str = format_date_variant(inv_date)

    # Compute realistic subtotal + GST = total_inr
    qty = RNG.randint(10, 450)
    rate = round(RNG.uniform(45.0, 1850.0), 2)
    taxable = round(qty * rate, 2)
    gst_pct = RNG.choice([5, 12, 18, 28])
    gst_amt = round(taxable * gst_pct / 100.0, 2)
    total_inr = round(taxable + gst_amt, 2)
    total_str = format_inr_variant(total_inr)

    # Deliberately omit 0, 1, or 2 fields in ~22% of rows so model learns null handling cleanly
    drop_pool = []
    if RNG.random() < 0.22:
        k = RNG.choice([1, 1, 2])
        drop_pool = RNG.sample(["payment_mode", "gstin", "invoice_date", "total_inr", "vendor_name"], k=k)

    bilingual = RNG.random() < 0.65
    inv_no = f"INV/{inv_date.year % 100:02d}-{RNG.randint(1001, 9999)}"
    irn = "".join(RNG.choice("0123456789abcdef") for _ in range(24))
    hsn = RNG.choice(["87089900", "73181500", "84834000", "40169390", "84821090"])

    # Filler boilerplate to stay authentically 80-200 words (matching real Indian GST invoice headers)
    if split_style == "test_alt":
        # Held-out phrasing templates for test generalization
        lines = [
            f"[SCAN PAGE 1 | DPI 300 | ORIENTATION OK] === {doc_label} ===",
            f"Document Serial: {inv_no} | IRN Ref: {irn} | HSN Code: {hsn}",
            (f"विक्रेता विवरण / Issuing Party: {vendor}" if "vendor_name" not in drop_pool else "विक्रेता विवरण / Issuing Party: [STAMP SMUDGED]"),
            f"Registered Works: Plot {RNG.randint(12, 99)}, MIDC Industrial Estate, {city}, {state_name} - {pin}, India.",
            (f"जीएसटी पंजीकरण / GSTIN No: {gstin} (State Code {state_code})" if "gstin" not in drop_pool else "GST Registration: Applied / Not Printed on Header"),
            (f"दस्तावेज़ तिथि / Document Date: {date_str}" if "invoice_date" not in drop_pool else "Document Date: [ILLEGIBLE CORNER]"),
            f"Consignee / Receiver: Vridhi Components Pvt Ltd, Plot B-14, Chakan Phase II, Pune, Maharashtra 410501 (GSTIN: 27AABCV4821M1Z5).",
            f"Dispatch & Transport: By Road via Bharat Logistics, LR No. BLR-{RNG.randint(1000,9999)}, E-Way Bill verified at checkpost.",
            (f"भुगतान की शर्तें / Settlement Mode: {pay_label}" if "payment_mode" not in drop_pool else "Settlement Terms: Standard Vendor Agreement Applies."),
            f"Item Summary: Auto Component Batch ({qty} Nos @ INR {rate:.2f}, Taxable Rs. {taxable:.2f}, GST {gst_pct}% Rs. {gst_amt:.2f}).",
            (f"कुल देय राशि / Net Payable Amount: {total_str}" if "total_inr" not in drop_pool else "Net Payable Amount: Pending final reconciliation."),
            "Terms: Subject to Pune jurisdiction. Goods once sold will be governed by Purchase Order quality clause.",
        ]
    else:
        lines = [
            f"[OCR HEADER SCAN | CONF {RNG.uniform(0.81, 0.96):.2f}] *** {doc_label} ***",
            (f"{'विक्रेता का नाम / ' if bilingual else ''}Vendor Name: {vendor}" if "vendor_name" not in drop_pool else "Vendor Header: [LOGO TORN AT TOP]"),
            f"Address: Plot No. {RNG.randint(1, 220)}, Sector {RNG.randint(1, 18)}, Industrial Area, {city}, {state_name} {pin}.",
            (f"{'जीएसटीआईएन / ' if bilingual else ''}Supplier GSTIN: {gstin} | State: {state_name} ({state_code})" if "gstin" not in drop_pool else "Supplier GSTIN: Not Mentioned on Copy"),
            f"Document Ref No: {inv_no} | HSN/SAC: {hsn} | Ack Ref: {irn[:16]}",
            (f"{'बीजक दिनांक / ' if bilingual else ''}Invoice Date: {date_str}" if "invoice_date" not in drop_pool else "Date of Issue: [BLURRED STAMP]"),
            "Buyer / Bill To: Vridhi Components Pvt Ltd, Chakan MIDC, Pune 410501, Maharashtra (State Code: 27, GSTIN: 27AABCV4821M1Z5).",
            "Place of Supply & Dispatch: Goods inspected at inward gate with standard packing slip and quality test certificate attached.",
            (f"{'भुगतान का प्रकार / ' if bilingual else ''}Payment Mode: {pay_label}" if "payment_mode" not in drop_pool else "Payment Instructions: Refer master supplier contract."),
            f"Line Summary: Precision Auto Parts ({qty} Units, Taxable Value INR {taxable:.2f}, GST @ {gst_pct}% = INR {gst_amt:.2f}).",
            (f"{'कुल राशि / ' if bilingual else ''}Total Invoice Value: {total_str}" if "total_inr" not in drop_pool else "Total Invoice Value: To be confirmed on page 2."),
            "Declaration: Certified that particulars given above are true and correct. Authorized Signatory for supplier.",
        ]

    raw_text = "\n".join(lines)
    noisy_text = inject_label_ocr_noise(raw_text)

    # Guarantee word count is strictly within [80, 200]
    wc = len(noisy_text.split())
    if wc < 80:
        noisy_text += "\nAdditional Note: Please quote the reference number on all future correspondence and inward gate passes at the factory."
    elif wc > 200:
        words = noisy_text.split()[:195]
        noisy_text = " ".join(words)

    output = {
        "doc_type": doc_type,
        "payment_mode": None if "payment_mode" in drop_pool else pay_mode,
        "vendor_name": None if "vendor_name" in drop_pool else vendor,
        "gstin": None if "gstin" in drop_pool else gstin,
        "invoice_date": None if "invoice_date" in drop_pool else inv_date.strftime("%Y-%m-%d"),
        "total_inr": None if "total_inr" in drop_pool else total_inr,
    }
    return {"id": row_id, "input": noisy_text, "output": output}


def generate_splits(train_n: int = 1500, val_n: int = 200, test_n: int = 200) -> dict[str, int]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = [
        ("train.jsonl", train_n, TRAIN_VENDORS, "train", "TR"),
        ("val.jsonl", val_n, VAL_VENDORS, "val", "VL"),
        ("test.jsonl", test_n, TEST_VENDORS, "test_alt", "TS"),
    ]
    summary = {}
    for fname, count, vendors, style, prefix in splits:
        path = OUT_DIR / fname
        with path.open("w", encoding="utf-8") as f:
            for i in range(1, count + 1):
                row = make_row(f"{prefix}-{i:04d}", vendors, style)
                wc = len(row["input"].split())
                assert 80 <= wc <= 200, f"{row['id']} word count {wc} outside 80-200"
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary[fname] = count
    return summary


if __name__ == "__main__":
    print("Generated Section B dataset:", generate_splits())
