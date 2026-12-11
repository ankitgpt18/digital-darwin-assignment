"""Generate synthetic SQLite database and messy OCR invoice text documents for Section A.

Creates >= 500 SQLite rows across the exact required schema and >= 30 invoice text files
(including mixed Hindi/English labels and OCR scan noise) covering clean matches and
exceptions E01 through E07.
"""

from __future__ import annotations

import os
import random
import sqlite3
from pathlib import Path

RNG = random.Random(42)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("DATA_DB", BASE_DIR / "vridhi.db"))
DOCS_DIR = Path(os.getenv("DOCS_DIR", BASE_DIR / "docs"))

GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def compute_gstin_check_digit(first14: str) -> str:
    """Compute official Indian GSTIN mod-36 check character for the first 14 chars."""
    factor = 2
    total = 0
    mod = 36
    for ch in reversed(first14):
        code_point = GSTIN_CHARS.index(ch)
        addend = factor * code_point
        factor = 1 if factor == 2 else 2
        addend = (addend // mod) + (addend % mod)
        total += addend
    remainder = total % mod
    check_code = (mod - remainder) % mod
    return GSTIN_CHARS[check_code]


def make_valid_gstin(state_code: str, seed_idx: int) -> str:
    """Build a syntactically and checksum-valid 15-character GSTIN."""
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    pan_prefix = "".join(letters[(seed_idx * 7 + i * 3) % len(letters)] for i in range(3))
    pan_type = "C"  # Company
    pan_fifth = letters[(seed_idx * 5 + 2) % len(letters)]
    digits = f"{1000 + (seed_idx * 137) % 8999:04d}"
    pan_last = letters[(seed_idx * 11 + 1) % len(letters)]
    entity = str(1 + (seed_idx % 9))
    first14 = f"{state_code}{pan_prefix}{pan_type}{pan_fifth}{digits}{pan_last}{entity}Z"
    return first14 + compute_gstin_check_digit(first14)


VENDORS_SPEC = [
    ("V001", "Bharat Forge Fasteners Pvt Ltd", "27", 0, True),
    ("V002", "Sahyadri Precision Gears Ltd", "27", 0, True),
    ("V003", "Deccan Castings & Alloys", "27", 0, True),
    ("V004", "Kaveri Bearings India Pvt Ltd", "29", 0, True),
    ("V005", "Narmada Rubber Seals Co", "24", 0, True),
    ("V006", "Yamuna Auto Components", "07", 0, True),
    ("V007", "Chola Brake Systems Pvt Ltd", "33", 0, True),
    ("V008", "Aravalli Shafts & Axles", "06", 0, True),
    ("V009", "Godavari Stamping Works", "27", 1, True),   # Blocked vendor
    ("V010", "Indrayani Valve Tech", "27", 0, False),     # Invalid GSTIN
    ("V011", "Surya Piston & Rings", "24", 0, True),
    ("V012", "Vindhya Clutch & Friction", "23", 0, True),
    ("V013", "Panchganga Forgings", "27", 0, True),
    ("V014", "Mula-Mutha CNC Turnings", "27", 0, True),
    ("V015", "Tungabhadra Springs Pvt Ltd", "29", 1, True),  # Blocked vendor
    ("V016", "Tapi Industrial Gaskets", "24", 0, False),     # Invalid GSTIN
    ("V017", "Hooghly Auto Electricals", "19", 0, True),
    ("V018", "Sutlej Machining Corp", "03", 0, True),
    ("V019", "Sabarmati Sintered Metals", "24", 0, True),
    ("V020", "Konkan Sheet Metal Works", "27", 0, True),
    ("V021", "Malwa Drivetrain Solutions", "23", 0, True),
    ("V022", "Koyna Hydraulics Pvt Ltd", "27", 0, True),
    ("V023", "Vaigai Precision Tools", "33", 0, True),
    ("V024", "Gomti Auto Polymers", "09", 1, True),       # Blocked vendor
    ("V025", "Krishna Die Castings", "36", 0, True),
    ("V026", "Satpura Industrial Fasteners", "27", 0, True),
    ("V027", "Mandovi Marine & Auto", "30", 0, False),    # Invalid GSTIN
    ("V028", "Bhimashankar Axle Components", "27", 0, True),
    ("V029", "Cauvery Alloy Wheels", "29", 0, True),
    ("V030", "Mahanadi Heat Treatment", "21", 0, True),
    ("V031", "Wardha Auto Pressings", "27", 0, True),
    ("V032", "Chambal Precision Springs", "08", 0, True),
    ("V033", "Periyar Elastomers", "32", 0, True),
    ("V034", "Nizamabad Foundry Works", "36", 0, True),
    ("V035", "Indus Control Cables", "06", 0, True),
    ("V036", "Vidarbha Gear Cutters", "27", 1, True),     # Blocked vendor
    ("V037", "Palakkad Precision Bolts", "32", 0, True),
    ("V038", "Kutch Bearing Housings", "24", 0, True),
    ("V039", "Pimpri Surface Coatings", "27", 0, True),
    ("V040", "Ambala Auto Gauges", "06", 0, True),
]

ITEMS_CATALOG = [
    ("M12 Flange Bolt Grade 10.9", 45.00),
    ("Crankshaft Oil Seal 42x60x8", 185.00),
    ("Clutch Friction Plate 215mm", 1240.00),
    ("Helical Pinion Gear 24T", 890.00),
    ("Deep Groove Ball Bearing 6205", 310.00),
    ("Front Disc Brake Pad Set", 760.00),
    ("Piston Compression Ring Kit", 540.00),
    ("Rear Axle Hub Spindle", 1620.00),
    ("Exhaust Manifold Gasket", 125.00),
    ("Valve Tappet Guide Bush", 95.00),
    ("Timing Chain Tensioner Arm", 430.00),
    ("Suspension Lower Control Bush", 265.00),
    ("Flywheel Ring Gear 112T", 1480.00),
    ("Hydraulic Master Cylinder Kit", 675.00),
    ("Camshaft Sprocket 36T", 520.00),
]

INVALID_GSTINS = {
    "V010": "27AAACI1234F1A",      # 14 chars + wrong 14th char
    "V016": "2499999ABCD1Z5",      # PAN digits/letters swapped
    "V027": "00AABCM4567K1Z9",     # Invalid state code 00
}


def build_ocr_invoice_text(
    *,
    invoice_id: str,
    invoice_no: str,
    fy: str,
    vendor_id: str,
    vendor_name: str,
    gstin: str,
    state_code: str,
    po_id: str | None,
    lines: list[dict],
    tax_mode: str,
    gst_rate_pct: int,
    bilingual: bool,
    noisy: bool,
) -> str:
    """Format a realistic (optionally noisy and Hindi+English) scanned invoice text."""
    subtotal = sum(round(l["qty"] * l["unit_price_inr"], 2) for l in lines)
    gst_amt = round(subtotal * gst_rate_pct / 100.0, 2)
    grand_total = round(subtotal + gst_amt, 2)

    if tax_mode == "CGST_SGST":
        half_pct = gst_rate_pct / 2.0
        half_amt = round(gst_amt / 2.0, 2)
        tax_block = (
            f"CGST ({half_pct:g}%): INR {half_amt:.2f}\n"
            f"SGST ({half_pct:g}%): INR {half_amt:.2f}"
        )
        if bilingual:
            tax_block = (
                f"सीजीएसटी / CGST @ {half_pct:g}% : Rs. {half_amt:.2f}\n"
                f"एसजीएसटी / SGST @ {half_pct:g}% : Rs. {half_amt:.2f}"
            )
    else:
        tax_block = f"IGST ({gst_rate_pct}%): INR {gst_amt:.2f}"
        if bilingual:
            tax_block = f"आईजीएसटी / IGST @ {gst_rate_pct}% : Rs. {gst_amt:.2f}"

    header = (
        f"*** कर बीजक / TAX INVOICE (SCANNED COPY) ***\n"
        f"विक्रेता / Supplier: {vendor_name} (ID: {vendor_id})\n"
        f"जीएसटीआईएन / GSTIN: {gstin}   |   State Code: {state_code}\n"
        f"क्रेता / Buyer: Vridhi Components Pvt Ltd, Chakan MIDC, Pune - State Code: 27\n"
        f"बीजक संख्या / Invoice No: {invoice_no}   |   Invoice ID: {invoice_id}   |   वित्तीय वर्ष / FY: {fy}\n"
        f"खरीद आदेश / PO Ref: {po_id if po_id else 'N/A'}\n"
        f"------------------------------------------------------------\n"
        f"Line | Item Description / विवरण | मात्रा Qty | दर Rate (INR) | Amount\n"
    ) if bilingual else (
        f"TAX INVOICE - ORIGINAL FOR RECIPIENT\n"
        f"Supplier: {vendor_name} ({vendor_id})\n"
        f"GSTIN: {gstin} | Supplier State Code: {state_code}\n"
        f"Bill To: Vridhi Components Pvt Ltd, Pune (State Code: 27)\n"
        f"Invoice No: {invoice_no} | Internal Ref: {invoice_id} | FY: {fy}\n"
        f"PO Number: {po_id if po_id else 'NOT MENTIONED'}\n"
        f"------------------------------------------------------------\n"
        f"Line | Item | Qty | Unit Price (INR) | Line Total\n"
    )

    line_rows = []
    for l in lines:
        amt = round(l["qty"] * l["unit_price_inr"], 2)
        sep = " | " if not noisy else "  |  "
        line_rows.append(
            f"{l['line_no']}{sep}{l['item']}{sep}{l['qty']}{sep}{l['unit_price_inr']:.2f}{sep}{amt:.2f}"
        )

    footer = (
        f"------------------------------------------------------------\n"
        f"{'कर योग्य राशि / ' if bilingual else ''}Taxable Subtotal: INR {subtotal:.2f}\n"
        f"{tax_block}\n"
        f"{'कुल देय राशि / ' if bilingual else ''}Grand Total: INR {grand_total:.2f}\n"
    )

    text = header + "\n".join(line_rows) + "\n" + footer
    if noisy:
        # Subtle OCR scan artifacts (double spaces, stray pipe/underscore, line breaks) without corrupting numbers/IDs
        text = text.replace(" | ", "  | ").replace("----", "-- --")
        text = "[OCR-SCAN CONFIDENCE: 0.87 | PAGE 1/1]\n" + text
    return text


def generate_all(db_path: Path = DB_PATH, docs_dir: Path = DOCS_DIR) -> dict[str, int]:
    """Create the SQLite database and invoice documents cleanly."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    if db_path.exists():
        db_path.unlink()
    for old_txt in docs_dir.glob("*.txt"):
        old_txt.unlink()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE vendors (
            vendor_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            gstin TEXT NOT NULL,
            state_code TEXT NOT NULL,
            blocked INTEGER NOT NULL CHECK (blocked IN (0, 1))
        );
        CREATE TABLE pos (
            po_id TEXT PRIMARY KEY,
            vendor_id TEXT NOT NULL,
            FOREIGN KEY (vendor_id) REFERENCES vendors(vendor_id)
        );
        CREATE TABLE po_lines (
            po_id TEXT NOT NULL,
            line_no INTEGER NOT NULL,
            item TEXT NOT NULL,
            qty INTEGER NOT NULL,
            unit_price_inr REAL NOT NULL,
            PRIMARY KEY (po_id, line_no),
            FOREIGN KEY (po_id) REFERENCES pos(po_id)
        );
        CREATE TABLE grns (
            grn_id TEXT PRIMARY KEY,
            po_id TEXT NOT NULL,
            FOREIGN KEY (po_id) REFERENCES pos(po_id)
        );
        CREATE TABLE grn_lines (
            grn_id TEXT NOT NULL,
            line_no INTEGER NOT NULL,
            qty_received INTEGER NOT NULL,
            PRIMARY KEY (grn_id, line_no),
            FOREIGN KEY (grn_id) REFERENCES grns(grn_id)
        );
        CREATE TABLE invoices (
            invoice_id TEXT PRIMARY KEY,
            vendor_id TEXT NOT NULL,
            invoice_no TEXT NOT NULL,
            fy TEXT NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (vendor_id) REFERENCES vendors(vendor_id)
        );
        """
    )

    vendor_map: dict[str, dict] = {}
    for idx, (vid, name, state_code, blocked, valid_gstin) in enumerate(VENDORS_SPEC, start=1):
        gstin = make_valid_gstin(state_code, idx) if valid_gstin else INVALID_GSTINS[vid]
        vendor_map[vid] = {
            "vendor_id": vid,
            "name": name,
            "gstin": gstin,
            "state_code": state_code,
            "blocked": blocked,
        }
        cur.execute(
            "INSERT INTO vendors VALUES (?, ?, ?, ?, ?)",
            (vid, name, gstin, state_code, blocked),
        )

    # Create 120 POs (PO-0001 .. PO-0120), 2-4 lines each -> ~330 po_lines
    po_meta: dict[str, dict] = {}
    for po_idx in range(1, 121):
        po_id = f"PO-{po_idx:04d}"
        vid = f"V{((po_idx - 1) % 40) + 1:03d}"
        cur.execute("INSERT INTO pos VALUES (?, ?)", (po_id, vid))

        num_lines = 3 if po_idx <= 45 else RNG.choice([2, 3])
        chosen_items = RNG.sample(ITEMS_CATALOG, k=num_lines)
        lines = []
        for lno, (item_name, base_price) in enumerate(chosen_items, start=1):
            qty = RNG.choice([20, 40, 50, 80, 100, 150])
            price = round(base_price * RNG.uniform(0.95, 1.05), 2)
            cur.execute(
                "INSERT INTO po_lines VALUES (?, ?, ?, ?, ?)",
                (po_id, lno, item_name, qty, price),
            )
            lines.append({"line_no": lno, "item": item_name, "qty": qty, "unit_price_inr": price})
        po_meta[po_id] = {"po_id": po_id, "vendor_id": vid, "lines": lines}

    # Create GRNs for most POs, leaving specific POs without GRN for E03 tests
    no_grn_pos = {"PO-0006", "PO-0014", "PO-0023", "PO-0035", "PO-0050", "PO-0075", "PO-0095", "PO-0110"}
    grn_by_po_map: dict[str, dict] = {}
    grn_counter = 1
    for po_idx in range(1, 121):
        po_id = f"PO-{po_idx:04d}"
        if po_id in no_grn_pos:
            continue
        grn_id = f"GRN-{grn_counter:04d}"
        grn_counter += 1
        cur.execute("INSERT INTO grns VALUES (?, ?)", (grn_id, po_id))
        rec_lines = []
        for pl in po_meta[po_id]["lines"]:
            # Some specific POs get partial receipts so E02 can be tested cleanly
            if po_id in {"PO-0003", "PO-0012", "PO-0021", "PO-0032"} and pl["line_no"] == 1:
                rec_qty = max(5, pl["qty"] - 15)
            else:
                rec_qty = pl["qty"]
            cur.execute("INSERT INTO grn_lines VALUES (?, ?, ?)", (grn_id, pl["line_no"], rec_qty))
            rec_lines.append({"line_no": pl["line_no"], "qty_received": rec_qty})
        grn_by_po_map[po_id] = {"grn_id": grn_id, "lines": rec_lines}

    # Craft 50 realistic invoices (INV-001 .. INV-050) covering clean matches + all exceptions E01..E07
    # Ensure deterministic mapping for our 20 eval cases plus plenty of background records.
    special_scenarios = {
        1:  {"po": "PO-0001", "mode": "clean_same_state", "bilingual": True, "noisy": True},
        2:  {"po": "PO-0002", "mode": "e01_price_high", "bilingual": False, "noisy": True},
        3:  {"po": "PO-0003", "mode": "e02_qty_exceeds_grn", "bilingual": True, "noisy": True},
        4:  {"po": "PO-0004", "mode": "clean_interstate", "bilingual": False, "noisy": False},
        5:  {"po": "PO-0005", "mode": "e04_wrong_tax_same_state", "bilingual": True, "noisy": True},
        6:  {"po": "PO-0006", "mode": "e03_no_grn", "bilingual": False, "noisy": True},
        7:  {"po": "PO-0007", "mode": "e04_wrong_tax_interstate", "bilingual": True, "noisy": False},
        8:  {"po": "PO-0008", "mode": "clean_within_2pct_tolerance", "bilingual": True, "noisy": True},
        9:  {"po": "PO-0009", "mode": "e07_blocked_vendor", "bilingual": False, "noisy": True},
        10: {"po": "PO-0010", "mode": "e05_invalid_gstin", "bilingual": True, "noisy": True},
        11: {"po": "PO-0011", "mode": "e06_duplicate_original", "bilingual": False, "noisy": False},
        12: {"po": "PO-0011", "mode": "e06_duplicate_copy", "bilingual": True, "noisy": True},
        13: {"po": "PO-0012", "mode": "multi_e01_e02", "bilingual": True, "noisy": True},
        14: {"po": "PO-0014", "mode": "e03_no_grn", "bilingual": True, "noisy": True},
        15: {"po": "PO-0015", "mode": "e07_blocked_vendor", "bilingual": False, "noisy": True},
        16: {"po": "PO-0016", "mode": "e05_invalid_gstin", "bilingual": True, "noisy": False},
        17: {"po": "PO-0017", "mode": "clean_interstate", "bilingual": True, "noisy": True},
        18: {"po": "PO-0018", "mode": "same_inv_no_diff_fy_valid", "bilingual": False, "noisy": True},
        19: {"po": "PO-0019", "mode": "e01_price_low_over_2pct", "bilingual": True, "noisy": True},
        20: {"po": "PO-0020", "mode": "clean_same_state", "bilingual": True, "noisy": False},
    }

    for inv_idx in range(1, 51):
        inv_id = f"INV-{inv_idx:03d}"
        spec = special_scenarios.get(inv_idx)
        if spec is None:
            po_id = f"PO-{inv_idx:04d}"
            mode = "clean_same_state" if vendor_map[po_meta[po_id]["vendor_id"]]["state_code"] == "27" else "clean_interstate"
            bilingual = inv_idx % 2 == 0
            noisy = inv_idx % 3 != 0
        else:
            po_id = spec["po"]
            mode = spec["mode"]
            bilingual = spec["bilingual"]
            noisy = spec["noisy"]

        po = po_meta[po_id]
        vid = po["vendor_id"]
        vendor = vendor_map[vid]
        fy = "2026-27"
        inv_no = f"VC-2627-{inv_idx:04d}"
        status = "pending"

        if mode in {"e06_duplicate_original", "e06_duplicate_copy"}:
            inv_no = "DUP-2627-0011"
            status = "posted" if mode == "e06_duplicate_original" else "pending"
        elif mode == "same_inv_no_diff_fy_valid":
            # Same invoice number as INV-017? Let's tie to V018's own prior FY invoice
            inv_no = "VC-2526-0018"
            fy = "2025-26"

        cur.execute(
            "INSERT INTO invoices VALUES (?, ?, ?, ?, ?)",
            (inv_id, vid, inv_no, fy, status),
        )

        # Build invoice lines
        inv_lines = [dict(l) for l in po["lines"]]
        if mode == "e01_price_high":
            inv_lines[0]["unit_price_inr"] = round(inv_lines[0]["unit_price_inr"] * 1.08, 2)  # +8%
        elif mode == "e01_price_low_over_2pct":
            inv_lines[0]["unit_price_inr"] = round(inv_lines[0]["unit_price_inr"] * 0.94, 2)  # -6%
        elif mode == "clean_within_2pct_tolerance":
            inv_lines[0]["unit_price_inr"] = round(inv_lines[0]["unit_price_inr"] * 1.015, 2)  # +1.5% (valid!)
        elif mode == "e02_qty_exceeds_grn":
            # PO-0003 GRN line 1 received qty is po_qty - 15; invoice bills full po_qty
            pass
        elif mode == "multi_e01_e02":
            inv_lines[1]["unit_price_inr"] = round(inv_lines[1]["unit_price_inr"] * 1.10, 2)

        # Tax mode
        correct_tax = "CGST_SGST" if vendor["state_code"] == "27" else "IGST"
        if mode == "e04_wrong_tax_same_state":
            tax_mode = "IGST"
        elif mode == "e04_wrong_tax_interstate":
            tax_mode = "CGST_SGST"
        else:
            tax_mode = correct_tax

        doc_text = build_ocr_invoice_text(
            invoice_id=inv_id,
            invoice_no=inv_no,
            fy=fy,
            vendor_id=vid,
            vendor_name=vendor["name"],
            gstin=vendor["gstin"],
            state_code=vendor["state_code"],
            po_id=po_id,
            lines=inv_lines,
            tax_mode=tax_mode,
            gst_rate_pct=18,
            bilingual=bilingual,
            noisy=noisy,
        )
        (docs_dir / f"{inv_id}.txt").write_text(doc_text, encoding="utf-8")

    # Add an extra prior-FY invoice row for V018 so INV-018 tests same vendor, diff FY -> NOT E06
    # Wait: for INV-018, let's insert a 2026-27 invoice with the SAME invoice_no VC-2526-0018?
    # Better: INV-018 is fy=2025-26, let's also have INV-051 in fy=2026-27 with inv_no="VC-2526-0018" for V018!
    cur.execute(
        "INSERT INTO invoices VALUES (?, ?, ?, ?, ?)",
        ("INV-051", "V018", "VC-2526-0018", "2026-27", "pending"),
    )
    po18 = po_meta["PO-0018"]
    v18 = vendor_map["V018"]
    (docs_dir / "INV-051.txt").write_text(
        build_ocr_invoice_text(
            invoice_id="INV-051",
            invoice_no="VC-2526-0018",
            fy="2026-27",
            vendor_id="V018",
            vendor_name=v18["name"],
            gstin=v18["gstin"],
            state_code=v18["state_code"],
            po_id="PO-0018",
            lines=[dict(l) for l in po18["lines"]],
            tax_mode="IGST",
            gst_rate_pct=18,
            bilingual=True,
            noisy=False,
        ),
        encoding="utf-8",
    )

    conn.commit()
    counts = {}
    for tbl in ["vendors", "pos", "po_lines", "grns", "grn_lines", "invoices"]:
        counts[tbl] = cur.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
    counts["total_db_rows"] = sum(counts.values())
    counts["docs_count"] = len(list(docs_dir.glob("*.txt")))
    conn.close()
    return counts


if __name__ == "__main__":
    summary = generate_all()
    print("Generated Section A data:", summary)
