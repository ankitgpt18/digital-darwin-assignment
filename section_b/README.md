# Section B: Fine-Tune a Small Language Model for GST Invoice Header Extraction

Extracts structured 6-field JSON (`doc_type`, `payment_mode`, `vendor_name`, `gstin`, `invoice_date`, `total_inr`) from 80 to 200 word noisy scanned Indian GST invoice headers with mixed Hindi and English labels.

- **Base Model:** `Qwen/Qwen3-0.6B`
- **Fine-Tuned Hugging Face Repo:** https://huggingface.co/ankitgpt18/qwen3-0.6b-gst-invoice-lora
- **Conceptual Answers:** [answers.md](answers.md)
- **From-Scratch LoRA Layer (<= 50 lines):** [scratch.py](scratch.py)

---

## 1. Setup & Installation (Python 3.11)

```bash
cd section_b
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

---

## 2. Dataset Creation & 100-Row Hand Check (`data/`)

- **Splits:** `data/train.jsonl` (`1,500` rows), `data/val.jsonl` (`200` rows), `data/test.jsonl` (`200` rows), generated deterministically via `python generate_data.py`.
- **How the data was built:**
  - Every input text is strictly **80-200 words** and mixes English and Hindi labels (`कर बीजक / TAX INVOICE`, `प्रोफार्मा बीजक`, `डिलीवरी चालान`, `आपूर्ति बिल`, `विक्रेता विवरण`, `जीएसटीआईएन`, `भुगतान का प्रकार`, `कुल देय राशि`).
  - Realistic OCR scan noise is injected into labels/formatting (`TAX INV0ICE`, `G5TIN`, `T0tal`, `Suppl1er`, `Payrnent`, double spaces, colons) without corrupting ground-truth numbers/codes.
  - Dates use 5 varied Indian formats (`YYYY-MM-DD`, `DD/MM/YYYY`, `DD-MM-YYYY`, `DD-Mon-YYYY`, `DD.MM.YYYY`) normalized to `YYYY-MM-DD`; totals use plain, `Rs.`, `₹ .../-`, and Indian lakh comma formatting normalized to numeric `total_inr`.
  - ~22% of rows intentionally drop 1-2 fields (torn logo, smudged stamp, missing GSTIN) so the model learns to emit `null` rather than hallucinating.
  - **Zero leakage:** `train`, `val`, and `test` use **strictly disjoint vendor pools**, and `test.jsonl` uses held-out phrasing templates (`Issuing Party`, `Document Serial`, `Settlement Mode`, `Net Payable Amount`).
- **100-row manual audit:** Audited 100 sampled rows (`50 train / 25 val / 25 test`) + automated invariant checks across all 1,900 rows in [data/hand_check_100.md](data/hand_check_100.md) confirming word bounds, null non-leakage, ISO dates, and Indian currency parsing.

---

## 3. Training & Loss Curve

Trained with **4-bit NF4 QLoRA** (`fp16` compute, `bf16=False`, double quantization, `r=16`, `lora_alpha=32`, `lora_dropout=0.05` on `q/k/v/o/gate/up/down_proj`, `lr=2e-4`, cosine schedule, `max_length=640`, 1 epoch / 94 optimizer steps).

```bash
python train_qlora.py \
  --base-model Qwen/Qwen3-0.6B \
  --train-file data/train.jsonl \
  --val-file data/val.jsonl \
  --output-dir outputs/lora_adapter \
  --loss-curve loss_curve.png \
  --epochs 1 --batch-size 2 --grad-accum 8 --max-length 640
```

Colab / Kaggle T4 notebook is also provided at [train_colab_t4.ipynb](train_colab_t4.ipynb).  
Saved training & validation loss curve: [loss_curve.png](loss_curve.png) (`train_loss = 0.0074`, final `eval_loss = 0.0013`).

---

## 4. Testing Both Models (Commands & Hugging Face Verification)

```bash
# 1. Evaluate base model on test.jsonl
python predict.py --model-dir Qwen/Qwen3-0.6B --input data/test.jsonl --output outputs/base_preds.jsonl --use-4bit --batch-size 8
python eval_model.py --gold data/test.jsonl --preds outputs/base_preds.jsonl --out outputs/base_eval.json

# 2. Evaluate fine-tuned adapter directly from Hugging Face
python predict.py --model-dir ankitgpt18/qwen3-0.6b-gst-invoice-lora --input data/test.jsonl --output outputs/hf_preds.jsonl --batch-size 8
python eval_model.py --gold data/test.jsonl --preds outputs/hf_preds.jsonl --out outputs/ft_eval.json

# 3. Run unit tests (LoRALinear scratch.py + JSON parser/evaluator)
python -m pytest tests/ -v
```

*(Note: `predict.py` automatically detects `adapter_config.json` on Hugging Face or locally, loads `Qwen/Qwen3-0.6B` + PEFT adapter, disables Qwen3 thinking tokens via `enable_thinking=False`, and preserves input row order.)*

---

## 5. Results Comparison (200 Held-Out Test Rows)

| Model | Share of Valid JSON | Field F1 | Exact Match | `doc_type` | `payment_mode` | `vendor_name` | `gstin` | `invoice_date` | `total_inr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen/Qwen3-0.6B` (Zero-Shot) | 1.0000 | 0.5639 | 0.0250 | 0.435 | 0.270 | 0.820 | 0.785 | 0.200 | 0.810 |
| **Fine-Tuned QLoRA (`ankitgpt18/qwen3-0.6b-gst-invoice-lora`)** | **1.0000** | **0.9991** | **0.9900** | **1.000** | **0.995** | **0.995** | **1.000** | **1.000** | **1.000** |

---

## 6. Five Real Error Examples & Analysis

1. **`TS-0023` (Fine-Tuned Model: `vendor_name` placeholder leakage):**
   - *Gold:* `"vendor_name": null` | *Pred:* `"vendor_name": "[STAMP SMUDGED]"`
   - *Why:* Training rows used `Vendor Header: [LOGO TORN AT TOP]`, whereas held-out `test.jsonl` used `विक्रेता विवरण / Issuing Party: [STAMP SMUDGED]`. Because the field key matched an issuing-party header, the adapter copied the bracketed placeholder string rather than mapping `[STAMP SMUDGED]` to `null`.
2. **`TS-0064` (Fine-Tuned Model: `payment_mode` false null):**
   - *Gold:* `"payment_mode": "credit"` | *Pred:* `"payment_mode": null`
   - *Why:* Held-out phrasing `भुगतान की शर्तें / Settlement Mode: 30 Days Credit` vs missing-mode phrasing `Settlement Terms: Standard Vendor Agreement Applies.` caused the model to confuse contractual credit terms with an omitted payment mode.
3. **`TS-0001` (Base Model: Buyer vs. Supplier confusion + unnormalized date):**
   - *Gold:* `vendor_name: "Coimbatore CNC Components LLP"`, `gstin: "23JEMHW4058F3ZF"`, `invoice_date: "2026-01-30"`
   - *Pred:* `vendor_name: "Vridhi Components Pvt Ltd"`, `gstin: "27AABCV4821M1Z5"`, `invoice_date: "30/01/2026"`
   - *Why:* Without fine-tuning, `Qwen3-0.6B` extracted the buyer (`Vridhi Components` / `27AABCV4821M1Z5`) instead of the issuing supplier labeled in Hindi (`विक्रेता विवरण`), and copied `30/01/2026` verbatim instead of converting to ISO `YYYY-MM-DD`.
4. **`TS-0004` (Base Model: Indian comma / decimal drift + doc_type misclassification):**
   - *Gold:* `doc_type: "bill_of_supply"`, `payment_mode: "cheque"`, `total_inr: 510180.55`
   - *Pred:* `doc_type: "tax_invoice"`, `payment_mode: "neft"`, `total_inr: 51018055.0`
   - *Why:* The base model defaulted unfamiliar `COMPOSITION BILL OF SUPPLY` and `A/c Payee Cheque` labels to common priors (`tax_invoice` / `neft`) and dropped the decimal point while stripping Indian lakh commas (`5,10,180.55` -> `51018055.0`).
5. **`TS-0008` (Base Model: Hallucinating missing `gstin` instead of emitting `null`):**
   - *Gold:* `gstin: null` (text said `GST Registration: Applied / Not Printed on Header`) | *Pred:* `gstin: "27AABCV4821M1Z5"`
   - *Why:* Instead of returning `null` when supplier GSTIN was absent, the zero-shot model fell back to the buyer's GSTIN present lower in the consignee block.
