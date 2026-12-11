# Digital Darwin Home Assignment - Ankit Gupta

Code and datasets for Sections A and B:

- **`section_a/`**: Multi-agent AP invoice matching and GST compliance pipeline built on `mcp>=2,<3` stdio servers (`invoice_store`, `erp_db`, `ap_rules`), an orchestrator with 3 sub-agents, SQLite database (`data/vridhi.db`), 51 scanned invoice `.txt` files (`data/docs/`), 20 eval cases, traces, and `Makefile`. See [section_a/README.md](section_a/README.md).
- **`section_b/`**: QLoRA fine-tuning of `Qwen/Qwen3-0.6B` for noisy Hindi/English GST invoice header extraction, 1,500/200/200 JSONL splits (`data/`), from-scratch `LoRALinear` (`scratch.py`), prediction CLI (`predict.py`), written answers (`answers.md`), and evaluation results. See [section_b/README.md](section_b/README.md).
- **Hugging Face Model (Section B):** https://huggingface.co/ankitgpt18/qwen3-0.6b-gst-invoice-lora
