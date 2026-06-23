# Local Multi-Page Invoice Parser with Vision LLMs

A robust, local-first Python pipeline designed to extract structured data from complex, multi-page PDF invoices using local Vision Large Language Models (VLMs) via Ollama. 

The processing pipeline that guarantees **100% data privacy**—no data ever leaves your machine, and nothing is sent to the cloud.

---

## 🚀 Key Features

* **100% Local & Private:** Runs entirely on your own hardware via Ollama. Ideal for handling sensitive financial documents, PII, and proprietary corporate data safely.
* **Deterministic Batch Processing:** Processes target PDFs in a predictable, alphanumerically sorted order (`sorted()`) for dependable audit trails and logging.
* **Multi-Page Aggregation:** Automatically handles multi-page invoices where line-item tables bridge across page boundaries, aggregating them into a single, cohesive dataset.
* **Incoterm & Shipping Extraction:** Captures critical shipping arrangements (e.g., parsing strings like `FCA` or `DDP`) to map operational logistics data alongside financial numbers.
* **Rigorous Extraction Rules:** Robust parsing mechanics tailored to capture multi-line product descriptions, isolate alphanumeric product codes, and capture hidden fees, shipping charges, or taxes (VAT/MwSt).
* **European Number Parsing:** Automatically normalizes European numbering formats (e.g., converting `2.310,00` to standard JSON float `2310.0`).
* **Data Integrity Checks:**
  * **Pydantic Validation:** Strict runtime schema enforcement using Pydantic models to guarantee downstream database compatibility.
  * **Mathematical Auditing:** Performs a programmatic cross-check comparing the sum of extracted line items against the extracted grand total, flagging any discrepancies instantly.

---

## ⚙️ Configuration & Deployment
### 📋 Prerequisites
* Python 3.12+
* Ollama installed and running locally.
* Ollama running qwen3.5:9b model.

```bash
ollama pull qwen3.5:9b
```

### 🔌 Local Vision LLM Endpoint Configuration

* By default, the script connects to a local Ollama instance over localhost:
```
http://localhost:11434/api/generate
```

* ⚠️ Important Connection Note: If your local AI model is hosted on a separate machine, a home server/NAS (e.g., via Docker or Proxmox), or an external GPU cluster, ensure you update the endpoint URL in the script to reflect your host's actual IP address and port (e.g., http://192.168.1.50:11434/api/generate).

---

## 🏃 Running the Script

1. Clone this repository and navigate to the project root.
2. Place your target PDF invoices into the `./invoices` directory.
3. Run the script using your favorite dependency manager or run directly with inline script metadata support:

```
# Using uv (recommended for inline dependency management)
uv run parse_invoice.py

# Or via standard pip
pip install pandas pydantic pymupdf requests tqdm
python parse_invoice.py
```
---

## 🛠️ Input / Output

The script processes raw PDFs and maps the visual layout directly into clean tabular data.

### Input
The script scans an `./invoices` directory for PDF files. Each PDF page is rasterized to a memory-optimized grayscale image payload before being dispatched to the local VLM engine.

### Output
For every processed file, the script writes out:
1. **A verified JSON file** saved to `./invoices_json/` matching the strict schema below.
2. **A master tracking sheet** (`all_invoices_combined.csv`) containing an aggregated tabular view of all invoices processed in the batch for downstream analytics.

#### Extracted JSON Schema
```json
{
  "invoice_no": "INV-2026-001",
  "invoice_date": "2026-03-22",
  "order_date": "2026-01-11",
  "po_number": "PO-99482",
  "currency": "EUR",
  "items": [
    {
      "description": "QUANTIFOIL ® R 1.2/1.3 on Cu 200 mesh grids Holey Carbon Films",
      "product_code": "A1-C20nCu00-04",
      "quantity": 300,
      "unit_price": 6.7,
      "total": 2010.0
    },
    {
      "description": "Freight / Packing",
      "product_code": "",
      "quantity": 1,
      "unit_price": 15.0,
      "total": 15.0
    }
  ],
  "shipping_terms": "FCA",
  "grand_total": 2025.0
}