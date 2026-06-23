#!/usr/bin/env python
# /// script
# requires-python = ">=3.12"
# dependencies = [
#      "pandas>=3.0.2",
#      "pydantic>=2.12.5",
#      "pymupdf>=1.27.2.2",
#      "requests>=2.33.1",
#      "tqdm>=4.67.3",
# ]
# ///


import os
import base64
import requests
import fitz  # PyMuPDF
import time
import json
import pandas as pd
from io import BytesIO
from typing import Optional, List
from pydantic import BaseModel, Field
from tqdm import tqdm  # Ensure you run 'pip install tqdm'


# --- 1. Helper Function ---
def json_to_dataframe(invoice_data):
    rows = []
    inv_no = invoice_data.get("invoice_no", "N/A")
    inv_date = invoice_data.get("invoice_date", "N/A")
    order_date = invoice_data.get("order_date", "N/A")
    curr = invoice_data.get("currency", "N/A")
    po = invoice_data.get("po_number", "N/A")
    shipping_terms = invoice_data.get("shipping_terms", "None")

    for item in invoice_data.get("items", []):
        rows.append(
            {
                "Invoice Number": inv_no,
                "Invoice Date": inv_date,
                "Order Date": order_date,
                "PO Number": po,
                "Currency": curr,
                "Description": item.get("description", ""),
                "Product Code": item.get("product_code", "N/A"),
                "Quantity": item.get("quantity", 0),
                "Unit Price": item.get("unit_price", 0.0),
                "Line Total": item.get("total", 0.0),
                "Shipping Terms": shipping_terms
            }
        )
    return pd.DataFrame(rows)


# --- 2. Pydantic Models ---
class LineItem(BaseModel):
    description: str = Field(description="Extract ONLY product name text.")
    product_code: Optional[str] = Field(
        default="N/A", description="Code after 'Product:'"
    )
    quantity: int = Field(description="Numerical quantity")
    unit_price: float = Field(description="Price per unit")
    total: float = Field(description="Line total")


class DetailedInvoice(BaseModel):
    model_config = {"extra": "ignore"}  # Allow extra fields like shipping_charge

    invoice_no: str
    invoice_date: str
    order_date: str
    po_number: Optional[str] = "N/A"
    currency: str
    items: List[LineItem]
    shipping_terms: Optional[str] = "None"  # <-- ADD THIS LINE
    grand_total: float


# --- 3. Prompt Setup ---
prompt_instruction = """
<image>
You are a precise visual OCR engine. Extract the invoice data from ALL images provided (representing all pages of the PDF) into a single valid JSON object.
Output ONLY the raw JSON. DO NOT include markdown code blocks (such as ```json), explanations, or preamble. 

### MULTI-PAGE INSTRUCTION:
You will receive MULTIPLE images, each representing a page of the same invoice. You must:
1. Examine ALL pages before extracting any data
2. Understand that line item tables often CONTINUE across page boundaries
3. Look for summary information (shipping charges, totals) that may appear ONLY on the final page
4. Aggregate ALL line items from ALL pages into a single items array

### TABLE HIERARCHY RULES:
1. A 'line_item' exists for ANY row in the invoice table that has a monetary value in the 'Total Value' or equivalent column.
2. 'description': Requires multi-line merging. Capture ONLY the human-readable name. STOP before the word 'Product:'.
3. 'product_code': Capture ONLY the alphanumeric string following 'Product:'.
4. If the 'description' you extracted still contains the word 'Product:', DELETE that part from the 'description' field.
5. Tables routinely extend through multiple pages - inspect all provided pages to capture complete line items.
6. INCLUDE ALL CHARGES: Any row representing a charge, fee, or product in the line items table should be included as a line_item, including:
   - Products and goods
   - Services and fees
   - TAXES (e.g., "19% MwSt", "VAT", "Umsatzsteuer", "Sales Tax", "19% VAT") - these MUST be included as line items
   - Shipping/freight charges listed in the table
   - Credit card processing fees
   - Any other charges or credits

### EXAMPLE OF MULTI-LINE MERGING:
If the image looks like this:
| Pos. | Description of goods                                 | Quantity | Unit value in USD | Total value in USD |
|------|------------------------------------------------------|----------|-------------------|--------------------|
|1     |QUANTIFOIL ® R 1.3/2.6 on Cu 150 mesh grids           | 300      |               6,70 |           2.010,00 |
|      |Holey Carbon Films / Product: A1-C20nCu00-04   150/pk |          |                   |                    |

The JSON output MUST be:
{
  "items": [{
    "description": "QUANTIFOIL ® R 1.3/2.6 on Cu 150 mesh grids Holey Carbon Films",
    "product_code": "A1-C20nCu00-04",
    "quantity": 300,
    "unit_price": 6.7,
    "total": 2010.00
  }]
}

### DATA MAPPING:
- 'order_date': Found in the line starting with "Order Date", below the line "Your Purchase Order". The final JSON format must be "YYYY-MM-DD"
Example:
If the image looks like this:
| Order date | 23-May-, 22-Dec-2024, 11-Jan-, 31-Jan-, 09-Mar-, 08-Nov-2025 |
The JSON output MUST be:
"order_date": "2024-05-23, 2024-12-22, 2025-01-11, 2025-01-31, 2025-03-09, 2025-11-08"
- 'invoice_no': Found in a table to the right of the text "Invoice no" (typically on first page).
- 'invoice_date': Found in a table to the right of the text "Invoice date". CRITICAL: Look only inside the cell containing the date. The final JSON format must be "YYYY-MM-DD".
Example:
If the image looks like this:
| Invoice date | 22-MAR-2026 |
The JSON output MUST be:
"invoice_date": "2026-03-22"
- 'po_number': Find the line starting with "Your Purchase Order". Includes everything behind "Your Purchase Order" keyword in the line.
- 'product_code': The alphanumeric string after 'Product:'.
- 'shipping_terms': Find the line above "Commodity code". If line is "FCA Großlöbichau", shipping_terms is "FCA". If line contains "DDP", shipping_terms is "DDP". Otherwise, shipping_terms is "None".
- 'total': The value from the 'Total Value in [Currency]' column for each line item.


### NUMBER & CURRENCY RULES:
1. EUROPEAN FORMATTING: The invoices use a dot (.) for thousands and a comma (,) for decimals (e.g., 2.310,00).
2. CONVERSION: You MUST convert these to standard JSON floats:
    - REMOVE the dot (.) entirely.
    - REPLACE the comma (,) with a dot (.).
    - Example: "9.250,00" becomes "9250.0"
    - Example: "80,00" becomes "80.0"
3. If a value is "5.890,00", the output must be "5890.0". Do NOT output "5.89".

### SUMMARY & SHIPPING (CRITICAL):
Summary information appears on ANY page, but MOST COMMONLY on the FINAL page:
1. Shipping/freight charges: ALWAYS include as a line item in the 'items' array with description like "Freight / Packing" or "Shipping". Use product_code="" for freight line items.
2. SERVICE/FEE/TAX ITEMS: For items like "Shipping", "Freight", "VAT", "Sales Tax", "Processing Fees" and "Credit Card Payment" where a quantity is NOT explicitly printed:
   - Set 'quantity' to 1.
   - Set 'unit_price' to the SAME value as the 'total'.
   - Example: If Shipping is 15.00, then quantity=1, unit_price=15.0, total=15.0.
3. 'grand_total': Extract the final bold value next to "Total EUR" or "Total [Currency]" (typically on final page). 
   - CRITICAL: grand_total = sum of ALL line items (products + taxes + fees + shipping).
   - Look for the largest monetary value in the invoice summary section - this is almost always the grand total.
   - Verify: grand_total should equal the sum of ALL items in your items array.

### JSON STRUCTURE:
{
  "invoice_no": "string",
  "invoice_date": "string",
  "order_date": "string",
  "po_number": "string",
  "currency": "3-letter ISO code",
  "items": [
    {
      "description": "Cleaned Item Name",
      "product_code": "string",
      "quantity": integer,
      "unit_price": float,
      "total": float
    }
  ],
  "shipping_terms": "string",
  "grand_total": float
}
"""
# Qwen-specific vision anchors
qwen_prompt = f"<|vision_start|><|image_pad|><|vision_end|>\n{prompt_instruction}"


# --- 4. Main Execution ---
if __name__ == "__main__":
    input_dir = "./invoices"
    output_dir = "./invoices_json"
    
    # Create an output directory for individual JSON results
    os.makedirs(output_dir, exist_ok=True)
    
    total_start_time = time.time()
    all_dataframes = []

    # Get list of files
    pdf_files = sorted([f for f in os.listdir(input_dir) if f.endswith(".pdf")])

    if not pdf_files:
        print(f"No PDFs found in {input_dir}")
        exit()

    print(f"Starting Batch Process: {len(pdf_files)} files found.")

    success_count = 0
    fail_count = 0

    # Initialize TQDM Progress Bar
    pbar = tqdm(pdf_files, desc="Invoices", unit="file", dynamic_ncols=True)

    for filename in pbar:
        file_path = os.path.join(input_dir, filename)

        try:
            # Step A: PDF to Images (one per page)
            doc = fitz.open(file_path)
            img_str_list = []
            for page_num in range(len(doc)):
                page = doc[page_num]
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), colorspace=fitz.csGRAY)
                img_data = pix.tobytes("png")
                img_str = base64.b64encode(img_data).decode("utf-8")
                img_str_list.append(img_str)
            doc.close()

            # Step B: API Call
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "qwen3.5:9b",
                    "prompt": qwen_prompt,
                    "images": img_str_list,
                    "stream": False,
                    "think": False,
                    "format": "json",
                    "options": {
                        "temperature": 0.0,     # Deterministic output
                        "num_ctx": 32768,
                        #"num_ctx": 5000,
                        "num_predict": 4096,    # Higher limit for long invoices
                        "top_p": 0.1,           # Focus the model further
                    },
                },
                timeout=300,
            )

            if response.status_code == 200:
                raw_vlm_text = response.json().get("response", "")
                parsed_json = json.loads(raw_vlm_text)

                # Calculate expected grand total from line items only
                item_total = sum(
                    item.get("total", 0) for item in parsed_json.get("items", [])
                )
                actual_total = parsed_json.get("grand_total", 0)
                
                print(
                    f"DEBUG: {filename} Item total={item_total:.2f}, Grand total={actual_total:.2f}"
                )
                if abs(item_total - actual_total) > 0.01:
                    print(
                        f"WARNING: {filename} Grand total mismatch! Difference: {abs(item_total - actual_total):.2f}"
                    )

                # Validate structural adherence with Pydantic check
                DetailedInvoice.model_validate_json(raw_vlm_text) 

                # Write out individual JSON file for audit/ground-truth dataset matching
                base_name = os.path.splitext(filename)[0]
                json_output_path = os.path.join(output_dir, f"{base_name}.json")
                with open(json_output_path, "w", encoding="utf-8") as json_file:
                    json.dump(parsed_json, json_file, indent=2, ensure_ascii=False)

                # Convert to DF for downstream master tracking sheet
                current_df = json_to_dataframe(parsed_json)
                all_dataframes.append(current_df)
                success_count += 1
            else:
                fail_count += 1
                pbar.write(f"Ollama Error on {filename}: {response.status_code}")

        except Exception as e:
            fail_count += 1
            pbar.write(f"Critical Error on {filename}: {str(e)[:100]}")

        # Update Progress Bar Postfix
        pbar.set_postfix({"Success": success_count, "Fail": fail_count})

    # --- 5. Final Summary ---
    total_elapsed_time = time.time() - total_start_time
    print(f"\n{'=' * 50}")
    print(f"FINISHED BATCH")
    print(f"Total Time: {total_elapsed_time:.2f} seconds")

    if all_dataframes:
        master_df = pd.concat(all_dataframes, ignore_index=True)
        master_df.to_csv("all_invoices_combined.csv", index=False, encoding="utf-8-sig")
        print(f"CSV Saved! {success_count} invoices included in master report.")
        print(f"Individual verified JSON files exported to: '{output_dir}/'")
    else:
        print("No data collected.")