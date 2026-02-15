# NID Verification System (Bangladesh)

This system extracts and validates information from Bangladesh NID cards using OCR and MRZ parsing.

## Features
- **Front Side Extraction**: Name (English), Date of Birth (searched twice), and NID Number.
- **Back Side Extraction**: Issue Date and MRZ (Machine Readable Zone).
- **MRZ Parsing**: Extracts Name, NID, DOB, and Expiry Date from the MRZ block.
- **Validation Suite**:
    - Compares Name between Front Text and MRZ.
    - Compares DOB across 3 sources (Front heading 1, Front heading 2, and MRZ).
    - Compares NID Number between Front Text and MRZ.
    - Verifies the 15-year validity period (Expiry Date vs Issue Date).
- **Fallback Mechanism**: Uses Gemini 1.5 Flash (if API key provided) or local Tesseract OCR with robust regex.
- **Raw Data Preservation**: Saves raw OCR text, cleaned extraction, and validation results in a structured JSON.

## Output Structure
Results are saved in the `nid-text/` folder as JSON:
- `extracted_data`: The cleaned information.
- `validation_results`: Boolean matches and precise details for each comparison.
- `raw_text`: The initial unproccesed OCR output.

## Installation
```bash
brew install tesseract zbar
pip install -r requirements.txt
```

## Running
```bash
python3 main.py
```
Place your NID images in the `nids/` folder (Front side first, then Back side).
