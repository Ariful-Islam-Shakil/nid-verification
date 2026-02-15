import cv2
import numpy as np
import pytesseract
import os
import json
import re
from PIL import Image
from mrz.checker.td1 import TD1CodeChecker
import google.generativeai as genai
from dotenv import load_dotenv
from datetime import datetime
import dateparser

load_dotenv()

class OCRnid:
    def __init__(self):
        self.api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if self.api_key:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel('gemini-flash-latest')
        else:
            self.model = None

    def preprocess_image(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            return None
            
        # 1. Scale Up for detail
        img = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            
        # 2. Grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 3. Bilateral Blur to remove grainy noise without blurring text edges
        gray = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # 4. Otsu's Thresholding: Pure Black & White
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # 5. Morphological Opening: Removes tiny black dots (background pattern) 
        # that Tesseract misreads as characters
        kernel = np.ones((2,2), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        
        return thresh

    def scan_barcode(self, image_path):
        import cv2 # Ensure cv2 is available
        img = cv2.imread(image_path)
        if img is None:
            return []
        results = []
        try:
            from pyzbar import pyzbar
            barcodes = pyzbar.decode(img)
            for barcode in barcodes:
                results.append(barcode.data.decode("utf-8"))
        except (ImportError, Exception) as e:
            print(f"pyzbar error or not found: {e}. Falling back to OpenCV barcode detector.")
            # OpenCV Fallback
            try:
                detector = cv2.barcode.BarcodeDetector()
                decoded = detector.detectAndDecode(img)
                if decoded[0]: # retval
                    results.extend(decoded[1]) # decode_info
            except Exception as e2:
                print(f"OpenCV barcode detector error: {e2}")
        return results

    def extract_mrz_data(self, mrz_text):
        if not mrz_text:
            return None
        
        # Split into lines and pad each to 30 chars for TD1
        lines = [l.strip().upper() for l in mrz_text.split('\n') if l.strip()]
        cleaned_lines = []
        for l in lines:
            # Remove leading/trailing non-alphanumeric/non-angle-bracket noise
            l = re.sub(r'^[^A-Z0-9<]+|[^A-Z0-9<]+$', '', l)
            # Replace internal noise with <
            l = re.sub(r'[^A-Z0-9<]', '<', l)
            
            if len(l) < 30:
                l = l.ljust(30, '<')
            elif len(l) > 30:
                l = l[:30]
            cleaned_lines.append(l)
            
        if len(cleaned_lines) < 3:
            return None
            
        mrz_str = "".join(cleaned_lines[:3]) # Take exactly 3 lines (90 chars)
        
        # Initial check/correction for common OCR errors at start
        if mrz_str.startswith('1<'):
            mrz_str = 'I<' + mrz_str[2:]

        try:
            # The library might expect 90 or 92 (depending on composite check or line ends)
            # Most TD1 are 90 characters.
            checker = TD1CodeChecker(mrz_str)
            fields = checker.fields()
            name = f"{fields.given_names} {fields.surname}".replace("<", " ").strip()
            return {
                "name": name,
                "nid": fields.document_number.replace("<", ""),
                "dob": fields.birth_date, # YYMMDD
                "expiry": fields.expiry_date, # YYMMDD
                "sex": fields.sex,
                "country": fields.country,
                "raw_mrz": mrz_str
            }
        except Exception as e:
            print(f"MRZ library parsing error: {e}. Trying precise manual extract.")
            try:
                # Precise TD1 Mapping based on User Description:
                # Line 1 (0-30)
                line1 = mrz_str[0:30]
                doc_type = line1[0:2].replace("<", "")
                country = line1[2:5]
                doc_number = line1[5:14].replace("<", "")
                doc_number_check = line1[14:15]
                optional_1 = line1[15:30].replace("<", "")
                
                # Line 2 (30-60)
                line2 = mrz_str[30:60]
                dob = line2[0:6]
                dob_check = line2[6:7]
                sex = line2[7:8]
                expiry = line2[8:14]
                expiry_check = line2[14:15]
                nationality = line2[15:18]
                optional_2 = line2[18:29].replace("<", "")
                composite_check = line2[29:30]
                
                # Line 3 (60-90)
                line3 = mrz_str[60:90]
                name = line3.replace("<", " ").strip()
                
                return {
                    "name": name,
                    "nid": doc_number,
                    "doc_number_check": doc_number_check,
                    "dob": dob,
                    "dob_check": dob_check,
                    "expiry": expiry,
                    "expiry_check": expiry_check,
                    "sex": sex,
                    "country": country,
                    "nationality": nationality,
                    "composite_check": composite_check,
                    "optional_info": optional_1 + optional_2,
                    "raw_mrz": mrz_str
                }
            except:
                pass
        return None

    def extract_mrz(self, image_path):
        text = pytesseract.image_to_string(Image.open(image_path), config='--psm 6')
        # Clean lines and remove noise
        lines = [line.strip().replace(" ", "").upper() for line in text.split('\n') if line.strip()]
        
        # Look for 3 lines that look like MRZ
        for i, line in enumerate(lines):
            # TD1 Line 1 usually starts with I<BGD or similar
            # Allow some noise at the beginning
            if (line.startswith('I<') or line.startswith('1<') or line.startswith('ID') or 'BGD' in line[:10]) and len(line) >= 20:
                # Find the 3 MRZ lines
                potential_mrz = []
                for j in range(i, min(i + 5, len(lines))):
                    # MRZ lines are likely around 30 chars and contain <
                    if lines[j].count('<') > 2 or any(c.isdigit() for c in lines[j]):
                        potential_mrz.append(lines[j])
                    if len(potential_mrz) == 3:
                        break
                
                if len(potential_mrz) == 3:
                    return "\n".join(potential_mrz)
        
        # Fallback to collecting any lines with many '<'
        fallback_mrz = [l for l in lines if l.count('<') > 8]
        if len(fallback_mrz) >= 3:
            return "\n".join(fallback_mrz[:3])
            
        return None

    def ocr_with_tesseract(self, image_path, lang='eng+ben'):
        # Try with preprocessed image
        thresh = self.preprocess_image(image_path)
        if thresh is not None:
            text = pytesseract.image_to_string(thresh, lang=lang)
            # If nothing found, try raw
            if not text.strip():
                text = pytesseract.image_to_string(Image.open(image_path), lang=lang)
        else:
            text = pytesseract.image_to_string(Image.open(image_path), lang=lang)
        return text

    def ocr_with_gemini(self, image_path, prompt):
        if not self.model:
            return None
        try:
            img = Image.open(image_path)
            response = self.model.generate_content([prompt, img])
            # print(f"Gemini Response: {response.text}")
            return response.text
        except Exception as e:
            print(f"Gemini OCR error: {e}")
            return None

    def extract_front_info(self, image_path):
        # Raw text first for debugging/logging
        raw_text = self.ocr_with_tesseract(image_path)
        clean_text = re.sub(r'\s+', ' ', raw_text)

        prompt = """
        Output ONLY a JSON object extracting these fields from the Bangladesh NID Front:
        - name: Full English Name (e.g. "SHUVRA ROZARIO")
        - dob_1: Date of Birth (DD MMM YYYY or DD-MM-YYYY)
        - dob_2: Alternative DOB if found
        - nid: 10-17 digit ID number
        """
        
        # Try Gemini first for best results
        gemini_res = self.ocr_with_gemini(image_path, prompt)
        if gemini_res:
            try:
                json_match = re.search(r'\{.*\}', gemini_res, re.DOTALL)
                if json_match:
                    info = json.loads(json_match.group())
                    for k in ["name", "dob_1", "dob_2", "nid"]:
                        if k not in info: info[k] = None
                    return info, raw_text
            except:
                pass

        # Fallback to Tesseract with more robust patterns
        name = self.find_pattern(raw_text, r"(?:Name\(English\)|Name|amne|aane|Mame)[:\s\n]+([A-Z\s\.\-]+)")
        
        # New: If name not found by label, look for an all-caps line with 2+ words
        if not name:
            for line in raw_text.split('\n'):
                line = line.strip()
                # A name is typically 5-30 chars, uppercase, 2+ words
                if re.match(r'^[A-Z0-9\s\.\-]{5,40}$', line) and len(line.split()) >= 2:
                    if not any(x in line for x in ["NID", "BIRTH", "DATE", "BANG", "IDENTITY"]):
                        name = line
                        break

        # DOB: Handle missing starting letters like 'ate of Birth'
        dob_eng = self.find_pattern(clean_text, r"(?:Date of Birth|DOB|Late of Birth|ate of Birth)[:\s]+(\d{2}\s[A-Za-z]+\s\d{4}|\d{2}-\d{2}-\d{4})")
        
        dob_alt = None
        # Try finding Bangla dates
        bangla_dob_match = re.search(r'([\u09e6-\u09ef]{2}[-\s/][\u09e6-\u09ef]{2}[-\s/][\u09e6-\u09ef]{4})', raw_text)
        if bangla_dob_match:
            dob_alt = bangla_dob_match.group(1)
        else:
            dob_matches = re.findall(r'(\d{2}\s[A-Za-z]+\s\d{4}|\d{2}-\d{2}-\d{4})', clean_text)
            if len(dob_matches) > 1:
                dob_alt = dob_matches[1]
        
        # NID: Look for digits near common labels
        nid = self.find_pattern(clean_text, r"(?:ID NO|NID No|01০|[\d০\s]+)[:\s]+([\d\s\u09e6-\u09ef]{10,20})")
        
        info = {
            "name": name,
            "dob_1": dob_eng,
            "dob_2": dob_alt,
            "nid": nid
        }
        
        # Cleanup name
        if info["name"]:
            info["name"] = info["name"].split('\n')[0].strip()

        # Cleanup NID
        if info["nid"]:
            bangla_to_eng = str.maketrans('০১২৩৪৫৬৭৮৯', '0123456789')
            info["nid"] = info["nid"].translate(bangla_to_eng)
            digits = "".join(re.findall(r'\d+', info["nid"]))
            if len(digits) > 17:
                info["nid"] = digits[-17:]
            elif len(digits) > 10 and len(digits) < 13:
                info["nid"] = digits[-10:]
            else:
                info["nid"] = digits
                
        return info, raw_text

    def extract_back_info(self, image_path):
        raw_text = self.ocr_with_tesseract(image_path)
        clean_text = re.sub(r'\s+', ' ', raw_text)
        
        barcode_results = self.scan_barcode(image_path)
        mrz_raw = self.extract_mrz(image_path)
        mrz_data = self.extract_mrz_data(mrz_raw)

        prompt = """
        Extract the following information from this Bangladesh NID card (Back Side):
        - Issue Date (format: DD MMM YYYY)
        - MRZ Block (exactly as it appears in 3 lines)
        Return only a JSON object with keys: issue_date, mrz_raw.
        """
        
        gemini_res = self.ocr_with_gemini(image_path, prompt)
        if gemini_res:
            try:
                json_match = re.search(r'\{.*\}', gemini_res, re.DOTALL)
                if json_match:
                    res = json.loads(json_match.group())
                    # If gemini found a better MRZ, use it
                    if res.get("mrz_raw") and not mrz_data:
                        mrz_data = self.extract_mrz_data(res["mrz_raw"])
                    
                    info = {
                        "issue_date": res.get("issue_date"),
                        "mrz": mrz_data,
                        "barcode": barcode_results,
                        "ocr_with": "gemini"
                    }
                    return info, raw_text
            except:
                pass
        
        info = {
            "issue_date": self.find_pattern(clean_text, r"(?:Issue Date|Date of Issue)[:\s]+(\d{2}[\s\./-][A-Za-z]+[\s\./-]\d{4}|\d{2}[\./-]\d{2}[\./-]\d{4})"),
            "mrz": mrz_data,
            "barcode": barcode_results,
            "ocr_with": "tesseract"
        }
        return info, raw_text

    def find_pattern(self, text, pattern):
        match = re.search(pattern, text, re.IGNORECASE)
        return match.group(1).strip() if match else None

    def validate_nid(self, front, back):
        # Comparison logic
        
        # Helper for OCR-tolerant comparison
        def fuzzy_equal(s1, s2):
            if not s1 or not s2: return False
            s1, s2 = s1.upper(), s2.upper()
            if s1 == s2: return True
            
            # Common OCR substitutions
            subs = [
                ('1', '7'), ('1', 'I'), ('1', 'L'), ('1', 'T'),
                ('0', 'O'), ('0', 'Q'), ('0', 'C'), ('0', 'D'),
                ('8', 'B'), ('8', 'R'),
                ('5', 'S'), ('2', 'Z'), ('6', 'G')
            ]
            
            def normalize(s):
                for a, b in subs:
                    s = s.replace(a, b)
                return s
                
            return normalize(s1) == normalize(s2)

        # 1. Name comparison (Fuzzy match)
        name_front = (front.get("name") or "").upper()
        name_mrz = ((back.get("mrz") or {}).get("name") or "").upper()
        name_match = False
        if name_front and name_mrz:
            parts_front = set(re.findall(r'\w+', name_front))
            parts_mrz = set(re.findall(r'\w+', name_mrz))
            if parts_front.intersection(parts_mrz):
                name_match = True
            elif fuzzy_equal(name_front.replace(" ", ""), name_mrz.replace(" ", "")):
                name_match = True
        
        # 2. DOB comparison (Front 1, Front 2, MRZ)
        def parse_date(date_str):
            if not date_str: return None
            if len(date_str) == 6 and date_str.isdigit():
                try: return datetime.strptime(date_str, "%y%m%d").date()
                except: return None
            parsed = dateparser.parse(date_str)
            return parsed.date() if parsed else None

        dob_front_1 = parse_date(front.get("dob_1"))
        dob_front_2 = parse_date(front.get("dob_2"))
        dob_mrz = parse_date((back.get("mrz") or {}).get("dob"))
        
        dob_matches = []
        if dob_front_1 and dob_mrz:
            dob_matches.append(dob_front_1 == dob_mrz)
        if dob_front_2 and dob_mrz:
            dob_matches.append(dob_front_2 == dob_mrz)
        if dob_front_1 and dob_front_2:
            dob_matches.append(dob_front_1 == dob_front_2)
            
        dob_match_all = any(dob_matches) if dob_matches else False
        
        # 3. NID comparison (Fuzzy overlap)
        nid_front = front.get("nid") or ""
        mrz_data = back.get("mrz") or {}
        nid_mrz = mrz_data.get("nid") or ""
        mrz_full_num = nid_mrz + (mrz_data.get("doc_number_check") or "")
        
        nid_match = False
        if nid_front and mrz_full_num:
            # Check for direct fuzzy match
            if fuzzy_equal(nid_front, mrz_full_num) or fuzzy_equal(nid_front, nid_mrz):
                nid_match = True
            # Check for substring match (e.g. 17-digit vs 13-digit or 10-digit)
            elif any(fuzzy_equal(nid_front[i:i+len(mrz_full_num)], mrz_full_num) for i in range(len(nid_front)-len(mrz_full_num)+1)):
                nid_match = True
            elif any(fuzzy_equal(mrz_full_num[i:i+len(nid_front)], nid_front) for i in range(len(mrz_full_num)-len(nid_front)+1)):
                nid_match = True
            # Even broader: check for common 7+ digit overlap with fuzzy
            else:
                for i in range(len(nid_front) - 6):
                    sub = nid_front[i:i+7]
                    for j in range(len(mrz_full_num) - 6):
                        if fuzzy_equal(sub, mrz_full_num[j:j+7]):
                            nid_match = True
                            break
                    if nid_match: break
        
        # 4. Issue Date vs Expiry (Approx 15 years)
        issue_date = parse_date(back.get("issue_date"))
        if issue_date and issue_date.year > 2500:
            try: issue_date = issue_date.replace(year=issue_date.year - 600)
            except: pass

        expiry_date = parse_date((back.get("mrz") or {}).get("expiry"))
        
        years_diff = None
        if issue_date and expiry_date:
            years_diff = (expiry_date.year - issue_date.year)
        
        is_15_years = (years_diff == 15 or years_diff == 14) if years_diff is not None else False
        
        return {
            "name_match": name_match,
            "dob_match_all": dob_match_all,
            "nid_match": nid_match,
            "is_15_years_valid": is_15_years,
            "details": {
                "name_front": name_front,
                "name_mrz": name_mrz,
                "dob_front_1": str(dob_front_1),
                "dob_front_2": str(dob_front_2),
                "dob_mrz": str(dob_mrz),
                "issue_date": str(issue_date),
                "expiry_date": str(expiry_date),
                "years_difference": years_diff
            }
        }

    def process_nid(self, front_path, back_path, output_name):
        front_info, front_raw = self.extract_front_info(front_path)
        back_info, back_raw = self.extract_back_info(back_path)
        
        validation = self.validate_nid(front_info, back_info)
        
        combined = {
            "status": "success",
            "extracted_data": {
                "front": front_info,
                "back": back_info
            },
            "validation_results": validation,
            "raw_text": {
                "front": front_raw,
                "back": back_raw
            }
        }
        
        output_path = os.path.join("nid-text", f"{output_name}.json")
        with open(output_path, "w") as f:
            json.dump(combined, f, indent=4)
        
        return combined
