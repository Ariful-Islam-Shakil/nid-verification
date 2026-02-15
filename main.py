import os
import json
import re
from ocr import OCRnid
import pytesseract
from PIL import Image

def is_back_side(image_path):
    """Simple heuristic to check if an image is the back side of an NID."""
    try:
        # Quick OCR check for MRZ patterns
        text = pytesseract.image_to_string(Image.open(image_path), config='--psm 6')
        if text.count('<') > 10 or re.search(r'[I1]<BGD', text.upper()):
            return True
    except:
        pass
    return False

def main():
    ocr = OCRnid()
    base_dir = "nids/all-nid-pairs"
    output_dir = "nid-text"
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    if not os.path.exists(base_dir):
        print(f"Error: Base directory '{base_dir}' not found.")
        return

    # Iterate through each folder in the base directory
    folders = [f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))]
    folders.sort()

    for folder in folders:
        folder_path = os.path.join(base_dir, folder)
        images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        images.sort()

        if len(images) != 2:
            print(f"Skipping '{folder}': Expected 2 images, found {len(images)}.")
            continue

        img1_path = os.path.join(folder_path, images[0])
        img2_path = os.path.join(folder_path, images[1])

        print(f"--- Processing Pair in '{folder}' ---")
        
        # Identify front and back
        if is_back_side(img1_path):
            back_img, front_img = img1_path, img2_path
        elif is_back_side(img2_path):
            back_img, front_img = img2_path, img1_path
        else:
            # Fallback: assume first is front, second is back if heuristic fails
            front_img, back_img = img1_path, img2_path

        print(f"Detected Front: {os.path.basename(front_img)}")
        print(f"Detected Back: {os.path.basename(back_img)}")
        
        # Process and save with a unique name based on the folder
        output_name = folder.replace(" ", "_").lower()
        result = ocr.process_nid(front_img, back_img, output_name)
        
        print(f"Finished '{folder}'. Result saved as '{output_name}.json'.\n")

    print(f"Batch processing complete. Results saved in '{output_dir}/'.")

if __name__ == "__main__":
    main()
