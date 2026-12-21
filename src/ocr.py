import sys
import fitz
import subprocess
from pathlib import Path

TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def extract_pdf_text(doc_id):
    pdf_path = Path(f"data/{doc_id}.pdf")
    output_path = Path(f"data/{doc_id}.txt")
    document = fitz.open(pdf_path)
    all_text = []
    for page_number, page in enumerate(document, start=1):
        print(f"{doc_id}: page {page_number}/{len(document)}")
        pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        image_path = Path("data") / f"ocr_page_{page_number}.png"
        pixmap.save(image_path)
        result = subprocess.run(
            [TESSERACT, str(image_path), "stdout", "-l", "mon", "--tessdata-dir", "data", "--psm", "6"],
            capture_output=True,
            text=True,
            encoding="utf-8"
        )
        all_text.append(f"\n--- PAGE {page_number} ---\n" + result.stdout)
        image_path.unlink(missing_ok=True)
    output_path.write_text("\n".join(all_text), encoding="utf-8")
    print(f"Completed: {output_path}, pages: {len(document)}")

if __name__ == "__main__":
    for doc_id in sys.argv[1:]:
        extract_pdf_text(doc_id)