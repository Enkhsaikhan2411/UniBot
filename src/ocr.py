
import fitz
import subprocess
from pathlib import Path

PDF_PATH = Path("data/MUST-004.pdf")
OUTPUT_PATH = Path("data/MUST-004.txt")
TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def extract_pdf_text():
    document = fitz.open(PDF_PATH)
    all_text = []

    for page_number, page in enumerate(document, start=1):
        print(f"OCR processing page {page_number}/{len(document)}...")

        pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        image_path = Path("data") / f"ocr_page_{page_number}.png"
        pixmap.save(image_path)

        result = subprocess.run(
            [
                TESSERACT,
                str(image_path),
                "stdout",
                "-l", "mon",
                "--tessdata-dir", "data",
                "--psm", "6"
            ],
            capture_output=True,
            text=True,
            encoding="utf-8"
        )

        all_text.append(
            f"\n--- PAGE {page_number} ---\n"
            + result.stdout
        )

        image_path.unlink(missing_ok=True)

    OUTPUT_PATH.write_text(
        "\n".join(all_text),
        encoding="utf-8"
    )

    print(f"\nCompleted: {OUTPUT_PATH}")
    print(f"Pages processed: {len(document)}")

if __name__ == "__main__":
    extract_pdf_text()
