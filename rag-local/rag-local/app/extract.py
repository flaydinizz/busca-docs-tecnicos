"""PDF -> texto por página. Usa a camada de texto; faz OCR só nas páginas sem texto."""
import io
from concurrent.futures import ThreadPoolExecutor

import fitz  # PyMuPDF
import pytesseract
from PIL import Image

from . import config


def _ocr(png: bytes) -> str:
    img = Image.open(io.BytesIO(png))
    return pytesseract.image_to_string(img, lang=config.OCR_LANG, config="--psm 3")


def extract_pdf(path) -> tuple[list[tuple[int, str]], int]:
    """Retorna ([(numero_da_pagina, texto)], quantidade_de_paginas_com_ocr)."""
    doc = fitz.open(path)
    total = len(doc)
    pages: dict[int, str] = {}
    need_ocr: list[int] = []

    for i in range(1, total + 1):
        text = doc[i - 1].get_text("text").strip()
        if len(text) >= config.MIN_TEXT_CHARS:
            pages[i] = text
        else:
            need_ocr.append(i)

    # OCR em lotes pequenos: renderiza (thread principal, o PyMuPDF não é thread-safe)
    # e roda o Tesseract em paralelo (ele é um processo externo, então threads bastam).
    n_ocr = 0
    step = config.OCR_WORKERS * 2
    with ThreadPoolExecutor(config.OCR_WORKERS) as pool:
        for s in range(0, len(need_ocr), step):
            nums = need_ocr[s : s + step]
            pngs = [doc[n - 1].get_pixmap(dpi=config.OCR_DPI).tobytes("png") for n in nums]
            for n, txt in zip(nums, pool.map(_ocr, pngs)):
                pages[n] = txt.strip()
                n_ocr += 1

    doc.close()
    return [(n, pages.get(n, "")) for n in range(1, total + 1)], n_ocr
