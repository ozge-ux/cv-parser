# pdf_parser.py - PDF'den metin çıkarma modülü

import io
from typing import Union


def extract_text_from_pdf(file_source: Union[str, io.BytesIO]) -> str:
    """
    PDF dosyasından metin çıkarır.
    pdfminer.six kütüphanesini kullanır.

    Args:
        file_source: Dosya yolu (str) veya BytesIO nesnesi

    Returns:
        Çıkarılan metin
    """
    try:
        from pdfminer.high_level import extract_text
        from pdfminer.layout import LAParams

        laparams = LAParams(
            line_margin=0.5,
            word_margin=0.1,
            char_margin=2.0,
            boxes_flow=0.5
        )

        text = extract_text(file_source, laparams=laparams)
        return _clean_text(text)

    except ImportError:
        # pdfminer yüklü değilse PyPDF2 ile dene
        return _extract_with_pypdf2(file_source)
    except Exception as e:
        print(f"PDF parse hatası (pdfminer): {e}")
        return _extract_with_pypdf2(file_source)


def _extract_with_pypdf2(file_source: Union[str, io.BytesIO]) -> str:
    """PyPDF2 ile fallback metin çıkarma."""
    try:
        import PyPDF2

        if isinstance(file_source, str):
            with open(file_source, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                pages = [page.extract_text() or "" for page in reader.pages]
        else:
            reader = PyPDF2.PdfReader(file_source)
            pages = [page.extract_text() or "" for page in reader.pages]

        text = "\n".join(pages)
        return _clean_text(text)

    except ImportError:
        raise RuntimeError(
            "PDF kütüphanesi bulunamadı. "
            "Lütfen şunu çalıştırın: pip install pdfminer.six"
        )
    except Exception as e:
        raise RuntimeError(f"PDF parse hatası: {e}")


def _clean_text(text: str) -> str:
    """PDF'den gelen ham metni temizler."""
    import re

    # Boş satırları temizle
    lines = text.splitlines()
    lines = [line.strip() for line in lines if line.strip()]

    # Fazla boşlukları temizle
    text = "\n".join(lines)
    text = re.sub(r" {2,}", " ", text)

    return text.strip()


# ── Test ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
        text = extract_text_from_pdf(pdf_path)
        print(f"Çıkarılan metin ({len(text)} karakter):")
        print(text[:500])
    else:
        print("Kullanım: python pdf_parser.py <pdf_dosyası>")
