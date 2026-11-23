"""Test helpers: a tiny PDF writer and a sample contract."""

from __future__ import annotations


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(pages: list[str]) -> bytes:
    """A minimal valid PDF with one text line per input line (Helvetica)."""
    n = len(pages)
    page_ids = [4 + 2 * i for i in range(n)]
    objs: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{' '.join(f'{p} 0 R' for p in page_ids)}] /Count {n} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, t in enumerate(pages):
        body = " ".join(f"({_esc(line)}) Tj T*" for line in t.split("\n"))
        stream = f"BT /F1 11 Tf 72 720 Td 14 TL {body} ET"
        objs.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page_ids[i] + 1} 0 R >>"
            ).encode()
        )
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream".encode())
    out = b"%PDF-1.4\n"
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{off:010d} 00000 n \n".encode() for off in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


SAMPLE_CONTRACT = """MASTER SUPPLY AGREEMENT

This Master Supply Agreement (the "Agreement") is entered into as of January 1, 2020 (the
"Effective Date") by and between Acme Corp., a Delaware corporation ("Supplier"), and
Widget Inc. ("Customer").

1. TERM AND TERMINATION

1.1 Term. This Agreement shall commence on the Effective Date and shall continue until
December 31, 2022, unless terminated earlier as provided herein.

1.2 Renewal. This Agreement shall automatically renew for successive one (1) year periods
unless either party gives written notice of non-renewal at least ninety (90) days before
the end of the then-current term.

1.3 Termination for Convenience. Customer may terminate this Agreement for any reason upon
thirty (30) days prior written notice to Supplier.

2. LIMITATION OF LIABILITY

2.1 In no event shall either party's aggregate liability under this Agreement exceed the
total fees paid by Customer in the twelve (12) months preceding the claim.

3. ASSIGNMENT

3.1 Neither party may assign this Agreement without the prior written consent of the
other party, which consent shall not be unreasonably withheld.

4. GOVERNING LAW

4.1 This Agreement shall be governed by and construed in accordance with the laws of the
State of New York, without regard to its conflict of laws principles.
"""
