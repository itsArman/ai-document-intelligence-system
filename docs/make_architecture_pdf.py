#!/usr/bin/env python3
"""n8n-style node-and-line architecture PDF for the Document Intelligence System.

Usage: python docs/make_architecture_pdf.py [output.pdf]
Default output: ~/workspace/your_files/Care-Guide-Architecture.pdf
"""
import sys
from pathlib import Path

import pymupdf

W, H = 1191, 842  # A3 landscape points
BG = (0.13, 0.13, 0.18)
DOT = (0.22, 0.22, 0.28)
CARD = (0.19, 0.19, 0.25)
CARD_EDGE = (0.35, 0.35, 0.45)
WHITE = (0.95, 0.95, 0.97)
GREY = (0.72, 0.72, 0.78)
LINE = (0.62, 0.62, 0.72)
COLORS = {
    "blue": (0.20, 0.55, 0.95), "green": (0.15, 0.75, 0.45),
    "orange": (0.95, 0.55, 0.15), "purple": (0.62, 0.35, 0.95),
    "red": (0.92, 0.30, 0.35), "teal": (0.10, 0.75, 0.75),
    "yellow": (0.95, 0.80, 0.20), "pink": (0.92, 0.40, 0.65),
}


def page(doc, title, subtitle, num):
    p = doc.new_page(width=W, height=H)
    p.draw_rect(pymupdf.Rect(0, 0, W, H), color=BG, fill=BG)
    for x in range(30, W, 30):
        for y in range(30, H, 30):
            p.draw_circle(pymupdf.Point(x, y), 1.2, color=DOT, fill=DOT)
    p.insert_text((40, 52), title, fontsize=27, fontname="hebo", color=WHITE)
    p.insert_text((40, 78), subtitle, fontsize=13, fontname="helv", color=GREY)
    p.insert_text((W - 150, 52), f"{num} / 5", fontsize=13, fontname="helv", color=GREY)
    p.insert_text((40, H - 22),
                  "AI-Powered Document Intelligence System  |  180 tests passing  |  "
                  "external audit 92/100  |  no API key needed to run",
                  fontsize=10.5, fontname="helv", color=GREY)
    return p


def node(p, x, y, w, h, color, icon, title, lines):
    r = pymupdf.Rect(x, y, x + w, y + h)
    p.draw_rect(r, color=CARD_EDGE, fill=CARD, width=1.2, radius=0.09)
    c = COLORS[color]
    p.draw_rect(pymupdf.Rect(x, y, x + 7, y + h), color=c, fill=c, radius=0.4)
    p.draw_circle(pymupdf.Point(x + 34, y + 30), 17, color=c, fill=c)
    tw = pymupdf.get_text_length(icon, fontname="hebo", fontsize=13)
    p.insert_text((x + 34 - tw / 2, y + 35), icon, fontsize=13, fontname="hebo", color=WHITE)
    p.insert_text((x + 60, y + 27), title, fontsize=14.5, fontname="hebo", color=WHITE)
    ly = y + 47
    for ln in lines:
        p.insert_text((x + 60, ly), ln, fontsize=10.5, fontname="helv", color=GREY)
        ly += 15
    # ports
    for px, py in ((x, y + h / 2), (x + w, y + h / 2)):
        p.draw_circle(pymupdf.Point(px, py), 4.5, color=LINE, fill=BG, width=1.6)
    return r


def edge(p, a, b, label="", dashed=False, color=LINE, dy=0):
    """a, b are Rects; connect right port of a to left port of b (or nearest)."""
    acx, acy = (a.x0 + a.x1) / 2, (a.y0 + a.y1) / 2
    bcx, bcy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
    if abs(bcy - acy) > 90 and abs(bcx - acx) < 160:  # vertical
        x1, y1 = acx, a.y1 if bcy > acy else a.y0
        x2, y2 = bcx, b.y0 if bcy > acy else b.y1
        s = 1 if bcy > acy else -1
        c1 = pymupdf.Point(x1, y1 + 55 * s)
        c2 = pymupdf.Point(x2, y2 - 55 * s)
    elif bcx >= acx:  # left -> right
        x1, y1, x2, y2 = a.x1, acy, b.x0, bcy
        mx = max(40, abs(x2 - x1) / 2)
        c1, c2 = pymupdf.Point(x1 + mx, y1), pymupdf.Point(x2 - mx, y2)
    else:  # right -> left (snake back)
        x1, y1, x2, y2 = a.x0, acy, b.x1, bcy
        mx = max(40, abs(x2 - x1) / 2)
        c1, c2 = pymupdf.Point(x1 - mx, y1), pymupdf.Point(x2 + mx, y2)
    shape = p.new_shape()
    shape.draw_bezier(pymupdf.Point(x1, y1), c1, c2, pymupdf.Point(x2, y2))
    shape.finish(color=color, width=1.8, dashes="[5 4]" if dashed else None)
    shape.commit()
    p.draw_circle(pymupdf.Point(x2, y2), 3.2, color=color, fill=color)
    if label:
        lx, ly = (x1 + x2) / 2, (y1 + y2) / 2 - 7 + dy
        tw = pymupdf.get_text_length(label, fontname="helv", fontsize=10)
        p.draw_rect(pymupdf.Rect(lx - tw / 2 - 5, ly - 11, lx + tw / 2 + 5, ly + 4),
                    color=BG, fill=BG)
        p.insert_text((lx - tw / 2, ly), label, fontsize=10, fontname="helv", color=GREY)


def group(p, x, y, w, h, label, color):
    c = COLORS[color]
    p.draw_rect(pymupdf.Rect(x, y, x + w, y + h), color=c, width=1.1,
                dashes="[7 5]", radius=0.04)
    p.insert_text((x + 12, y + 20), label, fontsize=11, fontname="hebo", color=c)


def build(out):
    doc = pymupdf.open()

    # ---------- 1 System overview ----------
    p = page(doc, "1  System Overview",
             "Upload to result: every document flows left to right, optional AI stages dashed", 1)
    u = node(p, 40, 150, 190, 92, "blue", "U", "User", ["office PC / browser", "up to 2000 files"])
    ui = node(p, 275, 150, 205, 92, "blue", "R", "React Dashboard", ["Vite SPA, port 5173", "upload / review / search"])
    api = node(p, 525, 150, 205, 92, "green", "A", "FastAPI Backend", ["REST API, port 8000", "status / correct / export"])
    sec = node(p, 775, 150, 205, 92, "red", "S", "Security Guard", ["quarantine, rate limit", "host check, CSP headers"])
    q = node(p, 1010, 150, 150, 92, "orange", "Q", "Job Queue", ["persistent jobs","restart-safe"])
    wk = node(p, 1010, 330, 150, 92, "orange", "W", "Workers", ["parallel pool","serial OCR"])
    pr = node(p, 775, 330, 205, 92, "purple", "P", "Processing", ["PDF / OCR / sheets", "split multi-invoice"])
    ex = node(p, 525, 330, 205, 92, "purple", "E", "Extract + Validate", ["rules + grounded LLM", "cross-verify, review flag"])
    db = node(p, 275, 330, 205, 92, "teal", "D", "Database", ["SQLite default (WAL)", "PostgreSQL optional"])
    se = node(p, 40, 330, 190, 92, "teal", "F", "Search + Export", ["keyword + semantic", "CSV / JSON, selection"])
    edge(p, u, ui); edge(p, ui, api, "REST"); edge(p, api, sec); edge(p, sec, q, "enqueue")
    edge(p, q, wk, "claim"); edge(p, wk, pr); edge(p, pr, ex); edge(p, ex, db, "store")
    edge(p, db, se); edge(p, se, ui, "results", dashed=True)
    group(p, 40, 545, 1115, 190, "OPTIONAL  -  system runs fully without these", "yellow")
    r1 = node(p, 70, 590, 240, 100, "yellow", "R", "Redis + RQ", ["QUEUE_BACKEND=rq", "multi-host scale profile"])
    r2 = node(p, 345, 590, 240, 100, "yellow", "L", "Ollama Local LLM", ["qwen2.5:1.5b, free, CPU", "label-less invoices"])
    r3 = node(p, 620, 590, 240, 100, "yellow", "B", "Articul8 Bivia", ["advisory 2nd opinion", "feature summary only"])
    r4 = node(p, 895, 590, 240, 100, "yellow", "V", "Embeddings", ["fastembed bge-small 384d", "TF-IDF labelled fallback"])
    edge(p, r1, q, "", dashed=True); edge(p, r2, ex, "", dashed=True)
    edge(p, r3, ex, "", dashed=True); edge(p, r4, se, "", dashed=True)

    # ---------- 2 Pipelines ----------
    p = page(doc, "2  Document Pipelines",
             "Seven formats in, one record per invoice out - nothing silently lost", 2)
    up = node(p, 40, 330, 180, 100, "blue", "U", "Upload", ["PDF JPG PNG TIFF", "XLSX XLS CSV, 200 MB"])
    sn = node(p, 265, 330, 195, 100, "red", "S", "Sniff + Quarantine", ["magic bytes, macros", "zip-bomb, active PDF"])
    edge(p, up, sn)
    branches = [
        ("orange", "1", "PDF Digital", ["PyMuPDF page-by-page", "1000 pages in 0.11 s"], 120),
        ("orange", "2", "PDF Scanned", ["page-parallel OCR", "progress + failed pages"], 255),
        ("purple", "3", "Image OCR", ["multi-pass RapidOCR", "Bangla+English merge"], 390),
        ("teal", "4", "Spreadsheet / CSV", ["register = row per invoice", "single-invoice layout"], 525),
    ]
    rects = []
    for col, ic, t, lines, y in branches:
        r = node(p, 510, y, 235, 100, col, ic, t, lines)
        edge(p, sn, r)
        rects.append(r)
    sp = node(p, 790, 255, 180, 100, "green", "S", "Split Parts", ["multi-invoice PDF", "TIFF frames, rows"])
    for r in rects:
        edge(p, r, sp)
    xt = node(p, 790, 420, 180, 100, "purple", "E", "Extraction", ["dynamic fields, items", "LLM grounded fill"])
    va = node(p, 1010, 420, 150, 100, "purple", "V", "Validation", ["math, dupes","PDF-Excel check"])
    mr = node(p, 1010, 255, 150, 100, "pink", "M", "Manual Review", ["popup: original","problem marked"])
    ok = node(p, 1010, 585, 150, 100, "green", "OK", "Done", ["searchable","CSV / JSON"])
    edge(p, sp, xt, "per invoice"); edge(p, xt, va)
    edge(p, va, mr, "uncertain"); edge(p, va, ok, "clean")
    edge(p, mr, ok, "fixed", dashed=True)

    # ---------- 3 ERD ----------
    p = page(doc, "3  Database Schema",
             "SQLite by default, PostgreSQL via DATABASE_URL - same schema", 3)
    docs = node(p, 400, 210, 390, 330, "teal", "D", "documents", [
        "id  TEXT  PK", "filename, file_type, size_bytes",
        "content_hash  SHA-256, indexed", "status  queued|processing|done|",
        "          failed|quarantined", "parent_id, part_index, part_total",
        "invoice_number  indexed", "extracted_text",
        "result_json  fields + line_items", "validation_errors  JSON",
        "manual_review  0/1", "processing_meta, ai_decision_json",
        "embedding_json  semantic vector", "error, created_at, updated_at"])
    jobs = node(p, 60, 150, 250, 150, "orange", "J", "jobs", [
        "id  TEXT  PK", "document_id  FK", "kind, status, attempts",
        "worker, error", "created_at, updated_at"])
    hist = node(p, 60, 430, 250, 150, "blue", "H", "processing_history", [
        "id  INTEGER  PK", "document_id  FK", "event  queued|processing|",
        "  completed|correction", "detail, created_at"])
    cache = node(p, 880, 150, 250, 150, "purple", "C", "page_cache", [
        "document_id  PK (part)", "page  PK (part)", "text  per-page OCR",
        "resume / retry failed", "created_at"])
    audit = node(p, 880, 430, 250, 150, "red", "A", "audit_log", [
        "id  INTEGER  PK", "event  export|clear|",
        "  quarantine|rate-limit", "ip, detail, created_at",
        "no content, no secrets"])
    edge(p, docs, jobs, "1 : N"); edge(p, docs, hist, "1 : N")
    edge(p, docs, cache, "1 : N"); edge(p, docs, audit, "events", dashed=True)
    p.insert_text((400, 600), "Multi-invoice parts = sibling documents rows sharing one original "
                  "(parent_id = first part).", fontsize=12, fontname="helv", color=GREY)
    p.insert_text((400, 626), "Indexes: status, created_at, invoice_number, manual_review, "
                  "content_hash, history(document_id).", fontsize=12, fontname="helv", color=GREY)
    p.insert_text((400, 652), "Register rows and TIFF frames use the same part mechanism.",
                  fontsize=12, fontname="helv", color=GREY)

    # ---------- 4 Module map ----------
    p = page(doc, "4  Module Map",
             "backend/app modules and who calls whom - one job, one module", 4)
    fe = node(p, 40, 330, 180, 100, "blue", "R", "frontend/", ["React main.jsx", "dashboard UI"])
    main = node(p, 265, 330, 195, 100, "green", "M", "main.py", ["FastAPI routes, workers", "upload/search/export"])
    edge(p, fe, main, "REST")
    mods = [
        ("red", "S", "security.py", ["quarantine, headers", "rate limit, audit"], 105),
        ("orange", "P", "processing.py", ["PDF/OCR/sheets, split", "Bangla merge"], 225),
        ("purple", "E", "extraction.py", ["fields, items, dates", "dynamic label:value"], 345),
        ("purple", "V", "validation.py", ["math, duplicates", "cross-verify"], 465),
        ("teal", "D", "db.py", ["schema, jobs queue", "search, export rows"], 585),
    ]
    for col, ic, t, lines, y in mods:
        r = node(p, 510, y, 225, 95, col, ic, t, lines)
        edge(p, main, r)
    ai = [
        ("yellow", "L", "llm_local.py", ["Ollama grounded fill"], 165),
        ("yellow", "B", "ai_decision.py", ["Articul8 advisory"], 285),
        ("yellow", "A", "articul8_client.py", ["choice API, breaker"], 405),
        ("yellow", "V", "embeddings.py", ["fastembed / TF-IDF"], 525),
    ]
    for col, ic, t, lines, y in ai:
        r = node(p, 790, y, 215, 95, col, ic, t, lines)
        edge(p, main, r, "", dashed=True)
    rq = node(p, 790, 650, 215, 80, "orange", "Q", "rq_worker.py", ["optional Redis/RQ"])
    edge(p, main, rq, "", dashed=True)
    tst = node(p, 1035, 330, 130, 100, "green", "T", "tests/", ["180 tests","regressions"])
    edge(p, main, tst, "verified", dashed=True)

    # ---------- 5 Deployment ----------
    p = page(doc, "5  Deployment / Easy Setup",
             "Clone, double-click, running - no key, no account, localhost only", 5)
    steps = [
        ("blue", "1", "git clone", ["public GitHub repo", "itsArman / ai-document-",
                                    "intelligence-system"]),
        ("green", "2", "START.bat / start.sh", ["double-click (Windows)", "./start.sh (Linux/Mac)"]),
        ("orange", "3", "run.py launcher", ["checks Python 3.12", "creates .venv, pip install"]),
        ("purple", "4", "Frontend deps", ["npm ci (npm.cmd on", "Windows, no policy issue)"]),
        ("pink", "5", "Bangla OCR setup", ["Tesseract auto-install", "ben+eng data, hash-pinned"]),
    ]
    rects = []
    for i, (col, ic, t, lines) in enumerate(steps):
        r = node(p, 40 + i * 228, 170, 205, 115, col, ic, t, lines)
        if rects:
            edge(p, rects[-1], r)
        rects.append(r)
    be = node(p, 275, 400, 300, 110, "green", "B", "Backend  127.0.0.1:8000", [
        "FastAPI + workers", "health shows LLM / OCR status"])
    fe2 = node(p, 650, 400, 300, 110, "blue", "F", "Dashboard  127.0.0.1:5173", [
        "opens in browser automatically", "Ctrl+C stops both"])
    edge(p, rects[-1], be); edge(p, be, fe2)
    group(p, 40, 580, 1115, 165, "OPTIONAL DOCKER  -  compose profiles, localhost-bound ports, non-root", "teal")
    d1 = node(p, 70, 625, 330, 95, "teal", "D", "docker compose up", [
        "backend + frontend", "127.0.0.1 ports only"])
    d2 = node(p, 440, 625, 330, 95, "teal", "S", "--profile scale", [
        "PostgreSQL + Redis/RQ", "no published DB ports"])
    d3 = node(p, 810, 625, 330, 95, "yellow", "!", "Production note", [
        "enable auth + HTTPS first", "not internet-facing as-is"])
    edge(p, d1, d2, "", dashed=True); edge(p, d2, d3, "", dashed=True)

    doc.set_metadata({"title": "AI Document Intelligence System - Architecture",
                      "author": "Md. Arman"})
    doc.save(out)
    print(out)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1
          else str(Path.home() / "workspace/your_files/Care-Guide-Architecture.pdf"))
