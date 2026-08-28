"""Extract real study dates from PDF headers for fetal echo studies.
Usage: python extract_study_dates.py $SLURM_ARRAY_TASK_ID
"""
import pdfplumber, re, csv, sys
from datetime import datetime
from pathlib import Path

BASE = Path("/lab-share/Cardio-Mayourian-e2/Public")
FETAL_CSV = BASE / "Echo_Clip/fetal_echo_eventid.csv"
MANIFEST = BASE / "Echo_Clip/manifest.txt"
OUTPUT_DIR = BASE / "Fetal_Echo_Embeddings/date_chunks"
CHUNK_SIZE = 1000

DATE_FMTS = ["%B %d, %Y", "%d-%b-%Y", "%b %d, %Y", "%m/%d/%Y"]

def parse_study_date(text):
    m = re.search(r"Date\s*:\s*(.+?)(?:\d{2}:\d{2}|DOPPLER|$)", text)
    if not m:
        return ""
    raw = m.group(1).strip().rstrip(",").strip()
    for fmt in DATE_FMTS:
        try:
            return datetime.strptime(raw, fmt).strftime("%Y%m%d")
        except ValueError:
            continue
    return ""

def main():
    task_id = int(sys.argv[1])

    fetal = set()
    with open(FETAL_CSV) as f:
        for line in f:
            fetal.add(line.strip().strip("\r"))
    fetal.discard("event_id")

    sid_to_path = {}
    with open(MANIFEST) as f:
        for line in f:
            p = line.strip()
            sid = p.split("/")[-1].split("_")[0]
            if sid in fetal:
                sid_to_path[sid] = BASE / p

    sids = sorted(sid_to_path.keys())
    start = task_id * CHUNK_SIZE
    end = min(start + CHUNK_SIZE, len(sids))
    chunk = sids[start:end]
    if not chunk:
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / f"chunk_{task_id:04d}.csv", "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["Study_ID", "Date"])
        for sid in chunk:
            pdf_path = sid_to_path[sid]
            date_str = ""
            try:
                with pdfplumber.open(pdf_path) as pdf:
                    text = pdf.pages[0].extract_text() or ""
                date_str = parse_study_date(text)
            except Exception:
                pass
            w.writerow([sid, date_str])

    print(f"Task {task_id}: {len(chunk)} studies processed")

if __name__ == "__main__":
    main()
