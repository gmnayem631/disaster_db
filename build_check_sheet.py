"""Blind yes/no sheet of predictions that overlap no annotation (both models mixed).

Usage: python build_check_sheet.py --gold data/annotations/dev.spacy --name flood_dev
Reads  data/eval/<name>_errors.csv (from score_extraction.py score).
Writes data/eval/<name>_check.xlsx      (for the author: answer yes / no / unsure)
       data/eval/<name>_check_key.csv   (row -> which model; do not open before answering)
"""
import argparse
import csv

import spacy
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from spacy.tokens import DocBin

HEADER = ["row", "article", "found_text", "label_given", "sentence", "answer", "note"]


def build_items(errors_path, docs):
    items = {}
    with open(errors_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["error"] != "wrong" or r["annotated"]:
                continue
            art, start = r["article"], int(r["start"])
            key = (art, start, r["text"], r["predicted"])
            if key in items:
                items[key]["models"].add(r["model"])
                continue
            doc = docs[int(art.split("-")[-1]) - 1]
            sent = next((s.text for s in doc.sents if s.start_char <= start < s.end_char), "")
            items[key] = {"article": art, "start": start, "text": r["text"], "label": r["predicted"],
                          "sentence": sent, "models": {r["model"]}}
    return sorted(items.values(), key=lambda x: (x["article"], x["start"]))


def write_xlsx(path, items):
    wb = Workbook()
    ws = wb.active
    ws.title = "check"
    ws.append(HEADER)
    for i, it in enumerate(items, 1):
        found = it["text"] if len(it["text"]) <= 30 else "(whole sentence)"
        ws.append([i, it["article"], found, it["label"], it["sentence"], "", ""])
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="305496")
        c.alignment = Alignment(horizontal="center", vertical="center")
    for col, width in zip("ABCDEFG", [6, 9, 22, 18, 80, 10, 25]):
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        row[5].fill = PatternFill("solid", fgColor="FFF2CC")
    dv = DataValidation(type="list", formula1='"yes,no,unsure"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"F2:F{ws.max_row}")
    ws.freeze_panes = "A2"
    wb.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="data/annotations/dev.spacy")
    ap.add_argument("--name", default="flood_dev")
    args = ap.parse_args()
    nlp = spacy.blank("xx")
    nlp.add_pipe("sentencizer")
    docs = [nlp(d.text) for d in DocBin().from_disk(args.gold).get_docs(nlp.vocab)]
    items = build_items(f"data/eval/{args.name}_errors.csv", docs)
    write_xlsx(f"data/eval/{args.name}_check.xlsx", items)
    with open(f"data/eval/{args.name}_check_key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row", "article", "start", "text", "label", "models"])
        for i, it in enumerate(items, 1):
            w.writerow([i, it["article"], it["start"], it["text"], it["label"], "+".join(sorted(it["models"]))])
    print(f"{len(items)} rows: {sum('xlmr' in x['models'] for x in items)} from XLM-R, "
          f"{sum('qwen' in x['models'] for x in items)} from Qwen")


if __name__ == "__main__":
    main()
