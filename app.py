"""RestoLayout Gradio prototipi.

    python app.py            # sonra tarayıcıda http://127.0.0.1:7860

Akış: fiş fotoğrafı -> bozulma tespiti (MobileNetV3) -> DocRes restorasyonu -> Tesseract OCR
-> alan çıkarımı (LayoutLM; yoksa geçici kural tabanlı) -> kullanıcı onayı -> SQLite.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import gradio as gr

from restolayout import db
from restolayout.imio import imread_rgb
from restolayout.pipeline import MODES, TASK_TR, TYPE_TR, process, warmup
from restolayout.postprocess import normalize_total

ROOT = Path(__file__).resolve().parent
EXAMPLES = sorted(str(p) for p in (ROOT / "examples").glob("*.jpg"))
MODE_BY_LABEL = {v: k for k, v in MODES.items()}
TABLE_COLS = ["id", "created_at", "company", "date", "address", "total", "restore_mode", "tasks", "seconds",
              "user_edited", "file_name"]


def _con():
    return db.connect(os.environ.get("RESTOLAYOUT_DB", db.DEFAULT_DB))


def run(path, mode_label):
    if not path:
        raise gr.Error("Önce bir fiş fotoğrafı yükleyin.")
    img = imread_rgb(path)
    r = process(img, MODE_BY_LABEL[mode_label])

    probs = {TYPE_TR[k]: v for k, v in r["probs"].items()}
    tasks = ", ".join(TASK_TR[t] for t in r["tasks"]) or "yok (fiş temiz görünüyor)"
    t = r["timings"]
    info = (f"**Uygulanan görevler:** {tasks}  \n"
            f"**Süre:** toplam {t['toplam']:.1f} sn (tespit {t['tespit']:.1f}, restorasyon {t['restorasyon']:.1f}, "
            f"OCR {t['ocr']:.1f}, alan çıkarımı {t['alan_cikarimi']:.1f})  \n"
            f"**Alan çıkarımı:** {r['kie_backend']}")
    n = r["normalized"]
    f = r["fields"]
    state = {"file_name": Path(path).name, "mode": r["mode"], "probs": r["probs"], "tasks": r["tasks"],
             "seconds": t["toplam"], "raw": {"date": f.get("date"), "total": f.get("total")},
             "model_output": {"company": f.get("company") or "", "date": n["date"] or "",
                              "address": f.get("address") or "", "total": n["total"]}}
    total_txt = f"{n['total']:.2f}" if n["total"] is not None else (f.get("total") or "")
    return ((r["input"], r["restored"]), probs, info, r["ocr"]["text"],
            f.get("company") or "", n["date"] or (f.get("date") or ""), f.get("address") or "", total_txt,
            state, "")


def save(company, date, address, total, state):
    if not state:
        raise gr.Error("Kaydedilecek sonuç yok: önce bir fiş işleyin.")
    total_val = normalize_total(total) if total else None
    if total and total_val is None:
        raise gr.Error(f"Toplam tutar sayıya çevrilemedi: {total!r}")
    with _con() as con:
        rid = db.insert(con, fields={"company": company.strip(), "date": date.strip(), "address": address.strip(),
                                     "total": total_val},
                        raw=state["raw"], model_output=state["model_output"], degradations=state["probs"],
                        tasks=state["tasks"], restore_mode=state["mode"], seconds=state["seconds"],
                        file_name=state["file_name"])
    return f"✅ {rid} numaralı kayıt eklendi.", table()


def table():
    with _con() as con:
        rows = db.list_rows(con)
    return [[r.get(c) for c in TABLE_COLS] for r in rows]


def export():
    out = os.path.join(tempfile.gettempdir(), "restolayout_kayitlar.csv")
    with _con() as con:
        db.export_csv(con, out)
    return out


with gr.Blocks(title="RestoLayout") as demo:
    gr.Markdown("# RestoLayout\nBulanık, karanlık ya da gölgeli fiş fotoğrafını düzeltir, firma / tarih / adres / "
                "toplam alanlarını çıkarır ve onaylanan kaydı veritabanına yazar.")
    state = gr.State(None)
    with gr.Tab("Fiş işle"):
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(type="filepath", label="Fiş fotoğrafı", height=420)
                mode = gr.Radio(list(MODES.values()), value=MODES["restolayout"], label="Restorasyon kipi")
                btn = gr.Button("İşle", variant="primary")
                if EXAMPLES:
                    gr.Examples(EXAMPLES, inputs=inp, label="Örnek bozuk fişler")
            with gr.Column(scale=2):
                slider = gr.ImageSlider(label="Önce / sonra", height=520)
                with gr.Row():
                    probs = gr.Label(label="Tespit edilen bozulmalar", num_top_classes=3)
                    info = gr.Markdown()
        gr.Markdown("### Çıkarılan alanlar (gerekirse düzeltip onaylayın)")
        with gr.Row():
            company = gr.Textbox(label="Firma adı")
            date = gr.Textbox(label="Tarih (GG.AA.YYYY)")
            total = gr.Textbox(label="Toplam tutar")
        address = gr.Textbox(label="Adres", lines=2)
        with gr.Row():
            save_btn = gr.Button("Onayla ve kaydet", variant="primary")
            status = gr.Markdown()
        with gr.Accordion("OCR metni", open=False):
            ocr_text = gr.Textbox(lines=14, show_label=False)
    with gr.Tab("Kayıtlar"):
        grid = gr.Dataframe(headers=TABLE_COLS, value=table, interactive=False, wrap=True)
        with gr.Row():
            refresh = gr.Button("Yenile")
            csv_btn = gr.Button("CSV olarak indir")
        csv_file = gr.File(label="CSV")

    btn.click(run, [inp, mode], [slider, probs, info, ocr_text, company, date, address, total, state, status])
    save_btn.click(save, [company, date, address, total, state], [status, grid])
    refresh.click(table, None, grid)
    csv_btn.click(export, None, csv_file)


if __name__ == "__main__":
    warmup()
    demo.launch(theme=gr.themes.Soft())
