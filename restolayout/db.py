"""SQLite veritabanı: kullanıcının onayladığı fiş kayıtları.

Her kayıtta hem kullanıcının onayladığı (gerekirse düzelttiği) alanlar hem de modelin ilk
çıktısı (ham JSON) saklanır. Böylece kullanıcının hangi alanları düzelttiği sonradan
incelenebilir (prototipte gerçek fotoğraflar için nitel değerlendirme).
"""
from __future__ import annotations

import csv
import io
import json
import os
import sqlite3
from datetime import datetime

DEFAULT_DB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "fisler.db")

FIELDS = ("company", "date", "address", "total")
FIELD_TR = {"company": "Firma adı", "date": "Tarih", "address": "Adres", "total": "Toplam tutar"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS receipts (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at     TEXT    NOT NULL,              -- kayıt zamanı (ISO 8601)
    file_name      TEXT,                          -- yüklenen dosyanın adı
    company        TEXT,
    date           TEXT,                          -- GG.AA.YYYY
    address        TEXT,
    total          REAL,                          -- ondalık sayı
    date_raw       TEXT,                          -- fişte okunan hâli
    total_raw      TEXT,
    degradations   TEXT,                          -- JSON: {"blur": 0.91, "lowlight": 0.12, "shadow": 0.80}
    tasks          TEXT,                          -- JSON: ["deshadowing", "deblurring"]
    restore_mode   TEXT,                          -- restorelayout | fixed3 | none
    seconds        REAL,                          -- uçtan uca işlem süresi
    user_edited    INTEGER NOT NULL DEFAULT 0,    -- kullanıcı en az bir alanı değiştirdi mi
    model_output   TEXT,                          -- modelin ilk çıktısı (JSON)
    image_path     TEXT                           -- isteğe bağlı: kaydedilen restore görüntü
);
"""


def connect(path: str = DEFAULT_DB) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def insert(con: sqlite3.Connection, *, fields: dict, raw: dict | None = None, model_output: dict | None = None,
           degradations: dict | None = None, tasks: list | None = None, restore_mode: str = "",
           seconds: float | None = None, file_name: str = "", image_path: str = "") -> int:
    """Onaylanan kaydı ekler, yeni kaydın id'sini döndürür.

    fields       : kullanıcının onayladığı değerler {"company":..., "date": "12.02.2018", "address":..., "total": 112.45}
    raw          : fişte okunan ham metinler {"date": "12/02/2018", "total": "RM 112.45"}
    model_output : modelin düzeltilmemiş çıktısı (user_edited bununla karşılaştırılarak hesaplanır)
    """
    raw = raw or {}
    model_output = model_output or {}
    edited = int(any(str(fields.get(k) or "") != str(model_output.get(k) or "") for k in FIELDS))
    cur = con.execute(
        """INSERT INTO receipts (created_at, file_name, company, date, address, total, date_raw, total_raw,
                                 degradations, tasks, restore_mode, seconds, user_edited, model_output, image_path)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (datetime.now().isoformat(timespec="seconds"), file_name,
         fields.get("company"), fields.get("date"), fields.get("address"), fields.get("total"),
         raw.get("date"), raw.get("total"),
         json.dumps(degradations or {}, ensure_ascii=False), json.dumps(tasks or [], ensure_ascii=False),
         restore_mode, seconds, edited, json.dumps(model_output, ensure_ascii=False), image_path))
    con.commit()
    return int(cur.lastrowid)


def list_rows(con: sqlite3.Connection, limit: int = 200) -> list[dict]:
    rows = con.execute("SELECT * FROM receipts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def delete(con: sqlite3.Connection, rid: int) -> None:
    con.execute("DELETE FROM receipts WHERE id = ?", (rid,))
    con.commit()


def export_csv(con: sqlite3.Connection, path: str) -> str:
    rows = list_rows(con, limit=10 ** 9)
    cols = [d[1] for d in con.execute("PRAGMA table_info(receipts)").fetchall()]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:   # Excel Türkçe karakterleri doğru açsın
        fh.write(buf.getvalue())
    return path
