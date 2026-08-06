"""
db.py
-----
SQLite database layer for the SME Google Ads Budget Optimizer.

Tables:
    uploads               -> one row per CSV upload session
    campaigns             -> raw + derived campaign metrics for each upload
    optimization_runs     -> one row per time the optimizer is executed
    optimization_results  -> per-campaign recommended budget for a given run
"""

import sqlite3
import os
from datetime import datetime
from contextlib import contextmanager

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ads_optimizer.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def db_cursor(commit=False):
    conn = get_connection()
    try:
        cur = conn.cursor()
        yield cur
        if commit:
            conn.commit()
    finally:
        conn.close()


def init_db():
    """Create all tables if they do not already exist."""
    with db_cursor(commit=True) as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS uploads (
                upload_id     INTEGER PRIMARY KEY AUTOINCREMENT,
                sme_name      TEXT NOT NULL,
                filename      TEXT,
                total_spend   REAL,
                total_revenue REAL,
                num_campaigns INTEGER,
                uploaded_at   TEXT NOT NULL
            )
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS campaigns (
                campaign_row_id  INTEGER PRIMARY KEY AUTOINCREMENT,
                upload_id        INTEGER NOT NULL,
                campaign_name    TEXT NOT NULL,
                spend            REAL,
                impressions       REAL,
                clicks            REAL,
                conversions       REAL,
                revenue           REAL,
                ctr               REAL,
                cpc               REAL,
                cpa               REAL,
                conversion_rate   REAL,
                roas              REAL,
                FOREIGN KEY (upload_id) REFERENCES uploads (upload_id) ON DELETE CASCADE
            )
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS optimization_runs (
                run_id            INTEGER PRIMARY KEY AUTOINCREMENT,
                upload_id         INTEGER NOT NULL,
                total_budget      REAL,
                predicted_revenue_before REAL,
                predicted_revenue_after  REAL,
                roas_before       REAL,
                roas_after        REAL,
                model_r2          REAL,
                created_at        TEXT NOT NULL,
                FOREIGN KEY (upload_id) REFERENCES uploads (upload_id) ON DELETE CASCADE
            )
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS optimization_results (
                result_id           INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id               INTEGER NOT NULL,
                campaign_name         TEXT NOT NULL,
                original_spend         REAL,
                recommended_spend      REAL,
                spend_change_pct       REAL,
                predicted_roas          REAL,
                predicted_revenue       REAL,
                action                  TEXT,
                FOREIGN KEY (run_id) REFERENCES optimization_runs (run_id) ON DELETE CASCADE
            )
        """)


def save_upload(sme_name, filename, df):
    """Persist an uploaded + cleaned campaign dataframe. Returns upload_id."""
    total_spend = float(df["spend"].sum())
    total_revenue = float(df["revenue"].sum())
    with db_cursor(commit=True) as cur:
        cur.execute("""
            INSERT INTO uploads (sme_name, filename, total_spend, total_revenue, num_campaigns, uploaded_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (sme_name, filename, total_spend, total_revenue, len(df), datetime.utcnow().isoformat()))
        upload_id = cur.lastrowid

        rows = [
            (
                upload_id, r["campaign_name"], r["spend"], r["impressions"], r["clicks"],
                r["conversions"], r["revenue"], r["ctr"], r["cpc"], r["cpa"],
                r["conversion_rate"], r["roas"]
            )
            for _, r in df.iterrows()
        ]
        cur.executemany("""
            INSERT INTO campaigns (
                upload_id, campaign_name, spend, impressions, clicks,
                conversions, revenue, ctr, cpc, cpa, conversion_rate, roas
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, rows)
    return upload_id


def save_optimization_run(upload_id, total_budget, rev_before, rev_after,
                           roas_before, roas_after, model_r2, result_df):
    with db_cursor(commit=True) as cur:
        cur.execute("""
            INSERT INTO optimization_runs (
                upload_id, total_budget, predicted_revenue_before, predicted_revenue_after,
                roas_before, roas_after, model_r2, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (upload_id, total_budget, rev_before, rev_after, roas_before, roas_after,
              model_r2, datetime.utcnow().isoformat()))
        run_id = cur.lastrowid

        rows = [
            (
                run_id, r["campaign_name"], r["original_spend"], r["recommended_spend"],
                r["spend_change_pct"], r["predicted_roas"], r["predicted_revenue"], r["action"]
            )
            for _, r in result_df.iterrows()
        ]
        cur.executemany("""
            INSERT INTO optimization_results (
                run_id, campaign_name, original_spend, recommended_spend,
                spend_change_pct, predicted_roas, predicted_revenue, action
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, rows)
    return run_id


def list_uploads():
    with db_cursor() as cur:
        cur.execute("SELECT * FROM uploads ORDER BY uploaded_at DESC")
        return [dict(r) for r in cur.fetchall()]


def get_campaigns_for_upload(upload_id):
    with db_cursor() as cur:
        cur.execute("SELECT * FROM campaigns WHERE upload_id = ?", (upload_id,))
        return [dict(r) for r in cur.fetchall()]


def list_optimization_runs():
    with db_cursor() as cur:
        cur.execute("""
            SELECT r.*, u.sme_name, u.filename
            FROM optimization_runs r
            JOIN uploads u ON u.upload_id = r.upload_id
            ORDER BY r.created_at DESC
        """)
        return [dict(r) for r in cur.fetchall()]


def get_results_for_run(run_id):
    with db_cursor() as cur:
        cur.execute("SELECT * FROM optimization_results WHERE run_id = ?", (run_id,))
        return [dict(r) for r in cur.fetchall()]


def delete_upload(upload_id):
    with db_cursor(commit=True) as cur:
        cur.execute("DELETE FROM uploads WHERE upload_id = ?", (upload_id,))
