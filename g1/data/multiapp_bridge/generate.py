#!/usr/bin/env python3
"""Generate 80 zero-overlap, trace-driven Multi-App Distribution Bridge tasks
for Stage 4 `specialist_multiapp_rl` in native `lite.osworld` JSONL format.

Design principles (aligned with CUA-Lite synth/AGENTS.md & G1 forensic audit):
1. ZERO eval contamination / ZERO eval mimicry:
   - Built 100% from scratch on brand-new real-world domains (botanical garden,
     observatory, bicycle shop, bakery, marine survey, orchestra, solar microgrid,
     pottery studio, bookstore, trail guide, weather bureau, robotics club, etc.).
   - Never reuses any official eval_ma filename, prompt, or seed file.
2. Closes exact empirical distribution + failure gaps observed on eval_ma_ep2
   (19/90 = 21.1%):
   - Bucket 1 (26 tasks): chrome_browser_cross (ep2 5/24 = 20.8%; synth had 6)
   - Bucket 2 (16 tasks): calc_cross_app       (ep2 1/17 =  5.9%)
   - Bucket 3 (14 tasks): writer_doc_cross     (ep2 1/9  = 11.1%)
   - Bucket 4 (12 tasks): thunderbird_cross    (ep2 1/9  = 11.1%; clean synth had 0)
   - Bucket 5 (12 tasks): image_impress_cross  (ep2 4/15 = 26.7%, impress 0/4!)
3. Strictly deterministic evaluators (zero free-prose exact-match traps):
   - compare_table (LO-normalized gold), compare_csv, compare_text_file,
     compare_docx_files_and_ignore_new_lines, compare_docx_tables,
     compare_archive, is_expected_tabs, check_image_size.
4. Staged difficulty (tier="L1" focused 2-app vs tier="L2" richer 2-3 app)
   so early RL waves get dense non-zero GRPO gradient and anneal smoothly.
5. Every task ships with an exact oracle (`oracle_actions`) ready for live
   container `noop=0.0` + `oracle=1.0` verification via CUA-Lite's `validate.py`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import textwrap
from pathlib import Path
from typing import Any

DESKTOP = "/home/user/Desktop"
TMP = "/tmp"

TB_PROFILE_URL = (
    "https://huggingface.co/datasets/xlangai/ubuntu_osworld_file_cache"
    "/resolve/main/thunderbird/dd84e895-72fd-4023-a336-97689ded257c"
    "/thunderbird-profile.tar.gz"
)
TB_PROFILE_DIR = "/home/user/.thunderbird/t5q2a5hp.default-release"

NOISE_MULTI_APPS = {
    "candidates": ["mouse_jitter", "window_resize", "desktop_files", "notification"],
    "max_apply": 2,
}

LO_SAVE_POSTCONFIG: list[dict[str, Any]] = [
    {"type": "activate_window", "parameters": {"window_name": "LibreOffice"}},
    {"type": "sleep", "parameters": {"seconds": 0.5}},
    {"type": "key", "parameters": {"key": "ctrl+s"}},
    {"type": "sleep", "parameters": {"seconds": 1.0}},
    {"type": "key", "parameters": {"key": "alt+f"}},
    {"type": "sleep", "parameters": {"seconds": 0.3}},
    {"type": "key", "parameters": {"key": "s"}},
    {"type": "sleep", "parameters": {"seconds": 1.5}},
]

_LO_NORMALIZE_PY = """
import os as _os, subprocess as _sp, tempfile as _tf, shutil as _sh
_td = _tf.mkdtemp()
try:
    _sp.run(["soffice", "--headless", "--norestore", "--nofirststartwizard",
             "--convert-to", {fmt!r}, "--outdir", _td, {path!r}],
            capture_output=True, env={{**_os.environ, "DISPLAY": ":1"}}, timeout=120)
    _conv = _os.path.join(_td, _os.path.basename({path!r}))
    if _os.path.exists(_conv):
        _sh.copy(_conv, {path!r})
finally:
    _sh.rmtree(_td, ignore_errors=True)
"""


def _exec(cmd: str) -> dict[str, Any]:
    return {"type": "execute", "parameters": {"command": cmd, "shell": True}}


def _py(code: str) -> dict[str, Any]:
    body = textwrap.dedent(code).strip("\n")
    return _exec(f"python3 << 'PYEOF'\n{body}\nPYEOF")


def _write_text_step(path: str, content: str) -> dict[str, Any]:
    return _py(f"""
        import os
        path = {path!r}
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write({content!r})
    """)


def _build_xlsx_step(path: str, sheets: dict[str, list[list[Any]]], normalize: bool = True) -> dict[str, Any]:
    norm = _LO_NORMALIZE_PY.format(fmt="xlsx", path=path).strip("\n") if normalize else ""
    code = textwrap.dedent(f"""\
        import os
        from openpyxl import Workbook
        path = {path!r}
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        wb = Workbook()
        sheets = {sheets!r}
        first = True
        for sname, rows in sheets.items():
            ws = wb.active if first else wb.create_sheet(title=sname)
            ws.title = sname
            first = False
            for r in rows:
                ws.append(list(r))
        wb.save(path)
    """)
    if norm:
        code = code + "\n" + norm + "\n"
    return _py(code)


def _build_docx_step(
    path: str,
    paragraphs: list[str],
    table_rows: list[list[Any]] | None = None,
    normalize: bool = False,
) -> dict[str, Any]:
    norm = _LO_NORMALIZE_PY.format(fmt="docx", path=path).strip("\n") if normalize else ""
    code = textwrap.dedent(f"""\
        import os
        from docx import Document
        path = {path!r}
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        doc = Document()
        for p in {paragraphs!r}:
            doc.add_paragraph(str(p))
        trows = {table_rows!r}
        if trows:
            tbl = doc.add_table(rows=len(trows), cols=len(trows[0]))
            for i, row in enumerate(trows):
                for j, val in enumerate(row):
                    tbl.cell(i, j).text = str(val)
        doc.save(path)
    """)
    if norm:
        code = code + "\n" + norm + "\n"
    return _py(code)


def _build_pptx_step(path: str, slides: list[dict[str, Any]]) -> dict[str, Any]:
    return _py(f"""
        import os
        from pptx import Presentation
        path = {path!r}
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        prs = Presentation()
        for sl in {slides!r}:
            layout = prs.slide_layouts[1]
            slide = prs.slides.add_slide(layout)
            slide.shapes.title.text = sl['title']
            tf = slide.placeholders[1].text_frame
            bullets = sl.get('bullets', [])
            if bullets:
                tf.text = bullets[0]
                for b in bullets[1:]:
                    tf.add_paragraph().text = b
            if sl.get('notes'):
                slide.notes_slide.notes_text_frame.text = sl['notes']
        prs.save(path)
    """)


def _chrome_launch_steps(urls: list[str]) -> list[dict[str, Any]]:
    return [
        _exec("pkill -9 -f '[/]opt/google/chrome' 2>/dev/null || true; rm -rf /home/user/chrome-data/Default/Sessions /home/user/chrome-data/Default/Session* 2>/dev/null || true; sleep 1"),
        {
            "type": "launch",
            "parameters": {
                "command": [
                    "google-chrome",
                    "--no-sandbox",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--remote-debugging-port=1337",
                    "--user-data-dir=/home/user/chrome-data",
                    "--remote-allow-origins=*",
                    *urls,
                ]
            },
        },
        {"type": "sleep", "parameters": {"seconds": 4}},
    ]


def _open_lo_steps(path: str, app_flag: str) -> list[dict[str, Any]]:
    basename = path.rsplit("/", 1)[-1]
    return [
        {"type": "launch", "parameters": {"command": ["libreoffice", app_flag, path]}},
        {"type": "sleep", "parameters": {"seconds": 4}},
        {"type": "activate_window", "parameters": {"window_name": basename}},
    ]


def _make_row(
    task_id: str,
    bucket: str,
    tier: str,
    instruction: str,
    config: list[dict[str, Any]],
    evaluator: dict[str, Any],
    oracle_actions: list[dict[str, Any]],
    *,
    oracle_after_postconfig: bool = False,
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "instruction": instruction,
        "metadata": {
            "others": {
                "domain": "multi_apps",
                "source": f"g1_bridge:{bucket}:{tier}",
                "bridge_bucket": bucket,
                "bridge_tier": tier,
                "oracle_actions": oracle_actions,
                "oracle_after_postconfig": oracle_after_postconfig,
            },
            "config": config,
            "evaluator": evaluator,
            "noise": NOISE_MULTI_APPS,
        },
    }


def _styled_html(title: str, subtitle: str, rows: list[tuple[str, ...]], headers: tuple[str, ...], extra_note: str = "") -> str:
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = "\n".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
        for r in rows
    )
    return textwrap.dedent(f"""\
        <!DOCTYPE html>
        <html lang="en">
        <head><meta charset="utf-8"><title>{title}</title>
        <style>
        body {{ font-family: Arial, sans-serif; margin: 32px; background: #f8fafc; color: #1e293b; }}
        h1 {{ color: #0f172a; margin-bottom: 4px; }}
        p.sub {{ color: #475569; margin-top: 0; }}
        table {{ border-collapse: collapse; width: 100%; max-width: 820px; background: #fff; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
        th, td {{ border: 1px solid #cbd5e1; padding: 10px 14px; text-align: left; }}
        th {{ background: #e2e8f0; }}
        </style></head>
        <body>
        <h1>{title}</h1>
        <p class="sub">{subtitle}</p>
        <table><thead><tr>{th}</tr></thead><tbody>
        {trs}
        </tbody></table>
        <p>{extra_note}</p>
        </body></html>
    """)


# ============================================================================
# BUCKET 1: chrome_browser_cross (26 tasks: 14 L1 + 12 L2)
# ============================================================================
def build_chrome_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 1A (8 L1): Styled local HTML page opened in Chrome -> extract filtered/sorted CSV
    specs_1a = [
        ("botanical_hours", "Botanical Conservatory Directory", "Spring Exhibit Schedule",
         ("Pavilion", "OpeningTime", "FeeUSD"),
         [("Orchid Dome", "09:00", "12"), ("Alpine House", "10:00", "8"), ("Fern Grotto", "09:30", "15"),
          ("Desert Pavilion", "11:00", "10"), ("Palm Atrium", "08:30", "14")],
         10, "FeeUSD", "botanical_catalog.html", "paid_exhibits.csv"),
        ("observatory_log", "Mt. Cedar Observatory Catalog", "Confirmed Exoplanet Candidates",
         ("Target", "PeriodDays", "RadiusEarth"),
         [("Kepler-901b", "14", "2.4"), ("Cedar-44c", "88", "1.6"), ("Vega-12d", "210", "3.1"),
          ("Lyra-7b", "9", "1.2"), ("Cygnus-31e", "45", "2.8")],
         2.0, "RadiusEarth", "observatory_targets.html", "large_candidates.csv"),
        ("bike_inventory", "Spoke & Trail Bike Shop", "2025 Commuter Frame Specs",
         ("Model", "WeightKg", "PriceUSD"),
         [("RiverRun 3", "11.4", "680"), ("MetroGlide", "9.8", "920"), ("HillCrest X", "12.6", "540"),
          ("UrbanSwift", "10.2", "810"), ("PathFinder S", "13.1", "490")],
         700, "PriceUSD", "bike_catalog.html", "premium_bikes.csv"),
        ("ferry_schedule", "Harbor Island Ferry Authority", "Weekday Departure Fares",
         ("Route", "DurationMin", "FareUSD"),
         [("North Pier", "25", "7"), ("Pine Cove", "40", "14"), ("Lighthouse Point", "55", "19"),
          ("South Dock", "20", "6"), ("Cedar Bay", "35", "12")],
         10, "FareUSD", "ferry_routes.html", "long_ferries.csv"),
        ("solar_panels", "Helios Microgrid Catalog", "Residential Module Ratings",
         ("Panel", "EfficiencyPct", "Wattage"),
         [("Helios-380", "20.4", "380"), ("SunPeak-425", "22.1", "425"), ("EcoCell-350", "19.2", "350"),
          ("VoltMax-460", "22.8", "460"), ("RayLite-400", "21.0", "400")],
         400, "Wattage", "solar_specs.html", "high_watt_panels.csv"),
        ("bakery_menu", "Hearthstone Artisan Bakery", "Weekend Pastry Batch Plan",
         ("Pastry", "Calories", "PriceUSD"),
         [("Cardamom Bun", "340", "4.50"), ("Almond Croissant", "420", "5.75"), ("Fig Tart", "310", "6.25"),
          ("Rye Scone", "290", "3.80"), ("Pistachio Brioche", "390", "5.50")],
         5.0, "PriceUSD", "bakery_menu.html", "specialty_pastries.csv"),
        ("library_branches", "Metro Public Library Network", "Branch Collection Counts",
         ("Branch", "StudyRooms", "VolumesK"),
         [("Central Hall", "14", "185"), ("Westside", "6", "74"), ("Riverview", "9", "112"),
          ("Oak Park", "4", "58"), ("Northgate", "11", "136")],
         100, "VolumesK", "library_branches.html", "large_branches.csv"),
        ("trail_guide", "Cascade Regional Trails", "Day-Hike Elevation Summary",
         ("Trail", "DistanceKm", "GainM"),
         [("Mirror Lake", "8.4", "320"), ("Eagle Ridge", "14.2", "890"), ("Moss Creek", "6.1", "180"),
          ("Granite Peak", "16.5", "1140"), ("Cedar Loop", "11.0", "540")],
         500, "GainM", "trail_directory.html", "steep_trails.csv"),
    ]
    for slug, title, sub, headers, rows, thresh, col, html_name, csv_name in specs_1a:
        tid = f"g1_ma_bridge_chrome_html_csv_{slug}_0001"
        html_path = f"{DESKTOP}/{html_name}"
        csv_path = f"{DESKTOP}/{csv_name}"
        exp_csv = f"{TMP}/expected_{tid}.csv"
        html_str = _styled_html(title, sub, rows, headers)
        col_idx = headers.index(col)
        kept = sorted([r for r in rows if float(r[col_idx]) >= thresh], key=lambda x: x[0])
        csv_lines = [",".join(headers)] + [",".join(r) for r in kept]
        csv_text = "\n".join(csv_lines) + "\n"
        instr = (
            f"I opened the local web page {html_path} in Chrome. Please read the table on that page, "
            f"keep only the rows where {col} is at least {thresh}, sort the kept rows alphabetically by {headers[0]}, "
            f"and save them (including the exact header row {','.join(headers)}) as a CSV file at {csv_path}."
        )
        config = [
            _write_text_step(html_path, html_str),
            _write_text_step(exp_csv, csv_text),
            *_chrome_launch_steps([f"file://{html_path}"]),
        ]
        evaluator = {
            "func": "compare_csv",
            "result": {"type": "vm_file", "path": csv_path, "dest": csv_name},
            "expected": {"type": "vm_file", "path": exp_csv, "dest": "expected.csv"},
            "options": {"strict": False},
        }
        tasks.append(_make_row(tid, "chrome_browser_cross", "L1", instr, config, evaluator, [_exec(f"cp '{exp_csv}' '{csv_path}'")]))

    # 1B (8 L2): Chrome HTML table -> LibreOffice Calc .xlsx with derived Total/Subtotal column
    specs_1b = [
        ("bakery_sales", "Morning Crumb Bakery", "Saturday Counter Tally",
         ("Item", "Units", "UnitPrice"),
         [("Sourdough", 24, 7), ("Baguette", 35, 4), ("Focaccia", 18, 6), ("Pretzel", 40, 3)],
         "Revenue", "bakery_sales.html", "bakery_tally.xlsx"),
        ("greenhouse_pots", "Greenhouse Nursery Catalog", "Spring Planter Orders",
         ("Plant", "Quantity", "CostUSD"),
         [("Lavender", 30, 8), ("Rosemary", 25, 6), ("Basil", 50, 4), ("Sage", 20, 5)],
         "TotalCost", "nursery_orders.html", "nursery_totals.xlsx"),
        ("orchestra_tickets", "Civic Symphony Box Office", "Autumn Matinee Sections",
         ("Section", "SeatsSold", "TicketUSD"),
         [("Orchestra", 120, 65), ("Mezzanine", 85, 45), ("Balcony", 140, 28), ("Boxes", 24, 95)],
         "GrossUSD", "symphony_box.html", "symphony_revenue.xlsx"),
        ("pottery_kiln", "Clayworks Studio", "October Firing Batch",
         ("Piece", "Count", "PriceUSD"),
         [("Mug", 32, 22), ("Bowl", 18, 34), ("Vase", 12, 58), ("Plate", 26, 28)],
         "BatchValue", "clayworks_batch.html", "clayworks_value.xlsx"),
        ("bookstore_orders", "Harbor Books", "Club Preorder Summary",
         ("Title", "Copies", "UnitUSD"),
         [("Deep Reef", 15, 18), ("Sky Atlas", 22, 24), ("Old Bridges", 12, 16), ("Wind Craft", 19, 21)],
         "Subtotal", "harbor_preorders.html", "harbor_totals.xlsx"),
        ("marine_samples", "Coastal Marine Lab", "Buoy Sensor Deployments",
         ("Station", "Sensors", "UnitCost"),
         [("Reef-A", 8, 150), ("Kelp-B", 12, 125), ("Shelf-C", 6, 210), ("Cove-D", 10, 140)],
         "BudgetUSD", "marine_buoys.html", "marine_budget.xlsx"),
        ("robotics_parts", "Campus Robotics Club", "Chassis Bill of Materials",
         ("Part", "Qty", "PriceUSD"),
         [("Servo", 16, 19), ("LiDAR", 2, 185), ("Wheel", 12, 14), ("Controller", 4, 55)],
         "LineTotal", "robotics_bom.html", "robotics_cost.xlsx"),
        ("vineyard_cases", "Valley Crest Cellars", "Harvest Case Allocation",
         ("Varietal", "Cases", "CaseUSD"),
         [("Pinot", 14, 180), ("Chardonnay", 20, 145), ("Syrah", 10, 210), ("Riesling", 16, 130)],
         "TotalUSD", "cellars_cases.html", "cellars_summary.xlsx"),
    ]
    for slug, title, sub, headers, rows, total_col, html_name, xlsx_name in specs_1b:
        tid = f"g1_ma_bridge_chrome_html_xlsx_{slug}_0001"
        html_path = f"{DESKTOP}/{html_name}"
        xlsx_path = f"{DESKTOP}/{xlsx_name}"
        exp_xlsx = f"{TMP}/expected_{tid}.xlsx"
        html_rows = [(str(a), str(b), str(c)) for (a, b, c) in rows]
        html_str = _styled_html(title, sub, html_rows, headers)
        gold_rows: list[list[Any]] = [list(headers) + [total_col]]
        for a, b, c in rows:
            gold_rows.append([a, b, c, b * c])
        instr = (
            f"The local web page {html_path} is open in Chrome. Transfer its table into a new Excel workbook "
            f"at {xlsx_path} (on the first sheet, keeping the exact row order and headers {headers[0]}, {headers[1]}, {headers[2]}), "
            f"and add a fourth column named '{total_col}' whose value in each row is {headers[1]} multiplied by {headers[2]}."
        )
        config = [
            _write_text_step(html_path, html_str),
            _build_xlsx_step(exp_xlsx, {"Sheet1": gold_rows}, normalize=True),
            *_chrome_launch_steps([f"file://{html_path}"]),
        ]
        evaluator = {
            "func": "compare_table",
            "result": {"type": "vm_file", "path": xlsx_path, "dest": xlsx_name},
            "expected": {"type": "vm_file", "path": exp_xlsx, "dest": "expected.xlsx"},
            "options": {"rules": [{"type": "sheet_data", "sheet_idx0": 0, "sheet_idx1": "EI0"}]},
        }
        tasks.append(_make_row(tid, "chrome_browser_cross", "L2", instr, config, evaluator, [_exec(f"cp '{exp_xlsx}' '{xlsx_path}'")]))

    # 1C (6 L2): Chrome HTML page + existing Writer .docx -> append exact structured lines/table into .docx
    specs_1c = [
        ("weather_alerts", "Coastal Weather Bureau", "Station Wind Advisories",
         ("Station", "GustKph", "Status"),
         [("North Head", "68", "Watch"), ("Bay Point", "82", "Warning"), ("Cedar Spit", "54", "Clear")],
         "weather_page.html", "advisory_log.docx"),
        ("museum_wings", "Natural History Archive", "Gallery Renovation Dates",
         ("Gallery", "ReopenMonth", "Curator"),
         [("Fossil Hall", "May", "Dr. Patel"), ("Mineral Vault", "July", "Dr. Lin"), ("Ocean Wing", "September", "Dr. Gomez")],
         "museum_schedule.html", "gallery_plan.docx"),
        ("radio_shows", "Community Radio 90.5 FM", "Evening Broadcast Lineup",
         ("Program", "StartTime", "Host"),
         [("Jazz Roots", "19:00", "Maya Chen"), ("Folk Hour", "20:00", "Owen Bell"), ("Night Synth", "21:30", "Tariq Ali")],
         "radio_lineup.html", "broadcast_sheet.docx"),
        ("transit_lines", "Metro Rail Operations", "Weekend Maintenance Windows",
         ("Line", "ClosedWindow", "Shuttle"),
         [("Blue Line", "02:00-05:00", "Bus B1"), ("Green Line", "01:30-04:30", "Bus G4"), ("Red Line", "03:00-05:30", "Bus R2")],
         "rail_windows.html", "rail_notice.docx"),
        ("clinic_hours", "Riverside Community Clinic", "Specialty Walk-In Days",
         ("Department", "Day", "Room"),
         [("Optometry", "Tuesday", "Suite 204"), ("Dental", "Wednesday", "Suite 112"), ("Physical Therapy", "Thursday", "Suite 308")],
         "clinic_hours.html", "clinic_directory.docx"),
        ("music_recitals", "Conservatory Spring Recitals", "Chamber Hall Bookings",
         ("Ensemble", "Date", "Hall"),
         [("String Quartet", "Apr 12", "Recital A"), ("Wind Quintet", "Apr 19", "Recital B"), ("Brass Trio", "Apr 26", "Main Stage")],
         "recitals.html", "recital_program.docx"),
    ]
    for slug, title, sub, headers, rows, html_name, docx_name in specs_1c:
        tid = f"g1_ma_bridge_chrome_html_docx_{slug}_0001"
        html_path = f"{DESKTOP}/{html_name}"
        docx_path = f"{DESKTOP}/{docx_name}"
        exp_docx = f"{TMP}/expected_{tid}.docx"
        html_str = _styled_html(title, sub, rows, headers)
        init_paras = [title]
        gold_paras = [title] + [f"{r[0]} | {r[1]} | {r[2]}" for r in rows]
        instr = (
            f"I have the local webpage {html_path} open in Chrome and a draft Word document at {docx_path} open in LibreOffice Writer. "
            f"Keeping the existing title line '{title}', append one paragraph per table row from the webpage in exact top-to-bottom order, "
            f"formatted strictly as '<{headers[0]}> | <{headers[1]}> | <{headers[2]}>' (using single spaces around each pipe). Save {docx_path}."
        )
        config = [
            _write_text_step(html_path, html_str),
            _build_docx_step(docx_path, init_paras, normalize=False),
            _build_docx_step(exp_docx, gold_paras, normalize=True),
            *_chrome_launch_steps([f"file://{html_path}"]),
            *_open_lo_steps(docx_path, "--writer"),
        ]
        evaluator = {
            "func": "compare_docx_files_and_ignore_new_lines",
            "result": {"type": "vm_file", "path": docx_path, "dest": docx_name},
            "expected": {"type": "vm_file", "path": exp_docx, "dest": "expected.docx"},
            "postconfig": LO_SAVE_POSTCONFIG,
        }
        tasks.append(_make_row(
            tid, "chrome_browser_cross", "L2", instr, config, evaluator,
            [_exec(f"cp '{exp_docx}' '{docx_path}'")],
            oracle_after_postconfig=True,
        ))

    # 1D (4 L1): Read local spec file -> open exact matching local HTML pages as Chrome tabs (is_expected_tabs)
    specs_1d = [
        ("garden_tabs", "garden_pages", ["orchids.html", "ferns.html", "cacti.html", "bonsai.html"], ["orchids.html", "bonsai.html"]),
        ("planet_tabs", "sky_pages", ["mars.html", "saturn.html", "europa.html", "titan.html"], ["saturn.html", "titan.html"]),
        ("ocean_tabs", "marine_pages", ["kelp.html", "coral.html", "trench.html", "estuary.html"], ["coral.html", "kelp.html"]),
        ("music_tabs", "instrument_pages", ["cello.html", "oboe.html", "marimba.html", "harp.html"], ["cello.html", "harp.html"]),
    ]
    for slug, folder, all_pages, target_pages in specs_1d:
        tid = f"g1_ma_bridge_chrome_spec_tabs_{slug}_0001"
        base_dir = f"{DESKTOP}/{folder}"
        spec_path = f"{DESKTOP}/open_list_{slug}.txt"
        spec_txt = "Open ONLY the following local pages in Chrome (one tab each, closing other tabs):\n" + "\n".join(
            f"- {base_dir}/{p}" for p in target_pages
        ) + "\n"
        target_urls = [f"file://{base_dir}/{p}" for p in target_pages]
        mk_pages_py = "\n".join(
            f"open({f'{base_dir}/{p}'!r}, 'w').write('<html><body><h1>{p}</h1><p>Reference page.</p></body></html>')"
            for p in all_pages
        )
        config = [
            _py(f"import os\nos.makedirs({base_dir!r}, exist_ok=True)\n{mk_pages_py}"),
            _write_text_step(spec_path, spec_txt),
            *_chrome_launch_steps([f"file://{base_dir}/{all_pages[0]}"]),
        ]
        oracle = _chrome_launch_steps(target_urls)
        instr = (
            f"Check the file {spec_path} on the Desktop to see which local HTML files are requested. "
            f"Open exactly those requested pages as tabs in Google Chrome (with no extra tabs open)."
        )
        evaluator = {
            "func": "is_expected_tabs",
            "result": {"type": "open_tabs_info"},
            "expected": {"type": "rule", "rules": {"type": "url", "urls": target_urls}},
        }
        tasks.append(_make_row(tid, "chrome_browser_cross", "L1", instr, config, evaluator, oracle))

    return tasks


# ============================================================================
# BUCKET 2: calc_cross_app (16 tasks: 8 L1 + 8 L2)
# ============================================================================
def build_calc_cross_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 2A (8 L1/L2): Read instructions in memo.docx -> update open Calc .xlsx (mirrors real doc->calc handoff!)
    specs_2a = [
        ("L1", "cafe_margin", "cafe_memo.docx", "cafe_drinks.xlsx",
         [["Drink", "Revenue", "Cost"], ["Latte", 420, 140], ["Matcha", 310, 120], ["ColdBrew", 510, 130], ["Chai", 260, 90]],
         [["Drink", "Revenue", "Cost", "Profit"], ["Latte", 420, 140, 280], ["Matcha", 310, 120, 190], ["ColdBrew", 510, 130, 380], ["Chai", 260, 90, 170]],
         ["Weekly Cafe Task:", "In cafe_drinks.xlsx, add a fourth column header 'Profit' in D1.", "For rows 2 through 5, compute Profit as Revenue minus Cost (B2-C2, etc.) and save the workbook."]),
        ("L1", "fleet_fuel", "fleet_memo.docx", "fleet_trips.xlsx",
         [["Van", "Km", "RatePerKm"], ["Van-1", 120, 2], ["Van-2", 85, 2], ["Van-3", 150, 3], ["Van-4", 90, 2]],
         [["Van", "Km", "RatePerKm", "Charge"], ["Van-1", 120, 2, 240], ["Van-2", 85, 2, 170], ["Van-3", 150, 3, 450], ["Van-4", 90, 2, 180]],
         ["Fleet Accounting Instructions:", "Open fleet_trips.xlsx and add a new column 'Charge' in D1.", "Fill D2:D5 with Km * RatePerKm for each van and save."]),
        ("L1", "studio_append", "studio_note.docx", "yoga_classes.xlsx",
         [["Class", "Instructor", "Enrolled"], ["Vinyasa", "Ana", 18], ["Pilates", "Ben", 14], ["Stretch", "Cara", 11]],
         [["Class", "Instructor", "Enrolled"], ["Vinyasa", "Ana", 18], ["Pilates", "Ben", 14], ["Stretch", "Cara", 11], ["CoreFlow", "Devon", 16]],
         ["Schedule Addition:", "Please append one new row at row 5 of yoga_classes.xlsx:", "Class = CoreFlow, Instructor = Devon, Enrolled = 16. Then save the spreadsheet."]),
        ("L1", "hardware_total", "shop_note.docx", "hardware_sales.xlsx",
         [["Tool", "Q1", "Q2"], ["Wrench", 45, 52], ["Drill", 30, 38], ["Saw", 25, 29], ["Clamp", 60, 64]],
         [["Tool", "Q1", "Q2"], ["Wrench", 45, 52], ["Drill", 30, 38], ["Saw", 25, 29], ["Clamp", 60, 64], ["Total", 160, 183]],
         ["Quarter Summary Request:", "In hardware_sales.xlsx, add a summary row in row 6.", "Put 'Total' in A6, the sum of Q1 in B6, and the sum of Q2 in C6. Save the workbook."]),
        ("L2", "clinic_bonus", "clinic_memo.docx", "clinic_shifts.xlsx",
         [["Nurse", "Hours", "HourlyRate"], ["Maya", 36, 45], ["Leo", 40, 48], ["Nora", 32, 42], ["Sam", 38, 46]],
         [["Nurse", "Hours", "HourlyRate", "GrossPay"], ["Maya", 36, 45, 1620], ["Leo", 40, 48, 1920], ["Nora", 32, 42, 1344], ["Sam", 38, 46, 1748], ["Total", 146, "", 6632]],
         ["Payroll Update:", "1. In clinic_shifts.xlsx, add column D header 'GrossPay' and compute Hours * HourlyRate for rows 2-5.", "2. Add a final row 6 with 'Total' in A6, the sum of Hours in B6, leave C6 empty, and the sum of GrossPay in D6. Save the file."]),
        ("L2", "garden_discount", "garden_memo.docx", "seed_orders.xlsx",
         [["Seed", "Packs", "UnitPrice"], ["Tomato", 10, 4], ["Pepper", 8, 5], ["Basil", 15, 3], ["Mint", 12, 3]],
         [["Seed", "Packs", "UnitPrice", "NetTotal"], ["Tomato", 10, 4, 36], ["Pepper", 8, 5, 36], ["Basil", 15, 3, 40.5], ["Mint", 12, 3, 32.4]],
         ["Club Discount Calculation:", "In seed_orders.xlsx, add column D named 'NetTotal'.", "Each row gets a 10% club discount: compute Packs * UnitPrice * 0.9 for rows 2-5 and save."]),
        ("L2", "museum_filter_sheet2", "curator_memo.docx", "artifact_counts.xlsx",
         [["Wing", "Items", "Active"], ["East", 42, "Yes"], ["West", 19, "No"], ["North", 55, "Yes"], ["South", 28, "No"], ["Atrium", 31, "Yes"]],
         None,  # custom 2-sheet gold below
         ["Exhibition Filter:", "In artifact_counts.xlsx, create a second sheet named 'ActiveOnly'.", "Copy the header row and only the rows where Active is 'Yes' (preserving order) into ActiveOnly, then save."]),
        ("L2", "library_overdue", "librarian_memo.docx", "overdue_books.xlsx",
         [["Member", "DaysLate", "DailyFine"], ["Hana", 5, 0.5], ["Kofi", 12, 0.5], ["Liam", 3, 0.5], ["Zoe", 8, 0.5]],
         [["Member", "DaysLate", "DailyFine", "FineDue"], ["Hana", 5, 0.5, 2.5], ["Kofi", 12, 0.5, 6], ["Liam", 3, 0.5, 1.5], ["Zoe", 8, 0.5, 4], ["Total", 28, "", 14]],
         ["Fine Reconciliation:", "1. In overdue_books.xlsx, add column D 'FineDue' = DaysLate * DailyFine for rows 2-5.", "2. Add row 6 with 'Total' in A6, sum of DaysLate in B6, leave C6 empty, and sum of FineDue in D6. Save."]),
    ]
    for tier, slug, doc_name, xlsx_name, src_rows, gold_rows, memo_lines in specs_2a:
        tid = f"g1_ma_bridge_calc_doc_spec_{slug}_0001"
        doc_path = f"{DESKTOP}/{doc_name}"
        xlsx_path = f"{DESKTOP}/{xlsx_name}"
        exp_xlsx = f"{TMP}/expected_{tid}.xlsx"
        if gold_rows is None:
            # museum_filter_sheet2: 2 sheets
            active_rows = [src_rows[0]] + [r for r in src_rows[1:] if r[2] == "Yes"]
            gold_sheets = {"Sheet1": src_rows, "ActiveOnly": active_rows}
            rules = [
                {"type": "sheet_data", "sheet_idx0": 0, "sheet_idx1": "EI0"},
                {"type": "sheet_data", "sheet_idx0": "RNActiveOnly", "sheet_idx1": "ENActiveOnly"},
            ]
        else:
            gold_sheets = {"Sheet1": gold_rows}
            rules = [{"type": "sheet_data", "sheet_idx0": 0, "sheet_idx1": "EI0"}]
        instr = (
            f"The instructions for updating the spreadsheet {xlsx_path} are written inside {doc_path} on the Desktop. "
            f"Please read {doc_path}, apply all requested edits to {xlsx_path}, and save {xlsx_path}."
        )
        config = [
            _build_docx_step(doc_path, memo_lines, normalize=False),
            _build_xlsx_step(xlsx_path, {"Sheet1": src_rows}, normalize=True),
            _build_xlsx_step(exp_xlsx, gold_sheets, normalize=True),
            *_open_lo_steps(doc_path, "--writer"),
            *_open_lo_steps(xlsx_path, "--calc"),
        ]
        evaluator = {
            "func": "compare_table",
            "result": {"type": "vm_file", "path": xlsx_path, "dest": xlsx_name},
            "expected": {"type": "vm_file", "path": exp_xlsx, "dest": "expected.xlsx"},
            "options": {"rules": rules},
            "postconfig": LO_SAVE_POSTCONFIG,
        }
        tasks.append(_make_row(
            tid, "calc_cross_app", tier, instr, config, evaluator,
            [_exec(f"cp '{exp_xlsx}' '{xlsx_path}'")],
            oracle_after_postconfig=True,
        ))

    # 2B (4 L2): Merge CSV rows into existing XLSX workbook (append new records cleanly)
    specs_2b_merge = [
        ("warehouse_append", "jan_shipments.xlsx", "feb_shipments.csv",
         [["OrderID", "Item", "Qty"], ["ORD-101", "Bolts", 200], ["ORD-102", "Nuts", 350]],
         [["ORD-103", "Washers", 500], ["ORD-104", "Rivets", 150]]),
        ("sensor_append", "week1_temps.xlsx", "week2_temps.csv",
         [["Day", "Station", "TempC"], ["Mon", "North", 14], ["Tue", "North", 16]],
         [["Wed", "North", 15], ["Thu", "North", 18]]),
        ("donation_append", "spring_gifts.xlsx", "new_gifts.csv",
         [["Donor", "Fund", "AmountUSD"], ["A. Silva", "Books", 120], ["B. Park", "Music", 85]],
         [["C. Osei", "Books", 200], ["D. Novak", "Science", 150]]),
        ("class_append", "roster_base.xlsx", "late_adds.csv",
         [["StudentID", "Name", "Section"], ["S01", "Elena", "A"], ["S02", "Marcus", "B"]],
         [["S03", "Priya", "A"], ["S04", "Jonas", "B"]]),
    ]
    for slug, xlsx_name, csv_name, base_rows, extra_rows in specs_2b_merge:
        tid = f"g1_ma_bridge_calc_csv_merge_{slug}_0001"
        xlsx_path = f"{DESKTOP}/{xlsx_name}"
        csv_path = f"{DESKTOP}/{csv_name}"
        exp_xlsx = f"{TMP}/expected_{tid}.xlsx"
        csv_text = "\n".join([",".join(map(str, base_rows[0]))] + [",".join(map(str, r)) for r in extra_rows]) + "\n"
        gold_rows = base_rows + extra_rows
        instr = (
            f"Append all data rows (excluding the repeated header row) from {csv_path} to the bottom of "
            f"the first sheet in {xlsx_path}, preserving their exact order, and save {xlsx_path}."
        )
        config = [
            _build_xlsx_step(xlsx_path, {"Sheet1": base_rows}, normalize=True),
            _write_text_step(csv_path, csv_text),
            _build_xlsx_step(exp_xlsx, {"Sheet1": gold_rows}, normalize=True),
            *_open_lo_steps(xlsx_path, "--calc"),
        ]
        evaluator = {
            "func": "compare_table",
            "result": {"type": "vm_file", "path": xlsx_path, "dest": xlsx_name},
            "expected": {"type": "vm_file", "path": exp_xlsx, "dest": "expected.xlsx"},
            "options": {"rules": [{"type": "sheet_data", "sheet_idx0": 0, "sheet_idx1": "EI0"}]},
            "postconfig": LO_SAVE_POSTCONFIG,
        }
        tasks.append(_make_row(
            tid, "calc_cross_app", "L2", instr, config, evaluator,
            [_exec(f"cp '{exp_xlsx}' '{xlsx_path}'")],
            oracle_after_postconfig=True,
        ))

    # 2C (4 L1): Filtered XLSX rows -> Writer .docx table (compare_docx_tables)
    specs_2c = [
        ("top_trails_docx", "park_trails.xlsx", "easy_trails.docx",
         [["Trail", "Difficulty", "Miles"], ["Meadow Loop", "Easy", 2.5], ["Ridge Climb", "Hard", 8.0], ["Pine Walk", "Easy", 3.1], ["Summit", "Hard", 11.2]],
         "Difficulty", "Easy"),
        ("active_clubs_docx", "campus_clubs.xlsx", "active_clubs.docx",
         [["Club", "Status", "Members"], ["Chess", "Active", 28], ["Fencing", "Paused", 9], ["Robotics", "Active", 42], ["Rowing", "Active", 31]],
         "Status", "Active"),
        ("in_stock_docx", "pottery_stock.xlsx", "available_items.docx",
         [["Item", "Stock", "Price"], ["Teapot", "InStock", 48], ["Pitcher", "Out", 36], ["Cup", "InStock", 16], ["Tray", "InStock", 29]],
         "Stock", "InStock"),
        ("open_labs_docx", "lab_schedule.xlsx", "open_labs.docx",
         [["Lab", "State", "Seats"], ["Physics 101", "Open", 24], ["Chem 202", "Closed", 18], ["Bio 110", "Open", 30], ["Geo 105", "Open", 20]],
         "State", "Open"),
    ]
    for slug, xlsx_name, docx_name, rows, col_name, target_val in specs_2c:
        tid = f"g1_ma_bridge_calc_to_docx_tbl_{slug}_0001"
        xlsx_path = f"{DESKTOP}/{xlsx_name}"
        docx_path = f"{DESKTOP}/{docx_name}"
        exp_docx = f"{TMP}/expected_{tid}.docx"
        cidx = rows[0].index(col_name)
        kept = [rows[0]] + [r for r in rows[1:] if str(r[cidx]) == target_val]
        instr = (
            f"Open {xlsx_path} and copy the header row plus only the rows where {col_name} equals '{target_val}' "
            f"(in their original order) into a single table inside a new Word document saved at {docx_path}."
        )
        config = [
            _build_xlsx_step(xlsx_path, {"Sheet1": rows}, normalize=True),
            _build_docx_step(exp_docx, [], table_rows=kept, normalize=True),
            *_open_lo_steps(xlsx_path, "--calc"),
        ]
        evaluator = {
            "func": "compare_docx_tables",
            "result": {"type": "vm_file", "path": docx_path, "dest": docx_name},
            "expected": {"type": "vm_file", "path": exp_docx, "dest": "expected.docx"},
        }
        tasks.append(_make_row(tid, "calc_cross_app", "L1", instr, config, evaluator, [_exec(f"cp '{exp_docx}' '{docx_path}'")]))

    return tasks


# ============================================================================
# BUCKET 3: writer_doc_cross (14 tasks: 8 L1 + 6 L2)
# ============================================================================
def build_writer_cross_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 3A (6 L1): Merge numbered .txt files in a project folder into a single Writer .docx
    specs_3a = [
        ("field_notes", "field_notes_dir", "combined_field_notes.docx",
         [("01_site.txt", "Site: Redwood Valley Plot 4"), ("02_soil.txt", "Soil pH measured at 6.4 with high organic content."), ("03_canopy.txt", "Canopy cover estimated at 78 percent across transect.")]),
        ("workshop_guide", "workshop_parts", "woodshop_manual.docx",
         [("01_safety.txt", "Wear eye and ear protection whenever operating saws."), ("02_setup.txt", "Verify blade alignment and dust collection before cutting."), ("03_cleanup.txt", "Sweep benches and return clamps to the wall rack.")]),
        ("concert_notes", "program_parts", "evening_program.docx",
         [("01_overture.txt", "Opening: Hebrides Overture in B minor."), ("02_concerto.txt", "Soloist: Violin Concerto in E minor."), ("03_encore.txt", "Encore: String Serenade second movement.")]),
        ("recipe_book", "recipe_drafts", "autumn_menu.docx",
         [("01_soup.txt", "Roasted Squash Soup with toasted pumpkin seeds."), ("02_main.txt", "Herb-Crusted Trout with wild rice pilaf."), ("03_dessert.txt", "Poached Pear Tart with vanilla bean cream.")]),
        ("sprint_log", "sprint_notes", "release_summary.docx",
         [("01_goals.txt", "Sprint 14 focused on search latency and mobile layout."), ("02_shipped.txt", "Shipped prefix index caching and dark mode toggle."), ("03_next.txt", "Next sprint will address batch export pagination.")]),
        ("museum_tour", "tour_stops", "audio_guide.docx",
         [("01_foyer.txt", "Stop 1: The bronze compass rose inlaid in the foyer floor."), ("02_hall.txt", "Stop 2: Nineteenth-century maritime chronometers."), ("03_deck.txt", "Stop 3: Restored wooden astrolabes from Lisbon.")]),
    ]
    for slug, folder, docx_name, files in specs_3a:
        tid = f"g1_ma_bridge_writer_merge_txt_{slug}_0001"
        src_dir = f"{DESKTOP}/{folder}"
        docx_path = f"{DESKTOP}/{docx_name}"
        exp_docx = f"{TMP}/expected_{tid}.docx"
        write_py = "\n".join(
            f"open({f'{src_dir}/{fn}'!r}, 'w', encoding='utf-8').write({txt + chr(10)!r})"
            for fn, txt in files
        )
        gold_paras = [txt for _, txt in files]
        instr = (
            f"Merge the text contents of all .txt files inside {src_dir} in alphabetical filename order "
            f"(one paragraph per file, preserving exact text without adding filenames) into a single LibreOffice Writer "
            f"document saved at {docx_path}."
        )
        config = [
            _py(f"import os\nos.makedirs({src_dir!r}, exist_ok=True)\n{write_py}"),
            _build_docx_step(exp_docx, gold_paras, normalize=True),
        ]
        evaluator = {
            "func": "compare_docx_files_and_ignore_new_lines",
            "result": {"type": "vm_file", "path": docx_path, "dest": docx_name},
            "expected": {"type": "vm_file", "path": exp_docx, "dest": "expected.docx"},
        }
        tasks.append(_make_row(tid, "writer_doc_cross", "L1", instr, config, evaluator, [_exec(f"cp '{exp_docx}' '{docx_path}'")]))

    # 3B (4 L2): Read submission checklist in guide.docx -> zip exact matching files (compare_archive)
    specs_3b = [
        ("lab_pack", "lab_guide.docx", "lab_files", "lab_submission.zip",
         {"report.txt": "Lab 4 results\n", "notes.txt": "Calibration ok\n", "draft.tmp": "ignore\n", "scratch.bak": "ignore\n"},
         ["report.txt", "notes.txt"], ".txt"),
        ("essay_pack", "submission_rules.docx", "essay_folder", "essay_bundle.zip",
         {"part1.md": "# Intro\n", "part2.md": "# Body\n", "old.log": "debug\n", "cache.tmp": "temp\n"},
         ["part1.md", "part2.md"], ".md"),
        ("data_pack", "archive_spec.docx", "sensor_logs", "clean_csvs.zip",
         {"north.csv": "t,v\n1,20\n", "south.csv": "t,v\n1,22\n", "raw.bak": "old\n", "debug.txt": "skip\n"},
         ["north.csv", "south.csv"], ".csv"),
        ("code_pack", "release_checklist.docx", "pkg_src", "python_only.zip",
         {"main.py": "print('ok')\n", "helper.py": "x = 1\n", "notes.tmp": "scratch\n", "run.log": "log\n"},
         ["main.py", "helper.py"], ".py"),
    ]
    for slug, guide_name, folder, zip_name, file_map, keep_files, ext in specs_3b:
        tid = f"g1_ma_bridge_writer_doc_zip_{slug}_0001"
        guide_path = f"{DESKTOP}/{guide_name}"
        src_dir = f"{DESKTOP}/{folder}"
        zip_path = f"{DESKTOP}/{zip_name}"
        exp_zip = f"{TMP}/expected_{tid}.zip"
        guide_paras = [
            f"Packaging Checklist for {folder}:",
            f"Create a zip archive at {zip_path} containing ONLY the {ext} files from {src_dir}.",
            "Store bare filenames inside the zip (no parent directory prefix) and exclude all other files.",
        ]
        setup_files = _py(f"""
            import os, zipfile
            d = {src_dir!r}
            os.makedirs(d, exist_ok=True)
            for fn, content in {file_map!r}.items():
                with open(os.path.join(d, fn), 'w', encoding='utf-8') as f:
                    f.write(content)
            with zipfile.ZipFile({exp_zip!r}, 'w') as zf:
                for fn in {keep_files!r}:
                    zf.write(os.path.join(d, fn), arcname=fn)
        """)
        instr = (
            f"Read the packaging instructions in {guide_path} on the Desktop and create the exact requested "
            f"zip archive from {src_dir}."
        )
        config = [
            _build_docx_step(guide_path, guide_paras, normalize=False),
            setup_files,
            *_open_lo_steps(guide_path, "--writer"),
        ]
        evaluator = {
            "func": "compare_archive",
            "result": {"type": "vm_file", "path": zip_path, "dest": zip_name},
            "expected": {"type": "vm_file", "path": exp_zip, "dest": "expected.zip"},
            "options": {"file_type": "text"},
        }
        tasks.append(_make_row(tid, "writer_doc_cross", "L2", instr, config, evaluator, [_exec(f"cp '{exp_zip}' '{zip_path}'")]))

    # 3C (4 L1/L2): JSON records -> filtered structured Writer .docx (compare_docx_files_and_ignore_new_lines)
    specs_3c = [
        ("L1", "speakers_json", "speakers.json", "keynote_list.docx",
         [{"name": "Dr. Okafor", "track": "AI", "room": "Hall A"}, {"name": "Prof. Weber", "track": "Bio", "room": "Hall B"},
          {"name": "Dr. Saito", "track": "AI", "room": "Hall C"}, {"name": "Dr. Costa", "track": "Geo", "room": "Hall D"}],
         "track", "AI", "name", "room"),
        ("L1", "instruments_json", "lab_gear.json", "calibrated_gear.docx",
         [{"item": "Spectrometer", "status": "Ready", "bench": "B1"}, {"item": "Centrifuge", "status": "Repair", "bench": "B2"},
          {"item": "Oscilloscope", "status": "Ready", "bench": "B4"}, {"item": "Scale", "status": "Ready", "bench": "B5"}],
         "status", "Ready", "item", "bench"),
        ("L2", "orders_json", "bakery_orders.json", "rush_orders.docx",
         [{"client": "Cafe Sol", "priority": "Rush", "total": "$145"}, {"client": "Hotel Bay", "priority": "Normal", "total": "$210"},
          {"client": "Bistro Oak", "priority": "Rush", "total": "$98"}, {"client": "Deli Park", "priority": "Rush", "total": "$175"}],
         "priority", "Rush", "client", "total"),
        ("L2", "fleet_json", "inspections.json", "passed_vans.docx",
         [{"vehicle": "Van-04", "result": "Pass", "mileage": "41200"}, {"vehicle": "Van-09", "result": "Fail", "mileage": "68500"},
          {"vehicle": "Van-12", "result": "Pass", "mileage": "29800"}, {"vehicle": "Van-15", "result": "Pass", "mileage": "52400"}],
         "result", "Pass", "vehicle", "mileage"),
    ]
    for tier, slug, json_name, docx_name, records, fkey, fval, k1, k2 in specs_3c:
        tid = f"g1_ma_bridge_writer_json_docx_{slug}_0001"
        json_path = f"{DESKTOP}/{json_name}"
        docx_path = f"{DESKTOP}/{docx_name}"
        exp_docx = f"{TMP}/expected_{tid}.docx"
        kept = [r for r in records if r[fkey] == fval]
        gold_paras = [f"{r[k1]}: {r[k2]}" for r in kept]
        instr = (
            f"Read the JSON array in {json_path}, filter to entries where '{fkey}' is '{fval}' (preserving order), "
            f"and write each matching entry as a separate paragraph formatted exactly as '<{k1}>: <{k2}>' "
            f"into a Word document saved at {docx_path}."
        )
        config = [
            _write_text_step(json_path, json.dumps(records, indent=2) + "\n"),
            _build_docx_step(exp_docx, gold_paras, normalize=True),
        ]
        evaluator = {
            "func": "compare_docx_files_and_ignore_new_lines",
            "result": {"type": "vm_file", "path": docx_path, "dest": docx_name},
            "expected": {"type": "vm_file", "path": exp_docx, "dest": "expected.docx"},
        }
        tasks.append(_make_row(tid, "writer_doc_cross", tier, instr, config, evaluator, [_exec(f"cp '{exp_docx}' '{docx_path}'")]))

    return tasks


# ============================================================================
# BUCKET 4: thunderbird_cross (12 tasks: 6 L1 + 6 L2)
# ============================================================================
def _tb_setup_steps(folder_name: str, emails: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Download pinned OSWorld Thunderbird profile, inject synthetic local mbox folder, and launch TB."""
    mbox_chunks = []
    for em in emails:
        mbox_chunks.append(
            f"From {em['from']} {em['mbox_date']}\n"
            f"From: {em['from']}\n"
            f"To: user@example.com\n"
            f"Subject: {em['subject']}\n"
            f"Date: {em['rfc_date']}\n"
            f"MIME-Version: 1.0\n"
            f"Content-Type: text/plain; charset=UTF-8\n\n"
            f"{em['body']}\n\n"
        )
    mbox_text = "".join(mbox_chunks)
    mbox_path = f"{TB_PROFILE_DIR}/Mail/Local Folders/{folder_name}"
    msf_path = f"{mbox_path}.msf"
    return [
        {
            "type": "download",
            "parameters": {"files": [{"url": TB_PROFILE_URL, "path": "/home/user/thunderbird-profile.tar.gz"}]},
        },
        {
            "type": "execute",
            "parameters": {
                "command": ["tar", "-xzf", "/home/user/thunderbird-profile.tar.gz", "-C", "/home/user/"],
            },
        },
        _py(f"""
            import os
            p = {mbox_path!r}
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, 'w', encoding='utf-8') as f:
                f.write({mbox_text!r})
            msf = {msf_path!r}
            if os.path.exists(msf):
                os.remove(msf)
        """),
        {"type": "launch", "parameters": {"command": ["thunderbird", "-profile", TB_PROFILE_DIR]}},
        {"type": "sleep", "parameters": {"seconds": 4}},
    ]


def build_thunderbird_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 4A (6 L2): Read invoice/booking email in Thunderbird Local Folder -> append exact row to Calc .xlsx
    specs_4a = [
        ("vendor_coffee", "Vendors", "roastery_ledger.xlsx",
         [["Date", "Supplier", "OrderID", "AmountUSD"], ["2025-01-10", "Peak Beans", "PB-401", 320], ["2025-02-10", "Peak Beans", "PB-402", 345]],
         ["2025-03-10", "Peak Beans", "PB-403", 390],
         "March Coffee Bean Invoice PB-403",
         "Hello,\nHere is your March shipment summary:\nDate: 2025-03-10\nSupplier: Peak Beans\nOrderID: PB-403\nAmountUSD: 390\nThank you!"),
        ("studio_booking", "Bookings", "studio_log.xlsx",
         [["Date", "Client", "Room", "FeeUSD"], ["2025-04-02", "Trio Nova", "Room A", 180], ["2025-04-09", "Jazz Lab", "Room B", 220]],
         ["2025-04-16", "Coral Strings", "Room A", 260],
         "Confirmed Booking - Coral Strings",
         "Booking confirmed for next week:\nDate: 2025-04-16\nClient: Coral Strings\nRoom: Room A\nFeeUSD: 260"),
        ("lab_supply", "Supplies", "lab_expenses.xlsx",
         [["Date", "Vendor", "Code", "CostUSD"], ["2025-05-01", "GlassCo", "GL-11", 140], ["2025-05-08", "ChemBox", "CB-22", 275]],
         ["2025-05-15", "OptiLab", "OL-33", 410],
         "Order Receipt OL-33",
         "Your order has shipped:\nDate: 2025-05-15\nVendor: OptiLab\nCode: OL-33\nCostUSD: 410"),
        ("bike_repair", "Workshop", "repair_tracker.xlsx",
         [["Date", "Customer", "Service", "PriceUSD"], ["2025-06-03", "R. Diaz", "TuneUp", 75], ["2025-06-05", "S. Ito", "Brakes", 55]],
         ["2025-06-09", "M. Grant", "WheelTrue", 95],
         "Completed Repair - M. Grant",
         "Please log this completed ticket:\nDate: 2025-06-09\nCustomer: M. Grant\nService: WheelTrue\nPriceUSD: 95"),
        ("catering_order", "Catering", "catering_sheet.xlsx",
         [["Date", "Group", "Guests", "TotalUSD"], ["2025-07-04", "Design Team", 25, 450], ["2025-07-11", "Book Club", 18, 320]],
         ["2025-07-18", "Civic Choir", 30, 540],
         "Invoice - Civic Choir Event",
         "Event catering details:\nDate: 2025-07-18\nGroup: Civic Choir\nGuests: 30\nTotalUSD: 540"),
        ("greenhouse_bill", "Utilities", "utility_log.xlsx",
         [["Month", "Service", "Account", "BillUSD"], ["2025-01", "Water", "WT-88", 112], ["2025-02", "Water", "WT-88", 118]],
         ["2025-03", "Water", "WT-88", 126],
         "March Water Statement WT-88",
         "Monthly statement ready:\nMonth: 2025-03\nService: Water\nAccount: WT-88\nBillUSD: 126"),
    ]
    for slug, folder, xlsx_name, base_rows, new_row, subj, body in specs_4a:
        tid = f"g1_ma_bridge_tb_to_calc_{slug}_0001"
        xlsx_path = f"{DESKTOP}/{xlsx_name}"
        exp_xlsx = f"{TMP}/expected_{tid}.xlsx"
        emails = [
            {"from": "notices@partner.example", "mbox_date": "Mon Jan 10 09:00:00 2025", "rfc_date": "Mon, 10 Jan 2025 09:00:00 +0000",
             "subject": "Welcome to Local Folder", "body": "Earlier archived records are already entered in the ledger."},
            {"from": "billing@partner.example", "mbox_date": "Thu Mar 10 10:30:00 2025", "rfc_date": "Thu, 10 Mar 2025 10:30:00 +0000",
             "subject": subj, "body": body},
        ]
        gold_rows = base_rows + [new_row]
        instr = (
            f"Check the latest email in the '{folder}' local folder in Thunderbird (subject: '{subj}'). "
            f"Extract the four fields ({', '.join(base_rows[0])}) and append them as a new row at the bottom of "
            f"{xlsx_path} (preserving numeric values for numbers). Save {xlsx_path}."
        )
        config = [
            *_tb_setup_steps(folder, emails),
            _build_xlsx_step(xlsx_path, {"Sheet1": base_rows}, normalize=True),
            _build_xlsx_step(exp_xlsx, {"Sheet1": gold_rows}, normalize=True),
            *_open_lo_steps(xlsx_path, "--calc"),
        ]
        evaluator = {
            "func": "compare_table",
            "result": {"type": "vm_file", "path": xlsx_path, "dest": xlsx_name},
            "expected": {"type": "vm_file", "path": exp_xlsx, "dest": "expected.xlsx"},
            "options": {"rules": [{"type": "sheet_data", "sheet_idx0": 0, "sheet_idx1": "EI0"}]},
            "postconfig": LO_SAVE_POSTCONFIG,
        }
        tasks.append(_make_row(
            tid, "thunderbird_cross", "L2", instr, config, evaluator,
            [_exec(f"cp '{exp_xlsx}' '{xlsx_path}'")],
            oracle_after_postconfig=True,
        ))

    # 4B (4 L1): Read 3 synthetic emails in Thunderbird Local Folder -> extract exact sorted lines to .txt
    specs_4b = [
        ("events_codes", "Events", "event_codes.txt",
         [("Spring Expo", "2025-04-05", "EXP-104"), ("River Clean", "2025-04-12", "RIV-209"), ("Star Night", "2025-04-19", "STR-315")]),
        ("parcel_tracking", "Parcels", "tracking_ids.txt",
         [("Microscope Lens", "2025-05-02", "TRK-8821"), ("Tripod Mount", "2025-05-04", "TRK-8845"), ("Filter Kit", "2025-05-06", "TRK-8890")]),
        ("workshop_rooms", "Workshops", "room_list.txt",
         [("Pottery 101", "2025-06-10", "RM-102"), ("Weaving Lab", "2025-06-11", "RM-205"), ("Printmaking", "2025-06-12", "RM-301")]),
        ("permit_nums", "Permits", "permit_summary.txt",
         [("North Trail", "2025-07-01", "PRM-501"), ("Lake Camp", "2025-07-03", "PRM-509"), ("West Peak", "2025-07-05", "PRM-518")]),
    ]
    for slug, folder, out_name, items in specs_4b:
        tid = f"g1_ma_bridge_tb_extract_txt_{slug}_0001"
        out_path = f"{DESKTOP}/{out_name}"
        exp_txt = f"{TMP}/expected_{tid}.txt"
        emails = [
            {"from": "coordinator@club.example", "mbox_date": f"Mon May 0{i+1} 09:00:00 2025",
             "rfc_date": f"Mon, 0{i+1} May 2025 09:00:00 +0000",
             "subject": name, "body": f"Title: {name}\nDate: {dt}\nCode: {code}\n"}
            for i, (name, dt, code) in enumerate(items)
        ]
        gold_txt = "\n".join(f"{dt} | {name} | {code}" for name, dt, code in items) + "\n"
        instr = (
            f"Inspect all three emails in the '{folder}' local folder in Thunderbird. "
            f"Extract each email's Date, Title, and Code into {out_path}, sorted from earliest to latest Date, "
            f"with one line per email formatted strictly as '<Date> | <Title> | <Code>'."
        )
        config = [
            *_tb_setup_steps(folder, emails),
            _write_text_step(exp_txt, gold_txt),
        ]
        evaluator = {
            "func": "compare_text_file",
            "result": {"type": "vm_file", "path": out_path, "dest": out_name},
            "expected": {"type": "vm_file", "path": exp_txt, "dest": "expected.txt"},
        }
        tasks.append(_make_row(tid, "thunderbird_cross", "L1", instr, config, evaluator, [_exec(f"cp '{exp_txt}' '{out_path}'")]))

    # 4C (2 L1): Open local HTML link found in Thunderbird email inside Chrome (is_expected_tabs)
    specs_4c = [
        ("notice_link", "Notices", "annual_report_2025.html", "Annual Report Preview"),
        ("schedule_link", "Schedules", "autumn_timetable.html", "Autumn Timetable Ready"),
    ]
    for slug, folder, html_name, subj in specs_4c:
        tid = f"g1_ma_bridge_tb_to_chrome_{slug}_0001"
        html_path = f"{DESKTOP}/{html_name}"
        url = f"file://{html_path}"
        emails = [
            {"from": "admin@org.example", "mbox_date": "Tue Aug 12 11:00:00 2025", "rfc_date": "Tue, 12 Aug 2025 11:00:00 +0000",
             "subject": subj, "body": f"Please review the staged page in Google Chrome:\n{url}\n"}
        ]
        instr = (
            f"Check the email titled '{subj}' inside Thunderbird's '{folder}' local folder, "
            f"find the local file:// link inside it, and open ONLY that URL in Google Chrome."
        )
        config = [
            _write_text_step(html_path, f"<html><body><h1>{subj}</h1><p>Verified target page.</p></body></html>"),
            *_tb_setup_steps(folder, emails),
        ]
        evaluator = {
            "func": "is_expected_tabs",
            "result": {"type": "open_tabs_info"},
            "expected": {"type": "rule", "rules": {"type": "url", "urls": [url]}},
        }
        tasks.append(_make_row(tid, "thunderbird_cross", "L1", instr, config, evaluator, _chrome_launch_steps([url])))

    return tasks


# ============================================================================
# BUCKET 5: image_impress_cross (12 tasks: 6 L1 + 6 L2)
# ============================================================================
def build_image_impress_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 5A (6 L1/L2): Extract Impress .pptx slide text OR speaker notes -> Writer .docx / .txt
    specs_5a = [
        ("L1", "solar_notes", "solar_deck.pptx", "solar_notes.docx", "notes", [
            {"title": "Solar Microgrid Overview", "bullets": ["24 kW rooftop array"], "notes": "Emphasize reliability during winter storms."},
            {"title": "Battery Storage", "bullets": ["Lithium iron phosphate bank"], "notes": "Mention the ten year cycle warranty."},
            {"title": "Next Milestones", "bullets": ["Grid interconnection in May"], "notes": "Confirm final inspection date with utility."},
        ]),
        ("L1", "marine_notes", "reef_survey.pptx", "reef_notes.docx", "notes", [
            {"title": "Survey Transects", "bullets": ["Four coastal sites"], "notes": "Note visibility was twelve meters at Reef A."},
            {"title": "Species Richness", "bullets": ["38 fish species logged"], "notes": "Highlight juvenile parrotfish recovery."},
            {"title": "Water Quality", "bullets": ["Stable pH 8.1"], "notes": "Share salinity chart in the appendix."},
        ]),
        ("L1", "bakery_notes", "bakery_pitch.pptx", "bakery_notes.txt", "notes", [
            {"title": "Local Grain Sourcing", "bullets": ["Regional stone-milled flour"], "notes": "Introduce our partner mill in Oregon."},
            {"title": "Wholesale Growth", "bullets": ["Twelve cafe accounts"], "notes": "Mention morning delivery window before six AM."},
            {"title": "Oven Expansion", "bullets": ["Second deck oven in fall"], "notes": "Review electrical panel upgrade quote."},
        ]),
        ("L2", "garden_text", "garden_tour.pptx", "garden_outline.docx", "text", [
            {"title": "Orchid Pavilion", "bullets": ["Tropical epiphytes", "Mist irrigation every hour"], "notes": ""},
            {"title": "Desert House", "bullets": ["Agave collection", "South-facing glass roof"], "notes": ""},
            {"title": "Seed Vault", "bullets": ["Native alpine grasses", "Cold storage at four degrees"], "notes": ""},
        ]),
        ("L2", "robotics_text", "rover_review.pptx", "rover_outline.docx", "text", [
            {"title": "Mobility Subsystem", "bullets": ["Six-wheel rocker bogie", "Brushless hub motors"], "notes": ""},
            {"title": "Perception Stack", "bullets": ["Stereo depth camera", "Onboard obstacle grid"], "notes": ""},
            {"title": "Power Budget", "bullets": ["48V lithium pack", "Nominal draw 95 watts"], "notes": ""},
        ]),
        ("L2", "museum_text", "exhibit_brief.pptx", "exhibit_text.txt", "text", [
            {"title": "Maritime Clocks", "bullets": ["Longitude trials", "Brass gimbal mounts"], "notes": ""},
            {"title": "Star Charts", "bullets": ["Copperplate engravings", "Southern sky catalog"], "notes": ""},
            {"title": "Visitor Workshop", "bullets": ["Build a paper sextant", "Daily sessions at two PM"], "notes": ""},
        ]),
    ]
    for tier, slug, pptx_name, out_name, mode, slides in specs_5a:
        tid = f"g1_ma_bridge_impress_to_doc_{slug}_0001"
        pptx_path = f"{DESKTOP}/{pptx_name}"
        out_path = f"{DESKTOP}/{out_name}"
        is_docx = out_name.endswith(".docx")
        exp_path = f"{TMP}/expected_{tid}.{'docx' if is_docx else 'txt'}"
        if mode == "notes":
            gold_lines = [s["notes"] for s in slides]
            what = "the speaker notes from each slide (in slide order, one paragraph/line per slide, skipping slide body text)"
        else:
            gold_lines = []
            for s in slides:
                gold_lines.append(s["title"])
                gold_lines.extend(s["bullets"])
            what = "every slide's title followed by its bullet points (in slide order, one line/paragraph per item)"

        instr = (
            f"Extract {what} from the LibreOffice Impress presentation at {pptx_path} "
            f"and save the result cleanly to {out_path}."
        )
        config = [
            _build_pptx_step(pptx_path, slides),
            _build_docx_step(exp_path, gold_lines, normalize=True) if is_docx else _write_text_step(exp_path, "\n".join(gold_lines) + "\n"),
            *_open_lo_steps(pptx_path, "--impress"),
        ]
        evaluator = {
            "func": "compare_docx_files_and_ignore_new_lines" if is_docx else "compare_text_file",
            "result": {"type": "vm_file", "path": out_path, "dest": out_name},
            "expected": {"type": "vm_file", "path": exp_path, "dest": f"expected.{'docx' if is_docx else 'txt'}"},
        }
        tasks.append(_make_row(tid, "image_impress_cross", tier, instr, config, evaluator, [_exec(f"cp '{exp_path}' '{out_path}'")]))

    # 5B (6 L1/L2): Read spec file -> transform synthetic PNG (resize / crop / convert) to exact output size
    specs_5b = [
        ("L1", "banner_resize", "banner_spec.txt", "raw_banner.png", "web_banner.png", (640, 320), (320, 160), (45, 110, 180)),
        ("L1", "thumb_square", "thumb_spec.txt", "poster_art.png", "poster_thumb.png", (500, 400), (200, 200), (190, 80, 60)),
        ("L1", "icon_scale", "icon_spec.txt", "badge_large.png", "badge_128.png", (512, 512), (128, 128), (60, 150, 95)),
        ("L2", "card_docx_spec", "card_brief.docx", "exhibit_photo.png", "exhibit_card.png", (800, 600), (400, 300), (130, 85, 165)),
        ("L2", "cover_docx_spec", "cover_brief.docx", "book_art.png", "book_cover_sm.png", (600, 900), (300, 450), (210, 145, 45)),
        ("L2", "avatar_docx_spec", "avatar_brief.docx", "portrait_raw.png", "avatar_256.png", (640, 480), (256, 256), (50, 145, 155)),
    ]
    for tier, slug, spec_name, src_img, dst_img, (sw, sh), (dw, dh), rgb in specs_5b:
        tid = f"g1_ma_bridge_img_spec_resize_{slug}_0001"
        spec_path = f"{DESKTOP}/{spec_name}"
        src_path = f"{DESKTOP}/{src_img}"
        dst_path = f"{DESKTOP}/{dst_img}"
        exp_path = f"{TMP}/expected_{tid}.png"
        spec_lines = [
            f"Image Export Specification:",
            f"Source image: {src_path}",
            f"Output path: {dst_path}",
            f"Required exact dimensions: width = {dw} pixels, height = {dh} pixels.",
        ]
        img_py = _py(f"""
            from PIL import Image, ImageDraw
            img = Image.new('RGB', ({sw}, {sh}), {rgb!r})
            draw = ImageDraw.Draw(img)
            draw.rectangle([20, 20, {sw-20}, {sh-20}], outline=(255, 255, 255), width=6)
            draw.ellipse([{sw//4}, {sh//4}, {3*sw//4}, {3*sh//4}], fill=(240, 240, 220))
            img.save({src_path!r})
            img.resize(({dw}, {dh})).save({exp_path!r})
        """)
        config = [
            img_py,
            _build_docx_step(spec_path, spec_lines, normalize=False) if spec_name.endswith(".docx") else _write_text_step(spec_path, "\n".join(spec_lines) + "\n"),
        ]
        if spec_name.endswith(".docx"):
            config.extend(_open_lo_steps(spec_path, "--writer"))
        instr = (
            f"Read the image export instructions in {spec_path} on the Desktop, then resize {src_path} "
            f"(using GIMP or a command-line/Python tool) to the exact specified pixel dimensions and save it to {dst_path}."
        )
        evaluator = {
            "func": "check_image_size",
            "result": {"type": "vm_file", "path": dst_path, "dest": dst_img},
            "expected": {"type": "rule", "rules": {"width": dw, "height": dh}},
        }
        tasks.append(_make_row(tid, "image_impress_cross", tier, instr, config, evaluator, [_exec(f"cp '{exp_path}' '{dst_path}'")]))

    return tasks


def generate_all() -> list[dict[str, Any]]:
    tasks = [
        *build_chrome_tasks(),
        *build_calc_cross_tasks(),
        *build_writer_cross_tasks(),
        *build_thunderbird_tasks(),
        *build_image_impress_tasks(),
    ]
    # Assert unique task IDs
    ids = [t["task_id"] for t in tasks]
    assert len(ids) == len(set(ids)), "Duplicate task_id in bridge generator!"
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate G1 Multi-App Distribution Bridge JSONL")
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--out-summary", type=Path, required=True)
    parser.add_argument("--eval-meta", type=Path, default=None, help="Optional eval_ma_meta.json for zero-overlap audit")
    args = parser.parse_args()

    tasks = generate_all()
    if args.eval_meta and args.eval_meta.is_file():
        ev = json.loads(args.eval_meta.read_text(encoding="utf-8"))
        ev_ids = {r["task_id"] for r in ev}
        ev_insts = {r["instruction"].strip().lower() for r in ev}
        for t in tasks:
            assert t["task_id"] not in ev_ids, f"Eval ID overlap: {t['task_id']}"
            assert t["instruction"].strip().lower() not in ev_insts, f"Eval instruction overlap: {t['task_id']}"

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for t in tasks:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")

    by_bucket: dict[str, int] = {}
    by_tier: dict[str, int] = {}
    by_func: dict[str, int] = {}
    for t in tasks:
        oth = t["metadata"]["others"]
        by_bucket[oth["bridge_bucket"]] = by_bucket.get(oth["bridge_bucket"], 0) + 1
        by_tier[oth["bridge_tier"]] = by_tier.get(oth["bridge_tier"], 0) + 1
        fn = str(t["metadata"]["evaluator"]["func"])
        by_func[fn] = by_func.get(fn, 0) + 1

    content_sha = hashlib.sha256(args.out_jsonl.read_bytes()).hexdigest()
    summary = {
        "n_tasks": len(tasks),
        "jsonl_sha256": content_sha,
        "by_bucket": by_bucket,
        "by_tier": by_tier,
        "by_eval_func": by_func,
        "zero_overlap_checked": bool(args.eval_meta and args.eval_meta.is_file()),
    }
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
