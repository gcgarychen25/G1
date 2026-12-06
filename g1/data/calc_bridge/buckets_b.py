"""Buckets 5-8 (48 tasks) for the G1 Stage 5 LibreOffice Calc bridge suite.

Buckets:
5. number_format_and_merge (12 tasks):
   - 8 scoped-range number formatting tasks via compare_table_numfmt_tolerant
     (0.00, 0.000, 0.0%, 0.00%, #,##0, "$"#,##0.00, "$"#,##0, 0.0,,"M")
   - 4 title-banner cell merge & bold header styling tasks (merge + font_bold + check_cell)
6. validation_and_conditional_highlight (12 tasks):
   - 6 Data -> Validity -> List dropdown tasks (data_validation rule)
   - 6 cell/row background highlight tasks (weekend Sat/Sun, threshold breach, 2-color band)
7. freeze_hide_and_sheets (12 tasks):
   - 5 freeze-pane tasks via check_xlsx_freeze_pane (A2, A3 banner+header, B2 row+col)
   - 4 hide-rows tasks via row_props hidden
   - 3 multi-sheet rename/copy/consolidate tasks
8. charts_and_exports (12 tasks):
   - 6 BarChart & LineChart tasks via compare_calc_chart_type (including compound calc+chart)
   - 3 CSV export tasks via compare_csv
   - 3 Fit-to-1-Page PDF export tasks via check_pdf_pages + compare_pdfs (wide 11x46 tables)
"""
from __future__ import annotations

import textwrap
from typing import Any

from g1.data.calc_bridge.builders import (
    DESKTOP,
    HOME,
    LO_NORMALIZE_TAIL,
    TMP,
    eval_compare_csv,
    eval_compare_table,
    eval_pdf_pages_and_compare,
    make_calc_row,
)

RULE_SHEET0 = [{"type": "sheet_data", "sheet_idx0": 0, "sheet_idx1": "EI0"}]


# ============================================================================
# BUCKET 5: number_format_and_merge (12 tasks)
# ============================================================================
def build_bucket5_numfmt_merge() -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    tasks: list[dict[str, Any]] = []
    hooks: dict[str, dict[str, str]] = {}

    # 5A (8 tasks): Scoped-range number_format (always paired with an untouched int column so whole-sheet format fails!)
    nf_specs = [
        ("sensor_drift_two_dec", "L1", "air_quality_sensors.xlsx", "open_in_calc", "A1", "Sensors",
         ["NodeNum", "ZoneName", "DriftPPM"], 3, "0.00", "0.00", 28,
         "Format only the DriftPPM column (column C) on the Sensors sheet to display 2 decimal places (number format 0.00), leaving NodeNum as unformatted integers."),
        ("spectro_abs_three_dec", "L1", "uv_spectrometer_runs.xlsx", "open_in_calc", "banner_A3", "UVRuns",
         ["RunSeq", "SampleTag", "AbsorbanceAU"], 3, "0.000", "0.000", 24,
         "In the UVRuns table starting at row 3, format AbsorbanceAU (column C) to 3 decimal places (0.000) without altering RunSeq."),
        ("seed_sprout_one_pct", "L1", "seed_germination_trials.xlsx", "open_in_calc", "offset_B2", "Trials",
         ["TrayCode", "SeedCount", "SproutRatio"], 3, "0.0%", "0.0%", 20,
         "In the Trials table starting at B2, format SproutRatio (column D) as a percentage with 1 decimal place (0.0%)."),
        ("treasury_yield_two_pct", "L2", "municipal_bond_ladder.xlsx", "open_in_calc", "A1", "Ladder",
         ["SeriesYear", "Issuer", "YieldToMat"], 3, "0.00%", "0.00%", 26,
         "Format YieldToMat (column C) on the Ladder sheet as a percentage with 2 decimal places (0.00%), keeping SeriesYear in column A untouched."),
        ("reservoir_inflow_thousands", "L1", "watershed_inflow_gauges.xlsx", "open_in_calc", "A1", "Gauges",
         ["GaugeNo", "Basin", "InflowCubicM"], 3, "#,##0", "#,##0", 30,
         "Apply integer thousands-separator formatting (#,##0) to the InflowCubicM column (column C) on Gauges without reformatting GaugeNo."),
        ("forklift_lease_currency_cents", "L2", "warehouse_lease_fleet.xlsx", "desktop_closed", "A1", "Leases",
         ["UnitNo", "Depot", "MonthlyLeaseUSD"], 3, '"$"#,##0.00', "[$$-409]#,##0.00", 18,
         f"Open {DESKTOP}/warehouse_lease_fleet.xlsx. Format MonthlyLeaseUSD (column C) on Leases as US currency with 2 decimal places ($#,##0.00), leaving UnitNo untouched, and save."),
        ("paving_contract_currency_int", "L2", "roadway_resurface_bids.xlsx", "open_in_calc", "side_notes", "Bids",
         ["LotNumber", "Contractor", "BidAmountUSD"], 3, '"$"#,##0', "[$$-409]#,##0", 22,
         "On the Bids sheet, format BidAmountUSD (column C) as US currency with thousands separators and zero decimals (\"$\"#,##0), keeping LotNumber and the BidRound note in column F unformatted."),
        ("cargo_tonnage_millions_fmt", "L2", "bulk_terminal_tonnage.xlsx", "open_in_calc", "A1", "Terminals",
         ["BerthNo", "Terminal", "AnnualGramsOrTons"], 3, '0.0,,"M"', '0.0,,"M"', 16,
         'Format column C (AnnualGramsOrTons) on Terminals with custom millions format 0.0,,"M" so values like 14500000 display as 14.5M, leaving BerthNo untouched.'),
    ]
    for idx, (slug, tier, fname, open_mode, layout, sh, hdrs, target_col_offset, gold_fmt, sim_fmt, n_rows, instr) in enumerate(nf_specs, 1):
        tid = f"g1_calc_bridge_b5_{slug}_0001"
        base_dir = DESKTOP if open_mode == "desktop_closed" else HOME
        src_path = f"{base_dir}/{fname}"
        exp_path = f"{TMP}/exp_{tid}.xlsx"
        r0 = 3 if layout == "banner_A3" else (2 if layout == "offset_B2" else 1)
        c0 = 2 if layout == "offset_B2" else 1
        tcol = c0 + target_col_offset - 1

        src_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.Workbook(); ws = wb.active; ws.title = {sh!r}
            if {layout!r} == "banner_A3":
                ws.cell(1, 1, "Analytical Lab — UV Absorbance Log")
            if {layout!r} == "side_notes":
                ws.cell(1, 6, "BidRound"); ws.cell(2, 6, 2026)
            for ci, h in enumerate({hdrs!r}):
                ws.cell({r0}, {c0} + ci, h)
            for i in range({n_rows}):
                ri = {r0} + 1 + i
                ws.cell(ri, {c0}, 100 + i)  # numeric ID column that must NOT get formatted!
                ws.cell(ri, {c0} + 1, f"Item-{{i+1:02d}}")
                if "%" in {gold_fmt!r}:
                    v = round(0.125 + (i % 9) * 0.0345, 5)
                elif "M" in {gold_fmt!r}:
                    v = 8500000 + i * 1750000
                elif "#,##0" in {gold_fmt!r} and "." not in {gold_fmt!r}:
                    v = 12450 + i * 3180
                else:
                    v = round(14.3 + (i * 2.137), 4)
                ws.cell(ri, {tcol}, v)
            wb.save({src_path!r})
        """)
        gold_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            for r in range({r0} + 1, {r0} + 1 + {n_rows}):
                ws.cell(r, {tcol}).number_format = {gold_fmt!r}
            wb.save({exp_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=exp_path)

        # Simulated agent uses sim_fmt (including LO locale tag [$$-409] for currency!)
        sim_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            for r in range({r0} + 1, {r0} + 1 + {n_rows}):
                ws.cell(r, {tcol}).number_format = {sim_fmt!r}
            wb.save({src_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=src_path)

        # Wrong edit: formats ALL numeric columns (including col 1 integer IDs!) -> must fail!
        wrong_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            for r in range({r0} + 1, {r0} + 1 + {n_rows}):
                ws.cell(r, {c0}).number_format = {gold_fmt!r}
                ws.cell(r, {tcol}).number_format = {gold_fmt!r}
            wb.save({src_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=src_path)

        rules = [
            *RULE_SHEET0,
            {"type": "style", "sheet_idx0": 0, "sheet_idx1": "EI0", "props": ["number_format"]},
        ]
        tasks.append(make_calc_row(
            task_id=tid, bucket="number_format_and_merge", subskill="scoped_number_format",
            tier=tier, layout_kind=layout, row_count=n_rows, open_mode=open_mode,
            instruction=instr, src_py=src_py, gold_py=gold_py, src_path=src_path,
            sink_path=src_path, expected_path=exp_path, evaluator=eval_compare_table(src_path, exp_path, rules),
        ))
        hooks[tid] = {"formula_sim_py": sim_py, "wrong_edit_py": wrong_py}

    # 5B (4 tasks): Merge title banner + bold styling
    merge_specs = [
        ("endowment_banner_merge", "L1", "endowment_allocations.xlsx", "open_in_calc", "A1", "Portfolio",
         "A1:D1", "2026 Endowment Allocation Summary", True, 14,
         "Insert a new row at the top of the Portfolio sheet (shifting the existing table down by 1 row), merge cells A1:D1, enter the exact title '2026 Endowment Allocation Summary', and make A1 bold."),
        ("avionic_parts_banner_merge", "L2", "avionics_spares_audit.xlsx", "open_in_calc", "offset_B2", "Spares",
         "B1:E1", "Flight-Line Avionics Spares", True, 16,
         "Above the Spares table (which occupies columns B:E starting at row 2), merge cells B1:E1, write 'Flight-Line Avionics Spares' in B1, and set B1 to bold."),
        ("forestry_plot_banner_merge", "L1", "timber_cruise_plots.xlsx", "open_in_calc", "banner_A3", "Plots",
         "A1:E1", "Cascade Timber Cruise — Sector 4", True, 18,
         "On the Plots sheet, row 1 currently holds 'Cascade Timber Cruise — Sector 4' in cell A1 above the table in row 3. Merge A1:E1 across all five table columns and format both the merged title in A1 and the column headers in A3:E3 as bold."),
        ("museum_loan_banner_merge", "L2", "museum_artifact_loans.xlsx", "desktop_closed", "A1", "Loans",
         "A1:D1", "Traveling Exhibit Loan Register", True, 12,
         f"Open {DESKTOP}/museum_artifact_loans.xlsx. Shift the Loans table down by 1 row, merge A1:D1 with the bold title 'Traveling Exhibit Loan Register', and save."),
    ]
    for slug, tier, fname, open_mode, layout, sh, m_rng, title_txt, bold_hdrs, n_rows, instr in merge_specs:
        tid = f"g1_calc_bridge_b5_{slug}_0001"
        base_dir = DESKTOP if open_mode == "desktop_closed" else HOME
        src_path = f"{base_dir}/{fname}"
        exp_path = f"{TMP}/exp_{tid}.xlsx"
        shift_down = layout == "A1"
        r_tbl = 3 if layout == "banner_A3" else (2 if layout == "offset_B2" else 1)
        c_tbl = 2 if layout == "offset_B2" else 1
        ncols = 5 if "E1" in m_rng and "A1" in m_rng else 4

        src_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.Workbook(); ws = wb.active; ws.title = {sh!r}
            if {layout!r} == "banner_A3":
                ws.cell(1, 1, {title_txt!r})
            for ci in range({ncols}):
                ws.cell({r_tbl}, {c_tbl} + ci, f"Col{{ci+1}}")
            for i in range({n_rows}):
                ri = {r_tbl} + 1 + i
                ws.cell(ri, {c_tbl}, f"ITEM-{{i+1:02d}}")
                for ci in range(1, {ncols}):
                    ws.cell(ri, {c_tbl} + ci, (i + 2) * (ci + 3))
            wb.save({src_path!r})
        """)
        gold_py = textwrap.dedent(f"""\
            import openpyxl
            from openpyxl.styles import Font
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            if {shift_down!r}:
                for r in range(ws.max_row, 0, -1):
                    for c in range(1, ws.max_column + 1):
                        ws.cell(r + 1, c, ws.cell(r, c).value)
                        ws.cell(r, c, None)
            ws.merge_cells({m_rng!r})
            fc = {m_rng!r}.split(":")[0]
            ws[fc].value = {title_txt!r}
            ws[fc].font = Font(bold=True)
            if {layout!r} == "banner_A3":
                for c in range(1, {ncols} + 1):
                    ws.cell(3, c).font = Font(bold=True)
            wb.save({exp_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=exp_path)

        sim_py = gold_py.replace(exp_path, src_path)
        wrong_py = textwrap.dedent(f"""\
            import openpyxl
            # Wrote title text without merging cells!
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            fc = {m_rng!r}.split(":")[0]
            ws[fc].value = {title_txt!r}
            wb.save({src_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=src_path)

        fc = m_rng.split(":")[0]
        rules = [
            *RULE_SHEET0,
            {"type": "check_cell", "sheet_idx": 0, "coordinate": fc, "props": {"value": {"method": "eq", "ref": title_txt}}},
            {"type": "style", "sheet_idx0": 0, "sheet_idx1": "EI0", "props": ["merge", "font_bold"]},
        ]
        tasks.append(make_calc_row(
            task_id=tid, bucket="number_format_and_merge", subskill="merge_and_bold_banner",
            tier=tier, layout_kind=layout, row_count=n_rows, open_mode=open_mode,
            instruction=instr, src_py=src_py, gold_py=gold_py, src_path=src_path,
            sink_path=src_path, expected_path=exp_path, evaluator=eval_compare_table(src_path, exp_path, rules),
        ))
        hooks[tid] = {"formula_sim_py": sim_py, "wrong_edit_py": wrong_py}

    return tasks, hooks


# ============================================================================
# BUCKET 6: validation_and_conditional_highlight (12 tasks)
# ============================================================================
def build_bucket6_dv_and_highlight() -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    tasks: list[dict[str, Any]] = []
    hooks: dict[str, dict[str, str]] = {}

    # 6A (6 tasks): Data Validation List
    dv_specs = [
        ("expense_approval_dv", "L1", "travel_reimburse_log.xlsx", "open_in_calc", "A1", "Expenses",
         "D", 2, 27, ["Pending", "Approved", "Rejected"],
         "Add a list-style data validation rule to the ReviewStatus column (D2:D27) on Expenses allowing only 'Pending', 'Approved', or 'Rejected'."),
        ("incident_severity_dv", "L1", "noc_incident_tracker.xlsx", "open_in_calc", "A1", "Incidents",
         "C", 2, 31, ["SEV1", "SEV2", "SEV3", "SEV4"],
         "Restrict the Severity column (C2:C31) on the Incidents sheet with a dropdown list validation permitting only 'SEV1', 'SEV2', 'SEV3', or 'SEV4'."),
        ("foundry_disposition_dv", "L2", "casting_qc_disposition.xlsx", "open_in_calc", "banner_A3", "Castings",
         "D", 4, 28, ["Accept", "Rework", "Scrap"],
         "In the Castings table (data rows 4 through 28), add a list data validation on Disposition (D4:D28) allowing only 'Accept', 'Rework', or 'Scrap'."),
        ("freight_mode_dv", "L1", "outbound_dock_schedule.xlsx", "open_in_calc", "offset_B2", "Dock",
         "E", 3, 22, ["Ground", "Air", "Ocean"],
         "On the Dock sheet (table starting at B2), configure list data validation on ShipMode (E3:E22) so only 'Ground', 'Air', or 'Ocean' can be selected."),
        ("shift_roster_dv", "L2", "plant_boiler_watches.xlsx", "desktop_closed", "A1", "Watches",
         "C", 2, 25, ["Day", "Swing", "Night"],
         f"Open {DESKTOP}/plant_boiler_watches.xlsx. Add list-style data validation to WatchShift (C2:C25) on Watches allowing only 'Day', 'Swing', or 'Night', then save."),
        ("invoice_currency_dv", "L2", "fx_payable_vouchers.xlsx", "open_in_calc", "side_notes", "Vouchers",
         "D", 2, 23, ["USD", "EUR", "GBP", "JPY"],
         "Lock down CurrencyCode (D2:D23) on Vouchers with a list data validation allowing only 'USD', 'EUR', 'GBP', or 'JPY', without modifying the TreasuryDesk note in column F or outside cells."),
    ]
    for idx, (slug, tier, fname, open_mode, layout, sh, col_ltr, r_first, r_last, allowed, instr) in enumerate(dv_specs, 1):
        tid = f"g1_calc_bridge_b6_{slug}_0001"
        base_dir = DESKTOP if open_mode == "desktop_closed" else HOME
        src_path = f"{base_dir}/{fname}"
        exp_path = f"{TMP}/exp_{tid}.xlsx"
        n_rows = r_last - r_first + 1
        r0 = r_first - 1
        c0 = 2 if layout == "offset_B2" else 1
        tcol = 0
        for _ch in col_ltr.upper():
            tcol = tcol * 26 + (ord(_ch) - 64)

        src_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.Workbook(); ws = wb.active; ws.title = {sh!r}
            if {layout!r} == "banner_A3":
                ws.cell(1, 1, "Foundry Quality Control — Disposition Log")
            if {layout!r} == "side_notes":
                ws.cell(1, 6, "TreasuryDesk"); ws.cell(2, 6, "NYC")
            ncols = {tcol} - {c0} + 1
            for ci in range(ncols - 1):
                ws.cell({r0}, {c0} + ci, f"Field{{ci+1}}")
            ws.cell({r0}, {tcol}, "TargetField")
            allowed = {allowed!r}
            for i in range({n_rows}):
                ri = {r_first} + i
                ws.cell(ri, {c0}, f"ROW-{{100+i}}")
                for ci in range(1, ncols - 1):
                    ws.cell(ri, {c0} + ci, (i + 1) * 15)
                ws.cell(ri, {tcol}, allowed[i % len(allowed)])
            wb.save({src_path!r})
        """)
        fml_str = '"' + ",".join(allowed) + '"'
        rng_str = f"{col_ltr}{r_first}:{col_ltr}{r_last}"
        gold_py = textwrap.dedent(f"""\
            import openpyxl
            from openpyxl.worksheet.datavalidation import DataValidation
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            dv = DataValidation(type="list", formula1={fml_str!r}, allow_blank=True)
            dv.add({rng_str!r})
            ws.data_validations.append(dv)
            wb.save({exp_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=exp_path)

        sim_py = gold_py.replace(exp_path, src_path)
        wrong_fml = '"' + ",".join(allowed[:-1] + ["INVALID_CHOICE"]) + '"'
        wrong_py = textwrap.dedent(f"""\
            import openpyxl
            from openpyxl.worksheet.datavalidation import DataValidation
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            dv = DataValidation(type="list", formula1={wrong_fml!r}, allow_blank=True)
            dv.add({rng_str!r})
            ws.data_validations.append(dv)
            wb.save({src_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=src_path)

        rules = [
            *RULE_SHEET0,
            {
                "type": "data_validation",
                "sheet_idx": 0,
                "dv_props": [
                    {
                        "type": {"method": "eq", "ref": "list"},
                        "formula1": {"method": "str_set_eq", "ref": list(allowed)},
                    }
                ],
            },
        ]
        tasks.append(make_calc_row(
            task_id=tid, bucket="validation_and_conditional_highlight", subskill="data_validation_list",
            tier=tier, layout_kind=layout, row_count=n_rows, open_mode=open_mode,
            instruction=instr, src_py=src_py, gold_py=gold_py, src_path=src_path,
            sink_path=src_path, expected_path=exp_path, evaluator=eval_compare_table(src_path, exp_path, rules),
        ))
        hooks[tid] = {"formula_sim_py": sim_py, "wrong_edit_py": wrong_py}

    # 6B (6 tasks): Cell / Row Background Highlighting (bgcolor)
    hl_specs = [
        ("museum_weekend_roster_red", "L1", "docent_april_schedule.xlsx", "open_in_calc", "A1", "Schedule", "weekend_row",
         "FFFF0000", None, 24,
         "On the Schedule sheet, shade every Saturday and Sunday duty row across columns A:C in red (#ff0000), leaving weekday rows and all surrounding empty cells uncolored."),
        ("ferry_weekend_sailings_yellow", "L1", "island_ferry_calendar.xlsx", "open_in_calc", "offset_B2", "Sailings", "weekend_row_b2",
         "FFFFFF00", None, 21,
         "In the Sailings table starting at cell B2 (columns B:D), apply a yellow (#ffff00) fill to every Saturday and Sunday row while keeping column A and cells outside B2:D23 uncolored."),
        ("vaccine_fridge_excursion_red", "L1", "coldchain_temp_log.xlsx", "open_in_calc", "A1", "TempLog", "gt_8_row",
         "FFFF0000", None, 28,
         "On TempLog, shade every data row across columns A:C in red (#ff0000) whenever PeakTempC in column C exceeds 8.0, without coloring blank cells outside the table."),
        ("bakery_flour_reorder_yellow", "L2", "pantry_reorder_check.xlsx", "open_in_calc", "banner_A3", "Pantry", "lt_col_row",
         "FFFFFF00", None, 24,
         "In the Pantry table starting at row 3 (columns A:D), highlight every row where OnHandBags (column C) is strictly less than ReorderPoint (column D) using a yellow (#ffff00) fill."),
        ("water_ph_twocolor_band", "L2", "aquaculture_pond_ph.xlsx", "open_in_calc", "A1", "Ponds", "two_color_band",
         "FFFF0000", "FF00FF00", 26,
         "On the Ponds sheet, highlight data rows (columns A:C) in red (#ff0000) where DO_mgL (column C) is below 5.0, and in green (#00ff00) where DO_mgL is 8.5 or higher; leave rows in between uncolored."),
        ("auction_lot_extremes_highlight", "L2", "timber_auction_parcels.xlsx", "desktop_closed", "A1", "Parcels", "max_min_row",
         "FF00FF00", "FFFF0000", 20,
         f"Open {DESKTOP}/timber_auction_parcels.xlsx. On Parcels, highlight the single row with the highest WinningBid (column C) in green (#00ff00) and the single row with the lowest WinningBid in red (#ff0000) across columns A:C, then save."),
    ]
    for idx, (slug, tier, fname, open_mode, layout, sh, kind, col_a, col_b, n_rows, instr) in enumerate(hl_specs, 1):
        tid = f"g1_calc_bridge_b6_{slug}_0001"
        base_dir = DESKTOP if open_mode == "desktop_closed" else HOME
        src_path = f"{base_dir}/{fname}"
        exp_path = f"{TMP}/exp_{tid}.xlsx"
        r0 = 3 if layout == "banner_A3" else (2 if layout == "offset_B2" else 1)
        c0 = 2 if layout == "offset_B2" else 1
        ncols = 4 if kind == "lt_col_row" else 3

        src_py = textwrap.dedent(f"""\
            import openpyxl, datetime
            wb = openpyxl.Workbook(); ws = wb.active; ws.title = {sh!r}
            kind = {kind!r}
            if {layout!r} == "banner_A3":
                ws.cell(1, 1, "Commissary Pantry — Weekly Stock Check")
            hdrs = {{
                "weekend_row": ["ShiftDate", "LeadDocent", "GalleryWing"],
                "weekend_row_b2": ["SailDate", "Vessel", "Bookings"],
                "gt_8_row": ["LoggerID", "FridgeBay", "PeakTempC"],
                "lt_col_row": ["IngredientID", "GrainType", "OnHandBags", "ReorderPoint"],
                "two_color_band": ["PondID", "Species", "DO_mgL"],
                "max_min_row": ["ParcelID", "County", "WinningBid"],
            }}[kind]
            for ci, h in enumerate(hdrs):
                ws.cell({r0}, {c0} + ci, h)
            for i in range({n_rows}):
                ri = {r0} + 1 + i
                if "weekend" in kind:
                    ws.cell(ri, {c0}, datetime.date(2026, 4, 1) + datetime.timedelta(days=i))
                    ws.cell(ri, {c0} + 1, f"Crew-{{(i%5)+1}}")
                    ws.cell(ri, {c0} + 2, f"Wing-{{(i%3)+1}}")
                elif kind == "gt_8_row":
                    ws.cell(ri, 1, f"LG-{{200+i}}"); ws.cell(ri, 2, f"Bay-{{i%4+1}}")
                    ws.cell(ri, 3, round(3.8 + (i % 7) * 1.1, 1))
                elif kind == "lt_col_row":
                    ws.cell(ri, 1, f"ING-{{10+i}}"); ws.cell(ri, 2, f"Grain-{{i%6+1}}")
                    ws.cell(ri, 3, 12 + (i * 5) % 20); ws.cell(ri, 4, 20)
                elif kind == "two_color_band":
                    ws.cell(ri, 1, f"PND-{{i+1:02d}}"); ws.cell(ri, 2, "Trout")
                    ws.cell(ri, 3, [4.2, 6.5, 8.8, 7.1, 4.7, 9.1, 6.9][i % 7])
                else:
                    ws.cell(ri, 1, f"PRC-{{50+i}}"); ws.cell(ri, 2, f"Cty-{{i%4+1}}")
                    # Strictly unique bids so max and min are each unique!
                    ws.cell(ri, 3, 45000 + ((i * 13 + 7) % {n_rows}) * 2300)
            wb.save({src_path!r})
        """)
        gold_py = textwrap.dedent(f"""\
            import openpyxl, datetime
            from openpyxl.styles import PatternFill
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            kind = {kind!r}
            fa = PatternFill(start_color={col_a!r}, end_color={col_a!r}, fill_type="solid")
            fb = PatternFill(start_color={col_b!r}, end_color={col_b!r}, fill_type="solid") if {col_b!r} else None
            rows_idx = list(range({r0} + 1, {r0} + 1 + {n_rows}))
            if kind == "max_min_row":
                vals = [ws.cell(r, {c0} + 2).value for r in rows_idx]
                mx, mn = max(vals), min(vals)
            for r in rows_idx:
                hit_a = False; hit_b = False
                if "weekend" in kind:
                    v = ws.cell(r, {c0}).value
                    hit_a = isinstance(v, (datetime.date, datetime.datetime)) and v.weekday() >= 5
                elif kind == "gt_8_row":
                    hit_a = ws.cell(r, 3).value > 8.0
                elif kind == "lt_col_row":
                    hit_a = ws.cell(r, 3).value < ws.cell(r, 4).value
                elif kind == "two_color_band":
                    v = ws.cell(r, 3).value
                    hit_a = v < 5.0; hit_b = v >= 8.5
                elif kind == "max_min_row":
                    v = ws.cell(r, 3).value
                    hit_a = (v == mx); hit_b = (v == mn)
                if hit_a:
                    for c in range({c0}, {c0} + {ncols}):
                        ws.cell(r, c).fill = fa
                elif hit_b and fb is not None:
                    for c in range({c0}, {c0} + {ncols}):
                        ws.cell(r, c).fill = fb
            wb.save({exp_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=exp_path)

        sim_py = gold_py.replace(exp_path, src_path)
        # Wrong edit: touches an irrelevant blank cell outside the table with fill!
        wrong_py = textwrap.dedent(f"""\
            import openpyxl
            from openpyxl.styles import PatternFill
            wb = openpyxl.load_workbook({exp_path!r}); ws = wb.worksheets[0]
            ws.cell(2, 8).fill = PatternFill(start_color="FFFF0000", end_color="FFFF0000", fill_type="solid")
            wb.save({src_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=src_path)

        rules = [
            *RULE_SHEET0,
            {"type": "style", "sheet_idx0": 0, "sheet_idx1": "EI0", "props": ["bgcolor"]},
        ]
        tasks.append(make_calc_row(
            task_id=tid, bucket="validation_and_conditional_highlight", subskill=kind,
            tier=tier, layout_kind=layout, row_count=n_rows, open_mode=open_mode,
            instruction=instr, src_py=src_py, gold_py=gold_py, src_path=src_path,
            sink_path=src_path, expected_path=exp_path, evaluator=eval_compare_table(src_path, exp_path, rules),
        ))
        hooks[tid] = {"formula_sim_py": sim_py, "wrong_edit_py": wrong_py}

    return tasks, hooks


# ============================================================================
# BUCKET 7: freeze_hide_and_sheets (12 tasks)
# ============================================================================
def build_bucket7_freeze_hide_sheets() -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    tasks: list[dict[str, Any]] = []
    hooks: dict[str, dict[str, str]] = {}

    # 7A (5 tasks): Freeze Panes (A2, A2, A3 banner+header, A3 banner+header, B2 row+col)
    # CRITICAL: freeze golds MUST skip LO_NORMALIZE_TAIL!
    freeze_specs = [
        ("library_serials_freeze_a2", "L1", "periodical_subscriptions.xlsx", "open_in_calc", "A1", "Serials", "A2", 34,
         "Freeze the top header row (row 1) on the Serials sheet so the column headers remain visible while scrolling."),
        ("fleet_tire_tread_freeze_a2", "L1", "tractor_tire_inspections.xlsx", "desktop_closed", "A1", "Tires", "A2", 36,
         f"Open {DESKTOP}/tractor_tire_inspections.xlsx, freeze the first row on the Tires sheet so the headers stay pinned when scrolling, and save."),
        ("seismograph_banner_freeze_a3", "L2", "seismic_array_events.xlsx", "open_in_calc", "banner_A3", "Events", "A3", 32,
         "On the Events sheet, row 1 is the station banner and row 2 is the column header row. Freeze the top 2 rows (rows 1 and 2) so both stay visible while scrolling."),
        ("clinical_cohort_freeze_a3", "L2", "cardio_cohort_visits.xlsx", "open_in_calc", "banner_A3", "Cohort", "A3", 35,
         "Freeze rows 1 and 2 on the Cohort sheet (keeping both the study title in row 1 and the column headers in row 2 frozen at the top, without freezing any columns)."),
        ("railcar_matrix_freeze_b2", "L2", "railcar_yard_matrix.xlsx", "open_in_calc", "A1", "YardGrid", "B2", 30,
         "On the YardGrid sheet, freeze BOTH the first row (row 1) and the first column (column A) simultaneously so TrackID in column A and the bay headers in row 1 stay visible."),
    ]
    for slug, tier, fname, open_mode, layout, sh, fcell, n_rows, instr in freeze_specs:
        tid = f"g1_calc_bridge_b7_{slug}_0001"
        base_dir = DESKTOP if open_mode == "desktop_closed" else HOME
        src_path = f"{base_dir}/{fname}"
        exp_path = f"{TMP}/exp_{tid}.xlsx"
        r_hdr = 2 if fcell == "A3" else 1
        src_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.Workbook(); ws = wb.active; ws.title = {sh!r}
            if {r_hdr} == 2:
                ws.cell(1, 1, "Observatory & Clinical Master Log — 2026")
            for c in range(1, 7):
                ws.cell({r_hdr}, c, f"Header_{{c}}")
            for i in range({n_rows}):
                ri = {r_hdr} + 1 + i
                ws.cell(ri, 1, f"KEY-{{1000+i}}")
                for c in range(2, 7):
                    ws.cell(ri, c, (i + 1) * c * 3)
            wb.save({src_path!r})
        """)
        gold_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            ws.freeze_panes = {fcell!r}
            wb.save({exp_path!r})
        """)
        sim_py = gold_py.replace(exp_path, src_path)
        wrong_cell = "A3" if fcell == "A2" else "A2"
        wrong_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            ws.freeze_panes = {wrong_cell!r}
            wb.save({src_path!r})
        """)
        rules = [
            *RULE_SHEET0,
            {"type": "freeze", "sheet_idx0": 0, "sheet_idx1": "EI0", "freeze_cell": fcell},
        ]
        tasks.append(make_calc_row(
            task_id=tid, bucket="freeze_hide_and_sheets", subskill=f"freeze_{fcell}",
            tier=tier, layout_kind=layout, row_count=n_rows, open_mode=open_mode,
            instruction=instr, src_py=src_py, gold_py=gold_py, src_path=src_path,
            sink_path=src_path, expected_path=exp_path, evaluator=eval_compare_table(src_path, exp_path, rules),
        ))
        hooks[tid] = {"formula_sim_py": sim_py, "wrong_edit_py": wrong_py}

    # 7B (4 tasks): Hide rows matching a status value (row_props hidden)
    hide_specs = [
        ("patent_docket_hide_abandoned", "L1", "ip_patent_docket.xlsx", "open_in_calc", "A1", "Docket", "Abandoned", 28,
         "Hide every row on the Docket sheet whose FilingStatus (column C) is 'Abandoned' without deleting the rows or altering their values."),
        ("course_catalog_hide_retired", "L1", "registrar_course_master.xlsx", "open_in_calc", "banner_A3", "Courses", "Retired", 26,
         "In the Courses table starting at row 3, hide all rows where CatalogState (column C) equals 'Retired' so only active/pilot courses remain visible."),
        ("workorder_hide_cancelled", "L2", "hvac_service_tickets.xlsx", "open_in_calc", "offset_B2", "Tickets", "Cancelled", 24,
         "In the Tickets table starting at cell B2, hide every row whose TicketState (column D) is 'Cancelled'."),
        ("vendor_contract_hide_expired", "L2", "saas_renewal_register.xlsx", "desktop_closed", "A1", "Contracts", "Expired", 22,
         f"Open {DESKTOP}/saas_renewal_register.xlsx, hide all rows on Contracts where TermStatus (column C) is 'Expired' (do not delete them), and save."),
    ]
    for slug, tier, fname, open_mode, layout, sh, target_val, n_rows, instr in hide_specs:
        tid = f"g1_calc_bridge_b7_{slug}_0001"
        base_dir = DESKTOP if open_mode == "desktop_closed" else HOME
        src_path = f"{base_dir}/{fname}"
        exp_path = f"{TMP}/exp_{tid}.xlsx"
        r0 = 3 if layout == "banner_A3" else (2 if layout == "offset_B2" else 1)
        c0 = 2 if layout == "offset_B2" else 1
        st_col = c0 + 2

        src_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.Workbook(); ws = wb.active; ws.title = {sh!r}
            if {layout!r} == "banner_A3":
                ws.cell(1, 1, "University Registrar — Master Course List")
            for ci, h in enumerate(["ItemCode", "Title", "StateCol", "BudgetUSD"]):
                ws.cell({r0}, {c0} + ci, h)
            states = ["Active", {target_val!r}, "Review", "Active", {target_val!r}]
            for i in range({n_rows}):
                ri = {r0} + 1 + i
                ws.cell(ri, {c0}, f"IT-{{300+i}}")
                ws.cell(ri, {c0} + 1, f"Record {{i+1}}")
                ws.cell(ri, {st_col}, states[i % len(states)])
                ws.cell(ri, {c0} + 3, 1200 + i * 150)
            wb.save({src_path!r})
        """)
        gold_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            for r in range({r0} + 1, {r0} + 1 + {n_rows}):
                if ws.cell(r, {st_col}).value == {target_val!r}:
                    ws.row_dimensions[r].hidden = True
            wb.save({exp_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=exp_path)

        sim_py = gold_py.replace(exp_path, src_path)
        wrong_py = textwrap.dedent(f"""\
            import openpyxl
            # Hides the header row by mistake!
            wb = openpyxl.load_workbook({exp_path!r}); ws = wb.worksheets[0]
            ws.row_dimensions[{r0}].hidden = True
            wb.save({src_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=src_path)

        rules = [
            *RULE_SHEET0,
            {"type": "row_props", "sheet_idx0": 0, "sheet_idx1": "EI0", "props": ["hidden"]},
        ]
        tasks.append(make_calc_row(
            task_id=tid, bucket="freeze_hide_and_sheets", subskill="hide_rows_by_status",
            tier=tier, layout_kind=layout, row_count=n_rows, open_mode=open_mode,
            instruction=instr, src_py=src_py, gold_py=gold_py, src_path=src_path,
            sink_path=src_path, expected_path=exp_path, evaluator=eval_compare_table(src_path, exp_path, rules),
        ))
        hooks[tid] = {"formula_sim_py": sim_py, "wrong_edit_py": wrong_py}

    # 7C (3 tasks): Multi-sheet rename + duplicate, non-adjacent column extract, two-sheet stack
    # Task 7C.1: Rename 'DraftQ2' -> 'FinalQ2' and duplicate before 'Q3Plan' as 'FinalQ2_Archive'
    t1 = "g1_calc_bridge_b7_sheet_rename_and_archive_0001"
    s1 = f"{HOME}/quarterly_cap_budget.xlsx"; e1 = f"{TMP}/exp_{t1}.xlsx"
    src1 = textwrap.dedent(f"""\
        import openpyxl
        wb = openpyxl.Workbook(); ws1 = wb.active; ws1.title = "DraftQ2"
        ws1.append(["Project", "CapExK"]); ws1.append(["Substation", 420]); ws1.append(["FiberLoop", 185]); ws1.append(["Transformer", 310])
        ws2 = wb.create_sheet("Q3Plan")
        ws2.append(["Project", "CapExK"]); ws2.append(["Switchgear", 275])
        wb.save({s1!r})
    """)
    gold1 = textwrap.dedent(f"""\
        import openpyxl
        wb = openpyxl.load_workbook({s1!r})
        ws = wb["DraftQ2"]; ws.title = "FinalQ2"
        cp = wb.copy_worksheet(ws); cp.title = "FinalQ2_Archive"
        wb._sheets = [wb["FinalQ2"], wb["FinalQ2_Archive"], wb["Q3Plan"]]
        wb.save({e1!r})
    """) + LO_NORMALIZE_TAIL.format(expected_path=e1)
    rules1 = [
        {"type": "sheet_name"},
        {"type": "sheet_data", "sheet_idx0": "RNFinalQ2", "sheet_idx1": "ENFinalQ2"},
        {"type": "sheet_data", "sheet_idx0": "RNFinalQ2_Archive", "sheet_idx1": "ENFinalQ2_Archive"},
    ]
    tasks.append(make_calc_row(
        task_id=t1, bucket="freeze_hide_and_sheets", subskill="sheet_rename_duplicate",
        tier="L1", layout_kind="A1", row_count=4, open_mode="open_in_calc",
        instruction="Rename the 'DraftQ2' sheet to 'FinalQ2', and create an exact duplicate of it named 'FinalQ2_Archive' positioned immediately between 'FinalQ2' and 'Q3Plan'.",
        src_py=src1, gold_py=gold1, src_path=s1, sink_path=s1, expected_path=e1,
        evaluator=eval_compare_table(s1, e1, rules1),
    ))
    hooks[t1] = {
        "formula_sim_py": gold1.replace(e1, s1),
        "wrong_edit_py": textwrap.dedent(f"import openpyxl\nwb=openpyxl.load_workbook({s1!r}); wb['DraftQ2'].title='FinalQ2'; wb.save({s1!r})\n"),
    }

    # Task 7C.2: Copy non-adjacent columns (Col A BadgeNo + Col D ClearanceTier) onto a new sheet 'PublicRoster'
    t2 = "g1_calc_bridge_b7_extract_nonadjacent_cols_0001"
    s2 = f"{HOME}/facility_badge_master.xlsx"; e2 = f"{TMP}/exp_{t2}.xlsx"
    src2 = textwrap.dedent(f"""\
        import openpyxl
        wb = openpyxl.Workbook(); ws = wb.active; ws.title = "MasterBadges"
        ws.append(["BadgeNo", "HomePhone", "SSNLast4", "ClearanceTier", "LockerNo"])
        for i in range(20):
            ws.append([f"BDG-{{700+i}}", f"555-01{{i:02d}}", f"{{4100+i}}", ["L1", "L2", "L3"][i % 3], 10 + i])
        wb.save({s2!r})
    """)
    gold2 = textwrap.dedent(f"""\
        import openpyxl
        wb = openpyxl.load_workbook({s2!r}); ws = wb["MasterBadges"]
        ws2 = wb.create_sheet("PublicRoster")
        for r in range(1, ws.max_row + 1):
            ws2.cell(r, 1, ws.cell(r, 1).value)
            ws2.cell(r, 2, ws.cell(r, 4).value)
        wb.save({e2!r})
    """) + LO_NORMALIZE_TAIL.format(expected_path=e2)
    sim2 = textwrap.dedent(f"""\
        import openpyxl
        wb = openpyxl.load_workbook({s2!r})
        ws2 = wb.create_sheet("PublicRoster")
        for r in range(1, 22):
            ws2.cell(r, 1, f"=MasterBadges!A{{r}}")
            ws2.cell(r, 2, f"=MasterBadges!D{{r}}")
        wb.save({s2!r})
    """) + LO_NORMALIZE_TAIL.format(expected_path=s2)
    tasks.append(make_calc_row(
        task_id=t2, bucket="freeze_hide_and_sheets", subskill="copy_nonadjacent_cols_sheet",
        tier="L1", layout_kind="A1", row_count=20, open_mode="open_in_calc",
        instruction="Create a new sheet named 'PublicRoster' containing only BadgeNo (column A) and ClearanceTier (column D) copied from MasterBadges into columns A and B (including headers, omitting private columns).",
        src_py=src2, gold_py=gold2, src_path=s2, sink_path=s2, expected_path=e2,
        evaluator=eval_compare_table(s2, e2, [
            {"type": "sheet_data", "sheet_idx0": 0, "sheet_idx1": "EI0"},
            {"type": "sheet_data", "sheet_idx0": "RNPublicRoster", "sheet_idx1": "ENPublicRoster"},
        ]),
    ))
    hooks[t2] = {
        "formula_sim_py": sim2,
        "wrong_edit_py": textwrap.dedent(f"import openpyxl\nwb=openpyxl.load_workbook({s2!r}); ws2=wb.create_sheet('PublicRoster'); ws2.append(['BadgeNo','HomePhone']); wb.save({s2!r})\n"),
    }

    # Task 7C.3: Consolidate/stack rows from 'NorthClinic' and 'SouthClinic' onto 'CombinedVisits'
    t3 = "g1_calc_bridge_b7_stack_two_sheets_0001"
    s3 = f"{HOME}/regional_clinic_walkins.xlsx"; e3 = f"{TMP}/exp_{t3}.xlsx"
    src3 = textwrap.dedent(f"""\
        import openpyxl
        wb = openpyxl.Workbook(); ws1 = wb.active; ws1.title = "NorthClinic"
        ws1.append(["VisitID", "Service", "FeeUSD"])
        for i in range(8):
            ws1.append([f"NC-{{10+i}}", ["FluShot", "XRay"][i % 2], 45 + i * 10])
        ws2 = wb.create_sheet("SouthClinic")
        ws2.append(["VisitID", "Service", "FeeUSD"])
        for i in range(7):
            ws2.append([f"SC-{{20+i}}", ["LabDraw", "Physical"][i % 2], 60 + i * 15])
        wb.save({s3!r})
    """)
    gold3 = textwrap.dedent(f"""\
        import openpyxl
        wb = openpyxl.load_workbook({s3!r})
        ws3 = wb.create_sheet("CombinedVisits")
        ws3.append(["VisitID", "Service", "FeeUSD"])
        for name in ("NorthClinic", "SouthClinic"):
            w = wb[name]
            for r in range(2, w.max_row + 1):
                ws3.append([w.cell(r, c).value for c in range(1, 4)])
        wb.save({e3!r})
    """) + LO_NORMALIZE_TAIL.format(expected_path=e3)
    tasks.append(make_calc_row(
        task_id=t3, bucket="freeze_hide_and_sheets", subskill="consolidate_stack_sheets",
        tier="L2", layout_kind="A1", row_count=15, open_mode="open_in_calc",
        instruction="Create a new sheet named 'CombinedVisits' with header VisitID, Service, FeeUSD, followed by all data rows from NorthClinic and then all data rows from SouthClinic (without repeating the header row in the middle).",
        src_py=src3, gold_py=gold3, src_path=s3, sink_path=s3, expected_path=e3,
        evaluator=eval_compare_table(s3, e3, [
            {"type": "sheet_data", "sheet_idx0": "RNCombinedVisits", "sheet_idx1": "ENCombinedVisits"},
        ]),
    ))
    hooks[t3] = {
        "formula_sim_py": gold3.replace(e3, s3),
        "wrong_edit_py": textwrap.dedent(f"import openpyxl\nwb=openpyxl.load_workbook({s3!r}); ws3=wb.create_sheet('CombinedVisits'); ws3.append(['VisitID','Service','FeeUSD']); wb.save({s3!r})\n"),
    }

    return tasks, hooks


# ============================================================================
# BUCKET 8: charts_and_exports (12 tasks)
# ============================================================================
def build_bucket8_charts_exports() -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    tasks: list[dict[str, Any]] = []
    hooks: dict[str, dict[str, str]] = {}

    # 8A (6 tasks): 3 BarCharts + 3 LineCharts (compare_calc_chart_type + sheet_data, including 2 compound calc+chart!)
    chart_specs = [
        ("geothermal_output_bar", "L1", "geothermal_well_mw.xlsx", "open_in_calc", "A1", "Wells", "bar", False, 14,
         "Insert a bar/column chart on the Wells sheet plotting OutputMW (column C) for each WellCode (column A)."),
        ("ferry_punctuality_line", "L1", "ferry_ontime_monthly.xlsx", "open_in_calc", "A1", "OnTime", "line", False, 12,
         "Create a line chart on the OnTime sheet showing OnTimePct (column B) across Months (column A)."),
        ("orchard_yield_offset_bar", "L2", "apple_orchard_blocks.xlsx", "open_in_calc", "offset_B2", "Blocks", "bar", False, 15,
         "From the Blocks table starting at cell B2, insert a bar/column chart on the same sheet visualizing BinsHarvested (column D) by CultivarBlock (column B)."),
        ("glacier_mass_banner_line", "L2", "glacier_stake_readings.xlsx", "open_in_calc", "banner_A3", "Stakes", "line", False, 16,
         "Using the Stakes table starting at row 3, insert a line chart on the Stakes sheet plotting SnowDepthCM (column C) by SurveyYear (column A)."),
        ("bakery_rev_compound_bar", "L2", "sourdough_cafe_weekly.xlsx", "open_in_calc", "A1", "CafeSales", "bar", True, 12,
         "On CafeSales, first fill TotalSales (column D) as UnitsSold (column B) * UnitPrice (column C) for every item, then insert a bar/column chart on the sheet plotting TotalSales."),
        ("substation_peak_compound_line", "L2", "substation_feeder_load.xlsx", "desktop_closed", "A1", "Feeders", "line", True, 14,
         f"Open {DESKTOP}/substation_feeder_load.xlsx. Fill NetLoadMW (column D) on Feeders as GrossMW (column B) + ReserveMW (column C) for all rows, insert a line chart of NetLoadMW on Feeders, and save."),
    ]
    for idx, (slug, tier, fname, open_mode, layout, sh, ctype, is_compound, n_rows, instr) in enumerate(chart_specs, 1):
        tid = f"g1_calc_bridge_b8_{slug}_0001"
        base_dir = DESKTOP if open_mode == "desktop_closed" else HOME
        src_path = f"{base_dir}/{fname}"
        exp_path = f"{TMP}/exp_{tid}.xlsx"
        r0 = 3 if layout == "banner_A3" else (2 if layout == "offset_B2" else 1)
        c0 = 2 if layout == "offset_B2" else 1
        cls_name = "BarChart" if ctype == "bar" else "LineChart"
        wrong_cls = "LineChart" if ctype == "bar" else "BarChart"

        src_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.Workbook(); ws = wb.active; ws.title = {sh!r}
            if {layout!r} == "banner_A3":
                ws.cell(1, 1, "Alpine Glacier Monitoring — Stake Survey")
            if {is_compound!r}:
                hdrs = ["Label", "PartA", "PartB", "ComputedVal"]
            elif {ctype!r} == "line" and {layout!r} == "A1":
                hdrs = ["MonthLabel", "OnTimePct"]
            else:
                hdrs = ["ItemLabel", "Group", "MetricVal"]
            for ci, h in enumerate(hdrs):
                ws.cell({r0}, {c0} + ci, h)
            for i in range({n_rows}):
                ri = {r0} + 1 + i
                ws.cell(ri, {c0}, f"M{{i+1:02d}}")
                if {is_compound!r}:
                    ws.cell(ri, {c0} + 1, 12 + i * 2)
                    ws.cell(ri, {c0} + 2, 4.5 + (i % 4))
                elif len(hdrs) == 2:
                    ws.cell(ri, {c0} + 1, round(91.5 + (i % 6) * 1.2, 1))
                else:
                    ws.cell(ri, {c0} + 1, f"Zone-{{i%3+1}}")
                    ws.cell(ri, {c0} + 2, 45 + (i * 7) % 40)
            wb.save({src_path!r})
        """)
        val_col_idx = (c0 + 3) if is_compound else ((c0 + 1) if (ctype == "line" and layout == "A1") else (c0 + 2))
        def _col_ltr8(col_idx: int) -> str:
            out = ""
            n = col_idx
            while n > 0:
                n, rem = divmod(n - 1, 26)
                out = chr(65 + rem) + out
            return out

        val_ltr = _col_ltr8(val_col_idx)
        cat_ltr = _col_ltr8(c0)
        rs = r0 + 1; re_ = r0 + n_rows

        gold_py = textwrap.dedent(f"""\
            import openpyxl
            from openpyxl.chart import {cls_name}
            from openpyxl.chart.series import Series
            from openpyxl.chart.data_source import NumDataSource, NumRef, AxDataSource
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            if {is_compound!r}:
                for r in range({rs}, {re_} + 1):
                    if {ctype!r} == "bar":
                        ws.cell(r, 4, round(ws.cell(r, 2).value * ws.cell(r, 3).value, 4))
                    else:
                        ws.cell(r, 4, round(ws.cell(r, 2).value + ws.cell(r, 3).value, 4))
            ch = {cls_name}()
            ser = Series()
            ser.val = NumDataSource(numRef=NumRef(f="{sh}!${val_ltr}${rs}:${val_ltr}${re_}"))
            ser.cat = AxDataSource(numRef=NumRef(f="{sh}!${cat_ltr}${rs}:${cat_ltr}${re_}"))
            ch.series.append(ser)
            ws.add_chart(ch, "G2")
            wb.save({exp_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=exp_path)

        sim_py = textwrap.dedent(f"""\
            import openpyxl
            from openpyxl.chart import {cls_name}
            from openpyxl.chart.series import Series
            from openpyxl.chart.data_source import NumDataSource, NumRef, AxDataSource
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            if {is_compound!r}:
                for r in range({rs}, {re_} + 1):
                    ws.cell(r, 4, f"=B{{r}}*C{{r}}" if {ctype!r} == "bar" else f"=B{{r}}+C{{r}}")
            ch = {cls_name}()
            ser = Series()
            # Slightly different range syntax (no $ lock) to prove series-ref-agnostic chart check!
            ser.val = NumDataSource(numRef=NumRef(f=f"{sh}!{val_ltr}{rs}:{val_ltr}{re_}"))
            ch.series.append(ser)
            ws.add_chart(ch, "F4")
            wb.save({src_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=src_path)

        wrong_py = textwrap.dedent(f"""\
            import openpyxl
            from openpyxl.chart import {wrong_cls}
            from openpyxl.chart.series import Series
            from openpyxl.chart.data_source import NumDataSource, NumRef
            wb = openpyxl.load_workbook({exp_path!r}); ws = wb.worksheets[0]
            ws._charts.clear()
            ch = {wrong_cls}()
            ser = Series()
            ser.val = NumDataSource(numRef=NumRef(f="{sh}!${val_ltr}${rs}:${val_ltr}${re_}"))
            ch.series.append(ser)
            ws.add_chart(ch, "G2")
            wb.save({src_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=src_path)

        rules = [
            *RULE_SHEET0,
            {"type": "chart", "sheet_idx0": 0, "sheet_idx1": "EI0", "chart_props": ["type"]},
        ]
        tasks.append(make_calc_row(
            task_id=tid, bucket="charts_and_exports", subskill=f"{ctype}_chart",
            tier=tier, layout_kind=layout, row_count=n_rows, open_mode=open_mode,
            instruction=instr, src_py=src_py, gold_py=gold_py, src_path=src_path,
            sink_path=src_path, expected_path=exp_path, evaluator=eval_compare_table(src_path, exp_path, rules),
        ))
        hooks[tid] = {"formula_sim_py": sim_py, "wrong_edit_py": wrong_py}

    # 8B (3 tasks): CSV export (compare_csv)
    csv_specs = [
        ("herbarium_specimens_csv", "L1", "herbarium_voucher_index.xlsx", "open_in_calc", HOME, False, 20,
         "Export the current sheet to a CSV file in /home/user using default CSV settings and sharing the exact file stem with the original spreadsheet (/home/user/herbarium_voucher_index.csv)."),
        ("tidal_gauge_readings_csv", "L1", "estuary_tide_hourly.xlsx", "open_in_calc", HOME, False, 24,
         "Please save a default-format CSV copy of the active sheet under /home/user with the same base name as the workbook (/home/user/estuary_tide_hourly.csv)."),
        ("grain_elevator_net_csv", "L2", "grain_scale_tickets.xlsx", "desktop_closed", DESKTOP, True, 18,
         f"Open {DESKTOP}/grain_scale_tickets.xlsx, fill NetBushels (column D) as GrossBushels (column B) minus DockageBushels (column C) for every row, and export the completed sheet as a default CSV file at {DESKTOP}/grain_scale_tickets.csv."),
    ]
    for slug, tier, fname, open_mode, base_dir, has_calc, n_rows, instr in csv_specs:
        tid = f"g1_calc_bridge_b8_{slug}_0001"
        stem = fname.rsplit(".", 1)[0]
        src_path = f"{base_dir}/{fname}"
        out_csv = f"{base_dir}/{stem}.csv"
        exp_csv = f"{TMP}/exp_{tid}.csv"

        src_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.Workbook(); ws = wb.active; ws.title = "ExportData"
            if {has_calc!r}:
                ws.append(["TicketID", "GrossBushels", "DockageBushels", "NetBushels"])
                for i in range({n_rows}):
                    ws.append([f"GR-{{400+i}}", 950 + i * 25, 18 + (i % 7), None])
            else:
                ws.append(["SampleCode", "TaxonOrStation", "ReadingVal", "Collector"])
                for i in range({n_rows}):
                    ws.append([f"SMP-{{200+i}}", f"Site-{{i%5+1}}", round(11.2 + i * 0.75, 2), f"Team-{{i%3+1}}"])
            wb.save({src_path!r})
        """)
        gold_py = textwrap.dedent(f"""\
            import os as _os, subprocess as _sp, shutil as _sh, tempfile as _tf, openpyxl
            _soffice = _os.environ.get("G1_SOFFICE_BIN", "soffice")
            _td = _tf.mkdtemp()
            try:
                _staged = _os.path.join(_td, "staged.xlsx")
                wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
                if {has_calc!r}:
                    for r in range(2, 2 + {n_rows}):
                        ws.cell(r, 4, ws.cell(r, 2).value - ws.cell(r, 3).value)
                wb.save(_staged)
                _sp.run([_soffice, "-env:UserInstallation=file://" + _td + "/lo_prof", "--headless", "--norestore", "--nofirststartwizard",
                         "--convert-to", "csv", "--outdir", _td, _staged],
                        capture_output=True, env={{**_os.environ, "DISPLAY": ":1"}}, timeout=120)
                _sh.copy(_os.path.join(_td, "staged.csv"), {exp_csv!r})
            finally:
                _sh.rmtree(_td, ignore_errors=True)
        """)
        sim_py = textwrap.dedent(f"""\
            import os as _os, subprocess as _sp, shutil as _sh, tempfile as _tf, openpyxl
            _soffice = _os.environ.get("G1_SOFFICE_BIN", "soffice")
            _td = _tf.mkdtemp()
            try:
                wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
                if {has_calc!r}:
                    for r in range(2, 2 + {n_rows}):
                        ws.cell(r, 4, f"=B{{r}}-C{{r}}")
                wb.save({src_path!r})
                _sp.run([_soffice, "-env:UserInstallation=file://" + _td + "/lo_prof", "--headless", "--norestore", "--nofirststartwizard",
                         "--convert-to", "csv", "--outdir", _td, {src_path!r}],
                        capture_output=True, env={{**_os.environ, "DISPLAY": ":1"}}, timeout=120)
                _sh.copy(_os.path.join(_td, {stem!r} + ".csv"), {out_csv!r})
            finally:
                _sh.rmtree(_td, ignore_errors=True)
        """)
        wrong_py = textwrap.dedent(f"""\
            with open({out_csv!r}, "w", encoding="utf-8") as f:
                f.write("wrong,header\\n1,2\\n")
        """)
        tasks.append(make_calc_row(
            task_id=tid, bucket="charts_and_exports", subskill="export_csv",
            tier=tier, layout_kind="A1", row_count=n_rows, open_mode=open_mode,
            instruction=instr, src_py=src_py, gold_py=gold_py, src_path=src_path,
            sink_path=out_csv, expected_path=exp_csv, evaluator=eval_compare_csv(out_csv, exp_csv),
        ))
        hooks[tid] = {"formula_sim_py": sim_py, "wrong_edit_py": wrong_py}

    # 8C (3 tasks): Fit-to-1-Page PDF Export (wide 11-column x 46-row sheets so unscaled PDF spills >1 page!)
    pdf_specs = [
        ("transit_timetable_fit_pdf", "L2", "metro_corridor_timetable.xlsx", "open_in_calc", HOME,
         "Configure page scaling on this spreadsheet so the entire sheet fits onto a single page (1 page wide by 1 page tall), and export it to PDF at /home/user/metro_corridor_timetable.pdf."),
        ("hospital_equipment_fit_pdf", "L2", "biomed_asset_register.xlsx", "open_in_calc", HOME,
         "Adjust the page setup so all rows and columns fit onto 1 page, then export the sheet as /home/user/biomed_asset_register.pdf for a single-page handout."),
        ("port_container_bay_fit_pdf", "L2", "container_stowage_plan.xlsx", "desktop_closed", DESKTOP,
         f"Open {DESKTOP}/container_stowage_plan.xlsx, set page scaling to fit the whole sheet on 1 page, and export it to {DESKTOP}/container_stowage_plan.pdf."),
    ]
    for idx, (slug, tier, fname, open_mode, base_dir, instr) in enumerate(pdf_specs, 1):
        tid = f"g1_calc_bridge_b8_{slug}_0001"
        stem = fname.rsplit(".", 1)[0]
        src_path = f"{base_dir}/{fname}"
        out_pdf = f"{base_dir}/{stem}.pdf"
        exp_pdf = f"{TMP}/exp_{tid}.pdf"

        src_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.Workbook(); ws = wb.active; ws.title = "WideSchedule"
            ws.append([f"ColumnSpec_{{c}}" for c in range(1, 12)])
            for r in range(1, 47):
                ws.append([f"Entry_{{r:02d}}_Field_{{c}}" for c in range(1, 12)])
            wb.save({src_path!r})
        """)
        gold_py = textwrap.dedent(f"""\
            import os as _os, subprocess as _sp, shutil as _sh, tempfile as _tf, openpyxl
            _soffice = _os.environ.get("G1_SOFFICE_BIN", "soffice")
            _td = _tf.mkdtemp()
            try:
                wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
                ws.page_setup.fitToWidth = 1
                ws.page_setup.fitToHeight = 1
                ws.sheet_properties.pageSetUpPr.fitToPage = True
                _staged = _os.path.join(_td, "staged.xlsx")
                wb.save(_staged)
                _sp.run([_soffice, "-env:UserInstallation=file://" + _td + "/lo_prof", "--headless", "--norestore", "--nofirststartwizard",
                         "--convert-to", "pdf", "--outdir", _td, _staged],
                        capture_output=True, env={{**_os.environ, "DISPLAY": ":1"}}, timeout=180)
                _sh.copy(_os.path.join(_td, "staged.pdf"), {exp_pdf!r})
            finally:
                _sh.rmtree(_td, ignore_errors=True)
        """)
        sim_py = gold_py.replace(exp_pdf, out_pdf)
        # Wrong edit: exports PDF WITHOUT fit-to-1-page scaling -> produces multi-page PDF -> must score 0.0!
        wrong_py = textwrap.dedent(f"""\
            import os as _os, subprocess as _sp, shutil as _sh, tempfile as _tf
            _soffice = _os.environ.get("G1_SOFFICE_BIN", "soffice")
            _td = _tf.mkdtemp()
            try:
                _sp.run([_soffice, "-env:UserInstallation=file://" + _td + "/lo_prof", "--headless", "--norestore", "--nofirststartwizard",
                         "--convert-to", "pdf", "--outdir", _td, {src_path!r}],
                        capture_output=True, env={{**_os.environ, "DISPLAY": ":1"}}, timeout=180)
                _sh.copy(_os.path.join(_td, {stem!r} + ".pdf"), {out_pdf!r})
            finally:
                _sh.rmtree(_td, ignore_errors=True)
        """)
        tasks.append(make_calc_row(
            task_id=tid, bucket="charts_and_exports", subskill="export_pdf_fit_one_page",
            tier=tier, layout_kind="A1", row_count=46, open_mode=open_mode,
            instruction=instr, src_py=src_py, gold_py=gold_py, src_path=src_path,
            sink_path=out_pdf, expected_path=exp_pdf,
            evaluator=eval_pdf_pages_and_compare(out_pdf, exp_pdf, nb_pages=1),
        ))
        hooks[tid] = {"formula_sim_py": sim_py, "wrong_edit_py": wrong_py}

    return tasks, hooks
