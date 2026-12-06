"""Buckets 1-4 (48 tasks) for the G1 Stage 5 LibreOffice Calc bridge suite.

Buckets:
1. lookup_and_conditional_agg (12 tasks):
   - 6 multi-sheet VLOOKUP / rate-tier lookup tasks (A1, banner_A3, offset_B2; up to 32 rows)
   - 6 SUMIF / SUMIFS / COUNTIF / AVERAGEIF conditional rollup tasks (two_zone & Summary sheet)
2. crosstab_and_pivot_summary (12 tasks):
   - 6 2D SUMIFS cross-tab matrices with Row + Column + Grand Totals (Pivot-compatible)
   - 3 2D COUNTIFS frequency matrices (same-sheet two_zone & dedicated Matrix sheet)
   - 3 multi-zone budget/actual/variance tables on one sheet (row totals + col totals + net)
3. transpose_insert_reorder (12 tasks):
   - 4 rectangular block transpositions (non-A1 horizontal blocks -> vertical tables)
   - 4 insert computed column BETWEEN existing columns (shifting right-hand columns)
   - 4 order-preserving deduplication & multi-key sort tasks
4. text_split_date_and_time (12 tasks):
   - 4 multi-delimiter string splitting tasks ("Last, First", "SKU/Hub/Bin", "City (Region)", "handle@dept.io")
   - 4 date arithmetic tasks (DATEDIF completed years, days elapsed, pinned-cutoff overdue days)
   - 4 TEXT() formatted codes/amounts + Calc HH:MM time-serial * 24 * hourly rate tasks
"""
from __future__ import annotations

import textwrap
from typing import Any

from g1.data.calc_bridge.builders import (
    DESKTOP,
    HOME,
    LO_NORMALIZE_TAIL,
    TMP,
    eval_compare_table,
    make_calc_row,
)

RULE_SHEET0 = [{"type": "sheet_data", "sheet_idx0": 0, "sheet_idx1": "EI0"}]


def _rule_named_sheet(sheet_name: str) -> list[dict[str, Any]]:
    return [
        {"type": "sheet_data", "sheet_idx0": 0, "sheet_idx1": "EI0"},
        {"type": "sheet_data", "sheet_idx0": f"RN{sheet_name}", "sheet_idx1": f"EN{sheet_name}"},
    ]


# ============================================================================
# BUCKET 1: lookup_and_conditional_agg (12 tasks)
# ============================================================================
def build_bucket1_lookup_and_agg() -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    tasks: list[dict[str, Any]] = []
    hooks: dict[str, dict[str, str]] = {}

    # 1A (6 tasks): Multi-sheet VLOOKUP (pull rate/factor from Sheet 2 and compute row value)
    vlookup_specs = [
        {
            "slug": "pharmacy_ndc_copay",
            "tier": "L1",
            "fname": "pharmacy_dispense_q1.xlsx",
            "open_mode": "open_in_calc",
            "layout": "A1",
            "main_sheet": "Dispenses",
            "ref_sheet": "Formulary",
            "headers": ["RxTicket", "FormularyCode", "Packs", "UnitCopay", "TotalCopay"],
            "ref_headers": ["FormularyCode", "UnitCopay"],
            "ref_rows": [("FM-101", 12.5), ("FM-204", 28.0), ("FM-309", 45.0), ("FM-412", 8.75), ("FM-518", 62.0)],
            "n_rows": 28,
            "mode": "lookup_and_mult",
            "instr": (
                "On the Dispenses sheet, fill in UnitCopay (column D) for every prescription by looking up "
                "FormularyCode on the Formulary sheet, and fill TotalCopay (column E) as Packs multiplied by UnitCopay."
            ),
        },
        {
            "slug": "harbor_berth_dues",
            "tier": "L1",
            "fname": "harbor_vessel_calls.xlsx",
            "open_mode": "open_in_calc",
            "layout": "banner_A3",
            "banner": "Port of Astoria — Q2 Vessel Berth Ledger",
            "main_sheet": "VesselCalls",
            "ref_sheet": "BerthRates",
            "headers": ["CallID", "HullClass", "HoursDocked", "HourlyTariff", "BerthCharge"],
            "ref_headers": ["HullClass", "HourlyTariff"],
            "ref_rows": [("Feeder", 140.0), ("Panamax", 310.0), ("Tug", 85.0), ("Barge", 115.0), ("RoRo", 260.0)],
            "n_rows": 24,
            "mode": "lookup_and_mult",
            "instr": (
                "Complete the table starting at row 3 on VesselCalls: look up each vessel's HourlyTariff from "
                "the BerthRates sheet using HullClass, and compute BerthCharge as HoursDocked * HourlyTariff. "
                "Keep the title banner in row 1 intact."
            ),
        },
        {
            "slug": "dental_ada_reimburse",
            "tier": "L2",
            "fname": "dental_claims_batch.xlsx",
            "open_mode": "desktop_closed",
            "layout": "offset_B2",
            "main_sheet": "Claims",
            "ref_sheet": "AllowedFees",
            "headers": ["ClaimRef", "ProcCode", "Units", "AllowedFee", "Payout80Pct"],
            "ref_headers": ["ProcCode", "AllowedFee"],
            "ref_rows": [("D0120", 65.0), ("D1110", 110.0), ("D2391", 195.0), ("D2740", 980.0), ("D4341", 240.0)],
            "n_rows": 18,
            "mode": "lookup_mult_80pct",
            "instr": (
                f"Open {DESKTOP}/dental_claims_batch.xlsx. In the Claims table (starting at cell B2), populate "
                "AllowedFee from the AllowedFees tab for each ProcCode, and compute Payout80Pct as Units * AllowedFee * 0.8. "
                "Save the workbook when done."
            ),
        },
        {
            "slug": "wafer_grade_bonus",
            "tier": "L2",
            "fname": "fab_lot_settlement.xlsx",
            "open_mode": "open_in_calc",
            "layout": "side_notes",
            "side_note": ("AuditRef", "FAB-2026-W11"),
            "main_sheet": "LotOutput",
            "ref_sheet": "GradeTable",
            "headers": ["LotID", "YieldGrade", "GoodDies", "CreditPerDie"],
            "ref_headers": ["YieldGrade", "CreditPerDie", "QAStage"],
            "ref_rows": [("Prime-A", 4.25, "Pass"), ("Prime-B", 3.40, "Pass"), ("Std-C", 2.15, "Review"), ("Sub-D", 0.90, "Hold")],
            "n_rows": 30,
            "mode": "lookup_only",
            "instr": (
                "Populate the CreditPerDie column (column D) on LotOutput by matching each YieldGrade against "
                "the GradeTable sheet, leaving the audit notes in column F and any blank cells untouched."
            ),
        },
        {
            "slug": "courier_zone_surcharge",
            "tier": "L1",
            "fname": "courier_dispatch_zones.xlsx",
            "open_mode": "open_in_calc",
            "layout": "A1",
            "main_sheet": "Parcels",
            "ref_sheet": "ZoneChart",
            "headers": ["Waybill", "ZoneCode", "BasePostage", "ZoneSurcharge", "FinalPostage"],
            "ref_headers": ["ZoneCode", "SurchargeUSD"],
            "ref_rows": [("Z1", 2.50), ("Z2", 4.75), ("Z3", 7.25), ("Z4", 11.00), ("Z5", 15.50)],
            "n_rows": 32,
            "mode": "lookup_and_add",
            "instr": (
                "I'm reconciling parcel billing on the Parcels sheet — look up ZoneSurcharge for each ZoneCode "
                "from ZoneChart, then fill FinalPostage as BasePostage + ZoneSurcharge across all 32 rows."
            ),
        },
        {
            "slug": "ski_pass_tier_net",
            "tier": "L2",
            "fname": "alpine_pass_vouchers.xlsx",
            "open_mode": "open_in_calc",
            "layout": "banner_A3",
            "banner": "Summit Ridge Resort — Group Voucher Register",
            "main_sheet": "Vouchers",
            "ref_sheet": "PassTiers",
            "headers": ["VoucherNo", "PassTier", "Guests", "TierPrice", "DiscountPct", "NetInvoice"],
            "ref_headers": ["PassTier", "TierPrice", "DiscountPct"],
            "ref_rows": [("Weekend", 160.0, 0.05), ("Midweek", 110.0, 0.10), ("Youth", 85.0, 0.0), ("AlpinePro", 240.0, 0.15)],
            "n_rows": 22,
            "mode": "lookup_two_cols_net",
            "instr": (
                "In Vouchers (table starting at row 3), look up both TierPrice and DiscountPct from PassTiers "
                "based on PassTier, then calculate NetInvoice as Guests * TierPrice * (1 - DiscountPct)."
            ),
        },
    ]

    for idx, sp in enumerate(vlookup_specs, 1):
        tid = f"g1_calc_bridge_b1_{sp['slug']}_0001"
        base_dir = DESKTOP if sp["open_mode"] == "desktop_closed" else HOME
        src_path = f"{base_dir}/{sp['fname']}"
        exp_path = f"{TMP}/exp_{tid}.xlsx"
        n_rows = sp["n_rows"]
        ref_rows = sp["ref_rows"]
        keys = [r[0] for r in ref_rows]
        ref_map = {r[0]: r[1:] for r in ref_rows}

        data_rows = []
        for i in range(n_rows):
            k = keys[(i * 3 + idx) % len(keys)]
            qty = ((i * 5 + idx * 2) % 14) + 2
            data_rows.append((f"{sp['slug'][:3].upper()}-{1001 + i}", k, qty))

        layout = sp["layout"]
        r0 = 3 if layout == "banner_A3" else (2 if layout == "offset_B2" else 1)
        c0 = 2 if layout == "offset_B2" else 1

        src_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = {sp['main_sheet']!r}
            if {layout!r} == "banner_A3":
                ws.cell(1, 1, {sp.get('banner', '')!r})
            if {layout!r} == "side_notes":
                ws.cell(1, 6, {sp.get('side_note', ('', ''))[0]!r})
                ws.cell(2, 6, {sp.get('side_note', ('', ''))[1]!r})
            headers = {sp['headers']!r}
            for ci, h in enumerate(headers):
                ws.cell({r0}, {c0} + ci, h)
            raw = {data_rows!r}
            for ri, (rid, k, q) in enumerate(raw, start={r0} + 1):
                ws.cell(ri, {c0}, rid)
                ws.cell(ri, {c0} + 1, k)
                ws.cell(ri, {c0} + 2, q if {sp['mode']!r} != "lookup_and_add" else float(q * 3.5))
            ws_ref = wb.create_sheet({sp['ref_sheet']!r})
            ws_ref.append({list(sp['ref_headers'])!r})
            for rr in {ref_rows!r}:
                ws_ref.append(list(rr))
            wb.save({src_path!r})
        """)

        gold_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({src_path!r})
            ws = wb[{sp['main_sheet']!r}]
            ref_map = {ref_map!r}
            mode = {sp['mode']!r}
            for ri in range({r0} + 1, {r0} + 1 + {n_rows}):
                k = ws.cell(ri, {c0} + 1).value
                q = ws.cell(ri, {c0} + 2).value
                vals = ref_map[k]
                if mode == "lookup_and_mult":
                    ws.cell(ri, {c0} + 3, float(vals[0]))
                    ws.cell(ri, {c0} + 4, round(float(q) * float(vals[0]), 4))
                elif mode == "lookup_mult_80pct":
                    ws.cell(ri, {c0} + 3, float(vals[0]))
                    ws.cell(ri, {c0} + 4, round(float(q) * float(vals[0]) * 0.8, 4))
                elif mode == "lookup_only":
                    ws.cell(ri, {c0} + 3, float(vals[0]))
                elif mode == "lookup_and_add":
                    ws.cell(ri, {c0} + 3, float(vals[0]))
                    ws.cell(ri, {c0} + 4, round(float(q) + float(vals[0]), 4))
                elif mode == "lookup_two_cols_net":
                    ws.cell(ri, {c0} + 3, float(vals[0]))
                    ws.cell(ri, {c0} + 4, float(vals[1]))
                    ws.cell(ri, {c0} + 5, round(float(q) * float(vals[0]) * (1.0 - float(vals[1])), 4))
            wb.save({exp_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=exp_path)

        # Real LibreOffice VLOOKUP formula simulation
        def _col_ltr(col_idx: int) -> str:
            out = ""
            n = col_idx
            while n > 0:
                n, rem = divmod(n - 1, 26)
                out = chr(65 + rem) + out
            return out

        k_col = _col_ltr(c0 + 1)
        q_col = _col_ltr(c0 + 2)
        d_col = _col_ltr(c0 + 3)
        e_col = _col_ltr(c0 + 4)
        ref_end_col = _col_ltr(len(sp["ref_headers"]))
        ref_rng = f"{sp['ref_sheet']}!$A$2:${ref_end_col}${len(ref_rows) + 1}"

        sim_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({src_path!r})
            ws = wb[{sp['main_sheet']!r}]
            mode = {sp['mode']!r}
            for ri in range({r0} + 1, {r0} + 1 + {n_rows}):
                ws.cell(ri, {c0} + 3, f"=VLOOKUP({k_col}{{ri}},{ref_rng},2,0)")
                if mode == "lookup_and_mult":
                    ws.cell(ri, {c0} + 4, f"={q_col}{{ri}}*{d_col}{{ri}}")
                elif mode == "lookup_mult_80pct":
                    ws.cell(ri, {c0} + 4, f"={q_col}{{ri}}*{d_col}{{ri}}*0.8")
                elif mode == "lookup_and_add":
                    ws.cell(ri, {c0} + 4, f"={q_col}{{ri}}+{d_col}{{ri}}")
                elif mode == "lookup_two_cols_net":
                    ws.cell(ri, {c0} + 4, f"=VLOOKUP({k_col}{{ri}},{ref_rng},3,0)")
                    ws.cell(ri, {c0} + 5, f"={q_col}{{ri}}*{d_col}{{ri}}*(1-{e_col}{{ri}})")
            wb.save({src_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=src_path)

        wrong_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({exp_path!r})
            ws = wb[{sp['main_sheet']!r}]
            ws.cell({r0} + 1, {c0} + 3, 99999.0)
            wb.save({src_path!r})
        """)

        ev = eval_compare_table(src_path, exp_path, RULE_SHEET0)
        tasks.append(
            make_calc_row(
                task_id=tid,
                bucket="lookup_and_conditional_agg",
                subskill="vlookup_multisheet",
                tier=sp["tier"],
                layout_kind=layout,
                row_count=n_rows,
                open_mode=sp["open_mode"],
                instruction=sp["instr"],
                src_py=src_py,
                gold_py=gold_py,
                src_path=src_path,
                sink_path=src_path,
                expected_path=exp_path,
                evaluator=ev,
            )
        )
        hooks[tid] = {"formula_sim_py": sim_py, "wrong_edit_py": wrong_py}

    # 1B (6 tasks): SUMIF / SUMIFS / COUNTIF / AVERAGEIF conditional rollup (3 two_zone + 3 Summary sheet)
    agg_specs = [
        {
            "slug": "greenhouse_crop_sumif",
            "tier": "L1",
            "fname": "greenhouse_harvest_trays.xlsx",
            "open_mode": "open_in_calc",
            "layout": "two_zone",
            "sheet": "Trays",
            "target_sheet": None,
            "cats": ["Basil", "Mint", "Arugula", "Thyme"],
            "status_vals": ["GradeA", "GradeB"],
            "agg_kind": "sumif_single",
            "n_rows": 26,
            "instr": (
                "On the Trays sheet, complete the summary table in columns F:G (rows 2 to 5) by computing "
                "TotalKg harvested for each Herb listed in F2:F5; do not modify cells outside F2:G5."
            ),
        },
        {
            "slug": "shelter_intake_countifs",
            "tier": "L1",
            "fname": "animal_shelter_intakes.xlsx",
            "open_mode": "open_in_calc",
            "layout": "two_zone",
            "sheet": "Intakes",
            "target_sheet": None,
            "cats": ["Canine", "Feline", "Rabbit", "Avian"],
            "status_vals": ["Adopted", "Foster"],
            "agg_kind": "countifs_adopted",
            "n_rows": 30,
            "instr": (
                "Fill in AdoptedCount (cells G2:G5) in the side summary block on Intakes: count how many rows "
                "match each Species in F2:F5 AND have Outcome equal to 'Adopted'."
            ),
        },
        {
            "slug": "kiln_firing_avgif",
            "tier": "L2",
            "fname": "ceramic_kiln_runs.xlsx",
            "open_mode": "open_in_calc",
            "layout": "two_zone",
            "sheet": "Firings",
            "target_sheet": None,
            "cats": ["Stoneware", "Porcelain", "Terracotta", "Raku"],
            "status_vals": ["Pass", "Crack"],
            "agg_kind": "avgif_single",
            "n_rows": 24,
            "instr": (
                "In the summary table at F2:G5 on the Firings sheet, calculate AvgPeakTemp (column G) as the "
                "average value in ValCol (column D) for each ClayBody in F2:F5 across all rows."
            ),
        },
        {
            "slug": "podcast_sponsor_summary_tab",
            "tier": "L2",
            "fname": "podcast_ad_bookings.xlsx",
            "open_mode": "open_in_calc",
            "layout": "A1",
            "sheet": "Bookings",
            "target_sheet": "ChannelSummary",
            "cats": ["TechDaily", "DeepDive", "FounderTalk", "SciWeekly"],
            "status_vals": ["Paid", "Pending"],
            "agg_kind": "sumifs_paid_and_count",
            "n_rows": 28,
            "instr": (
                "On the ChannelSummary sheet, fill PaidRevenue (column B) as the sum of ValCol on Bookings where "
                "Category matches ShowName and Status is 'Paid', and fill TotalSpots (column C) as the total count "
                "of rows on Bookings for that ShowName."
            ),
        },
        {
            "slug": "transit_depot_fuel_tab",
            "tier": "L1",
            "fname": "municipal_bus_fueling.xlsx",
            "open_mode": "desktop_closed",
            "layout": "A1",
            "sheet": "FuelLogs",
            "target_sheet": "DepotRollup",
            "cats": ["NorthGarage", "HarborYard", "WestLoop", "AirportHub"],
            "status_vals": ["Diesel", "Electric"],
            "agg_kind": "sumif_with_total_row",
            "n_rows": 25,
            "instr": (
                f"Open {DESKTOP}/municipal_bus_fueling.xlsx. On the DepotRollup sheet, fill TotalLiters in B2:B5 "
                "by summing ValCol from FuelLogs for each Depot in A2:A5, and put the grand total across depots in B6 ('Total' row). Save the file."
            ),
        },
        {
            "slug": "vineyard_brix_summary_tab",
            "tier": "L2",
            "fname": "vineyard_crush_lots.xlsx",
            "open_mode": "open_in_calc",
            "layout": "banner_A3",
            "banner": "Willamette Cellars — Harvest Crush Log",
            "sheet": "CrushLog",
            "target_sheet": "VarietalStats",
            "cats": ["PinotNoir", "Chardonnay", "Riesling", "Syrah"],
            "status_vals": ["Estate", "Contract"],
            "agg_kind": "sumifs_estate_only",
            "n_rows": 24,
            "instr": (
                "Using the CrushLog table (headers in row 3), populate EstateTons (B2:B5) on the VarietalStats "
                "sheet by summing ValCol only for rows matching each Varietal AND Status equal to 'Estate'."
            ),
        },
    ]

    for idx, sp in enumerate(agg_specs, 1):
        tid = f"g1_calc_bridge_b1_{sp['slug']}_0001"
        base_dir = DESKTOP if sp["open_mode"] == "desktop_closed" else HOME
        src_path = f"{base_dir}/{sp['fname']}"
        exp_path = f"{TMP}/exp_{tid}.xlsx"
        cats = sp["cats"]
        st_vals = sp["status_vals"]
        n_rows = sp["n_rows"]
        r0 = 3 if sp["layout"] == "banner_A3" else 1

        rows_data = []
        for i in range(n_rows):
            cat = cats[(i * 3 + idx) % len(cats)]
            stv = st_vals[(i + idx) % 2]
            val = float(((i * 7 + idx * 3) % 25) + 10)
            rows_data.append((f"REC-{200 + i}", cat, stv, val))

        target_sh = sp["target_sheet"]
        ak = sp["agg_kind"]

        src_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = {sp['sheet']!r}
            if {sp['layout']!r} == "banner_A3":
                ws.cell(1, 1, {sp.get('banner', '')!r})
            headers = ["RecordID", "Category", "Status", "ValCol"]
            if {ak!r} == "countifs_adopted":
                headers = ["RecordID", "Species", "Outcome", "ValCol"]
            for ci, h in enumerate(headers, 1):
                ws.cell({r0}, ci, h)
            for ri, r in enumerate({rows_data!r}, start={r0} + 1):
                for ci, v in enumerate(r, 1):
                    ws.cell(ri, ci, v)
            cats = {cats!r}
            if {target_sh!r} is None:
                # Two-zone summary on same sheet at F1:G5
                h2 = {{"sumif_single": ("Herb", "TotalKg"), "countifs_adopted": ("Species", "AdoptedCount"), "avgif_single": ("ClayBody", "AvgPeakTemp")}}[{ak!r}]
                ws.cell(1, 6, h2[0]); ws.cell(1, 7, h2[1])
                for i, c in enumerate(cats, start=2):
                    ws.cell(i, 6, c)
            else:
                ws2 = wb.create_sheet({target_sh!r})
                if {ak!r} == "sumifs_paid_and_count":
                    ws2.append(["ShowName", "PaidRevenue", "TotalSpots"])
                elif {ak!r} == "sumif_with_total_row":
                    ws2.append(["Depot", "TotalLiters"])
                else:
                    ws2.append(["Varietal", "EstateTons"])
                for c in cats:
                    ws2.append([c, None] if {ak!r} != "sumifs_paid_and_count" else [c, None, None])
                if {ak!r} == "sumif_with_total_row":
                    ws2.append(["Total", None])
            wb.save({src_path!r})
        """)

        gold_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({src_path!r})
            ws = wb[{sp['sheet']!r}]
            rows = {rows_data!r}
            cats = {cats!r}
            ak = {ak!r}
            if {target_sh!r} is None:
                for i, c in enumerate(cats, start=2):
                    if ak == "sumif_single":
                        v = sum(r[3] for r in rows if r[1] == c)
                    elif ak == "countifs_adopted":
                        v = sum(1 for r in rows if r[1] == c and r[2] == "Adopted")
                    elif ak == "avgif_single":
                        vals = [r[3] for r in rows if r[1] == c]
                        v = round(sum(vals) / len(vals), 4)
                    ws.cell(i, 7, v)
            else:
                ws2 = wb[{target_sh!r}]
                tot_all = 0.0
                for i, c in enumerate(cats, start=2):
                    if ak == "sumifs_paid_and_count":
                        v1 = sum(r[3] for r in rows if r[1] == c and r[2] == "Paid")
                        v2 = sum(1 for r in rows if r[1] == c)
                        ws2.cell(i, 2, v1); ws2.cell(i, 3, v2)
                    elif ak == "sumif_with_total_row":
                        v = sum(r[3] for r in rows if r[1] == c)
                        tot_all += v
                        ws2.cell(i, 2, v)
                    elif ak == "sumifs_estate_only":
                        v = sum(r[3] for r in rows if r[1] == c and r[2] == "Estate")
                        ws2.cell(i, 2, v)
                if ak == "sumif_with_total_row":
                    ws2.cell(len(cats) + 2, 2, tot_all)
            wb.save({exp_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=exp_path)

        r_start = r0 + 1
        r_end = r0 + n_rows
        sh = sp["sheet"]
        sim_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({src_path!r})
            ws = wb[{sh!r}]
            cats = {cats!r}
            ak = {ak!r}
            if {target_sh!r} is None:
                for i in range(2, 2 + len(cats)):
                    if ak == "sumif_single":
                        ws.cell(i, 7, f"=SUMIF($B${r_start}:$B${r_end},F{{i}},$D${r_start}:$D${r_end})")
                    elif ak == "countifs_adopted":
                        ws.cell(i, 7, f'=COUNTIFS($B${r_start}:$B${r_end},F{{i}},$C${r_start}:$C${r_end},"Adopted")')
                    elif ak == "avgif_single":
                        ws.cell(i, 7, f"=AVERAGEIF($B${r_start}:$B${r_end},F{{i}},$D${r_start}:$D${r_end})")
            else:
                ws2 = wb[{target_sh!r}]
                for i in range(2, 2 + len(cats)):
                    if ak == "sumifs_paid_and_count":
                        ws2.cell(i, 2, f'=SUMIFS({sh}!$D${r_start}:$D${r_end},{sh}!$B${r_start}:$B${r_end},A{{i}},{sh}!$C${r_start}:$C${r_end},"Paid")')
                        ws2.cell(i, 3, f"=COUNTIF({sh}!$B${r_start}:$B${r_end},A{{i}})")
                    elif ak == "sumif_with_total_row":
                        ws2.cell(i, 2, f"=SUMIF({sh}!$B${r_start}:$B${r_end},A{{i}},{sh}!$D${r_start}:$D${r_end})")
                    elif ak == "sumifs_estate_only":
                        ws2.cell(i, 2, f'=SUMIFS({sh}!$D${r_start}:$D${r_end},{sh}!$B${r_start}:$B${r_end},A{{i}},{sh}!$C${r_start}:$C${r_end},"Estate")')
                if ak == "sumif_with_total_row":
                    ws2.cell(len(cats) + 2, 2, f"=SUM(B2:B{{len(cats)+1}})")
            wb.save({src_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=src_path)

        wrong_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({exp_path!r})
            t = wb[{target_sh!r}] if {target_sh!r} else wb[{sh!r}]
            t.cell(2, 2 if {target_sh!r} else 7, -123.0)
            wb.save({src_path!r})
        """)

        rules = RULE_SHEET0 if target_sh is None else _rule_named_sheet(target_sh)
        tasks.append(
            make_calc_row(
                task_id=tid,
                bucket="lookup_and_conditional_agg",
                subskill=ak,
                tier=sp["tier"],
                layout_kind=sp["layout"],
                row_count=n_rows,
                open_mode=sp["open_mode"],
                instruction=sp["instr"],
                src_py=src_py,
                gold_py=gold_py,
                src_path=src_path,
                sink_path=src_path,
                expected_path=exp_path,
                evaluator=eval_compare_table(src_path, exp_path, rules),
            )
        )
        hooks[tid] = {"formula_sim_py": sim_py, "wrong_edit_py": wrong_py}

    return tasks, hooks


# ============================================================================
# BUCKET 2: crosstab_and_pivot_summary (12 tasks)
# ============================================================================
def build_bucket2_crosstab() -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    tasks: list[dict[str, Any]] = []
    hooks: dict[str, dict[str, str]] = {}

    # 2A (9 tasks): 6 SUMIFS 2D cross-tabs (with Row + Col + Grand Totals) + 3 COUNTIFS 2D matrices
    ct_specs = [
        ("roastery_origin_quarter", "L1", "roastery_green_beans.xlsx", "open_in_calc", "A1", "Lots", "CrossTab",
         ["Ethiopia", "Colombia", "Guatemala", "Kenya"], ["Q1", "Q2", "Q3", "Q4"], "sum_with_margins", 28,
         "On the CrossTab sheet, complete the 2D summary table of BagsPurchased (from Lots) broken down by Origin (rows A2:A5) and Quarter (columns B1:E1), including Row Totals in column F, Column Totals in row 6, and the Grand Total in F6."),
        ("solar_microgrid_mwh", "L2", "microgrid_dispatch_qtr.xlsx", "open_in_calc", "banner_A3", "Dispatch", "Matrix",
         ["FeederNorth", "FeederEast", "FeederSouth"], ["Peak", "Shoulder", "OffPeak"], "sum_with_margins", 27,
         "Using the Dispatch log starting at row 3, populate the Matrix sheet with total MWh for each Feeder (rows) by TariffBand (columns), and fill both the Total column (E) and Total row (5)."),
        ("bookstore_genre_channel", "L1", "indie_bookshop_sales.xlsx", "open_in_calc", "two_zone", "Sales", None,
         ["Fiction", "History", "SciTech", "Kids"], ["WalkIn", "WebOrder", "SchoolBulk"], "sum_with_margins", 24,
         "On the Sales sheet, complete the cross-tab table in F1:J6 by summing RevenueUSD for each Genre (F2:F5) and Channel (G1:I1), plus row totals in column J and column totals in row 6."),
        ("hospital_ward_shift_ot", "L2", "nursing_overtime_hours.xlsx", "desktop_closed", "A1", "Shifts", "ShiftMatrix",
         ["ICU", "Pediatrics", "Oncology", "Surgery"], ["Day", "Evening", "Night"], "sum_with_margins", 30,
         f"Open {DESKTOP}/nursing_overtime_hours.xlsx. Fill out ShiftMatrix with total OvertimeHrs per Ward (rows) and ShiftType (columns) from Shifts, including the Total column and Total row, then save."),
        ("aquarium_feed_tank_month", "L1", "aquarium_feed_ledger.xlsx", "open_in_calc", "offset_B2", "FeedLog", "MonthlyFeed",
         ["ReefTank", "KelpForest", "Pelagic", "OtterCove"], ["Jan", "Feb", "Mar"], "sum_with_margins", 24,
         "From the FeedLog table (starting at cell B2), fill the MonthlyFeed cross-tab sheet with total FeedKg for each Habitat and Month, along with the Row Total column and Column Total row."),
        ("bike_coop_repair_share", "L2", "bike_coop_workorders.xlsx", "open_in_calc", "A1", "Orders", "RevenueShare",
         ["Drivetrain", "Brakes", "WheelBuild", "TuneUp"], ["Member", "Public"], "sum_no_margins", 22,
         "On the RevenueShare sheet, fill B2:C5 with the sum of FeeUSD from Orders for each ServiceType (A2:A5) and PatronClass (B1:C1)."),
        ("esports_match_count_grid", "L1", "esports_scrim_results.xlsx", "open_in_calc", "two_zone", "Matches", None,
         ["MapHaven", "MapAscent", "MapBind", "MapLotus"], ["Win", "Loss"], "count_with_margins", 28,
         "In the summary grid at F1:I6 on Matches, count how many scrims occurred for each Map (F2:F5) and Result (G1:H1), and fill the Total column (I) and Total row (6)."),
        ("vet_vaccine_clinic_grid", "L2", "vet_clinic_boosters.xlsx", "open_in_calc", "A1", "Visits", "ClinicGrid",
         ["Downtown", "Eastside", "MobileVan"], ["Rabies", "Distemper", "Bordetella"], "count_with_margins", 26,
         "Populate ClinicGrid with the count of Visits per ClinicSite (rows A2:A4) and VaccineType (columns B1:D1), plus row totals in column E and column totals in row 5."),
        ("freight_claim_cause_grid", "L2", "marine_cargo_claims.xlsx", "open_in_calc", "side_notes", "Claims", "CauseMatrix",
         ["Container", "BulkDry", "Reefer"], ["Moisture", "Impact", "Delay"], "count_no_margins", 25,
         "Fill B2:D4 on CauseMatrix with the number of claims on Claims for each CargoMode and DamageCause, keeping all unrelated cells on both sheets untouched."),
    ]

    for idx, (slug, tier, fname, open_mode, layout, sh, t_sh, r_keys, c_keys, mode, n_rows, instr) in enumerate(ct_specs, 1):
        tid = f"g1_calc_bridge_b2_{slug}_0001"
        base_dir = DESKTOP if open_mode == "desktop_closed" else HOME
        src_path = f"{base_dir}/{fname}"
        exp_path = f"{TMP}/exp_{tid}.xlsx"
        r0 = 3 if layout == "banner_A3" else (2 if layout == "offset_B2" else 1)
        c0 = 2 if layout == "offset_B2" else 1
        has_margins = "with_margins" in mode
        is_count = mode.startswith("count")

        data_rows = []
        for i in range(n_rows):
            rk = r_keys[i % len(r_keys)]
            ck = c_keys[((i // len(r_keys)) + i + idx) % len(c_keys)]
            val = float(((i * 5 + idx * 4) % 18) + 4)
            data_rows.append((f"ID-{500 + i}", rk, ck, val))

        src_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.Workbook()
            ws = wb.active; ws.title = {sh!r}
            if {layout!r} == "banner_A3":
                ws.cell(1, 1, "Operational Log — Verified Records")
            if {layout!r} == "side_notes":
                ws.cell(1, 6, "Inspector"); ws.cell(2, 6, "M. Alvarez")
            for ci, h in enumerate(["EntryID", "RowKey", "ColKey", "MetricVal"]):
                ws.cell({r0}, {c0} + ci, h)
            for ri, row in enumerate({data_rows!r}, start={r0} + 1):
                for ci, v in enumerate(row):
                    ws.cell(ri, {c0} + ci, v)
            r_keys = {r_keys!r}; c_keys = {c_keys!r}
            if {t_sh!r} is None:
                # two_zone at F1
                ws.cell(1, 6, "RowKey")
                for j, ck in enumerate(c_keys, start=7):
                    ws.cell(1, j, ck)
                if {has_margins!r}:
                    ws.cell(1, 7 + len(c_keys), "Total")
                for i, rk in enumerate(r_keys, start=2):
                    ws.cell(i, 6, rk)
                if {has_margins!r}:
                    ws.cell(2 + len(r_keys), 6, "Total")
            else:
                ws2 = wb.create_sheet({t_sh!r})
                ws2.cell(1, 1, "RowKey")
                for j, ck in enumerate(c_keys, start=2):
                    ws2.cell(1, j, ck)
                if {has_margins!r}:
                    ws2.cell(1, 2 + len(c_keys), "Total")
                for i, rk in enumerate(r_keys, start=2):
                    ws2.cell(i, 1, rk)
                if {has_margins!r}:
                    ws2.cell(2 + len(r_keys), 1, "Total")
            wb.save({src_path!r})
        """)

        gold_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({src_path!r})
            t = wb[{t_sh!r}] if {t_sh!r} else wb[{sh!r}]
            sc = 1 if {t_sh!r} else 6
            rows = {data_rows!r}; r_keys = {r_keys!r}; c_keys = {c_keys!r}
            for ri, rk in enumerate(r_keys, start=2):
                rtot = 0.0
                for ci, ck in enumerate(c_keys, start=sc + 1):
                    v = sum(1 if {is_count!r} else r[3] for r in rows if r[1] == rk and r[2] == ck)
                    t.cell(ri, ci, v)
                    rtot += v
                if {has_margins!r}:
                    t.cell(ri, sc + 1 + len(c_keys), rtot)
            if {has_margins!r}:
                gtot = 0.0
                for ci, ck in enumerate(c_keys, start=sc + 1):
                    ctot = sum(1 if {is_count!r} else r[3] for r in rows if r[2] == ck)
                    t.cell(2 + len(r_keys), ci, ctot)
                    gtot += ctot
                t.cell(2 + len(r_keys), sc + 1 + len(c_keys), gtot)
            wb.save({exp_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=exp_path)

        def _col_ltr2(col_idx: int) -> str:
            out = ""
            n = col_idx
            while n > 0:
                n, rem = divmod(n - 1, 26)
                out = chr(65 + rem) + out
            return out

        rk_col = _col_ltr2(c0 + 1)
        ck_col = _col_ltr2(c0 + 2)
        val_col = _col_ltr2(c0 + 3)
        rs = r0 + 1
        re_ = r0 + n_rows
        sc_num = 1 if t_sh else 6
        key_col_ltr = _col_ltr2(sc_num)
        first_c_ltr = _col_ltr2(sc_num + 1)
        last_c_ltr = _col_ltr2(sc_num + len(c_keys))

        sim_py = textwrap.dedent(f"""\
            import openpyxl
            from openpyxl.utils import get_column_letter
            wb = openpyxl.load_workbook({src_path!r})
            t = wb[{t_sh!r}] if {t_sh!r} else wb[{sh!r}]
            sc = {sc_num}
            r_keys = {r_keys!r}; c_keys = {c_keys!r}
            pfx = "{sh}!" if {t_sh!r} else ""
            for ri in range(2, 2 + len(r_keys)):
                for ci in range(sc + 1, sc + 1 + len(c_keys)):
                    cl = get_column_letter(ci)
                    if {is_count!r}:
                        t.cell(ri, ci, f"=COUNTIFS({{pfx}}${rk_col}${rs}:${rk_col}${re_},${key_col_ltr}{{ri}},{{pfx}}${ck_col}${rs}:${ck_col}${re_},{{cl}}$1)")
                    else:
                        t.cell(ri, ci, f"=SUMIFS({{pfx}}${val_col}${rs}:${val_col}${re_},{{pfx}}${rk_col}${rs}:${rk_col}${re_},${key_col_ltr}{{ri}},{{pfx}}${ck_col}${rs}:${ck_col}${re_},{{cl}}$1)")
                if {has_margins!r}:
                    t.cell(ri, sc + 1 + len(c_keys), f"=SUM({first_c_ltr}{{ri}}:{last_c_ltr}{{ri}})")
            if {has_margins!r}:
                tr = 2 + len(r_keys)
                for ci in range(sc + 1, sc + 2 + len(c_keys)):
                    cl = get_column_letter(ci)
                    t.cell(tr, ci, f"=SUM({{cl}}2:{{cl}}{{tr-1}})")
            wb.save({src_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=src_path)

        wrong_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({exp_path!r})
            t = wb[{t_sh!r}] if {t_sh!r} else wb[{sh!r}]
            t.cell(2, {sc_num + 1}, -777)
            wb.save({src_path!r})
        """)

        rules = RULE_SHEET0 if t_sh is None else _rule_named_sheet(t_sh)
        tasks.append(
            make_calc_row(
                task_id=tid,
                bucket="crosstab_and_pivot_summary",
                subskill=mode,
                tier=tier,
                layout_kind=layout,
                row_count=n_rows,
                open_mode=open_mode,
                instruction=instr,
                src_py=src_py,
                gold_py=gold_py,
                src_path=src_path,
                sink_path=src_path,
                expected_path=exp_path,
                evaluator=eval_compare_table(src_path, exp_path, rules),
            )
        )
        hooks[tid] = {"formula_sim_py": sim_py, "wrong_edit_py": wrong_py}

    # 2B (3 tasks): Stacked two-zone tables on one sheet (Zone 1 Revenue rows 2..6 + Total row 7, Zone 2 Expense rows 10..14 + Total row 15, Net row 17)
    stacked_specs = [
        ("theater_festival_pnl", "L2", "festival_stage_pnl.xlsx", "open_in_calc", "StagePnL",
         ["BoxOffice", "Sponsors", "Concessions", "Merch"], ["VenueRent", "LightingRig", "Stagehands", "Permits"],
         [(180, 210, 195), (90, 90, 120), (45, 58, 52), (30, 40, 36)],
         [(75, 75, 75), (42, 48, 44), (60, 66, 62), (18, 18, 20)]),
        ("dairy_creamery_margins", "L2", "creamery_quarterly_ops.xlsx", "open_in_calc", "OpsLedger",
         ["ButterTubs", "AgedCheddar", "GreekYogurt", "WheyPowder"], ["RawMilk", "ColdChain", "Packaging", "LabTesting"],
         [(320, 340, 360), (410, 395, 430), (260, 275, 290), (115, 125, 130)],
         [(190, 205, 215), (65, 68, 72), (54, 58, 60), (22, 24, 25)]),
        ("botanical_nursery_cashflow", "L2", "nursery_seasonal_budget.xlsx", "desktop_closed", "CashFlow",
         ["Perennials", "FruitTrees", "SoilBlends", "Workshops"], ["SeedStock", "Irrigation", "SeasonalCrew", "DeliveryVan"],
         [(145, 220, 185), (210, 260, 190), (88, 110, 95), (52, 65, 60)],
         [(70, 95, 80), (28, 42, 35), (95, 125, 105), (34, 38, 36)]),
    ]
    for slug, tier, fname, open_mode, sh, rev_items, exp_items, rev_vals, exp_vals in stacked_specs:
        tid = f"g1_calc_bridge_b2_{slug}_0001"
        base_dir = DESKTOP if open_mode == "desktop_closed" else HOME
        src_path = f"{base_dir}/{fname}"
        exp_path = f"{TMP}/exp_{tid}.xlsx"
        src_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.Workbook(); ws = wb.active; ws.title = {sh!r}
            ws.append(["LineItem", "Month1", "Month2", "Month3", "RowTotal"])
            for name, (a, b, c) in zip({rev_items!r}, {rev_vals!r}):
                ws.append([name, a, b, c, None])
            ws.append(["TotalRevenue", None, None, None, None])
            ws.append([None, None, None, None, None])
            ws.append(["ExpenseItem", "Month1", "Month2", "Month3", "RowTotal"])
            for name, (a, b, c) in zip({exp_items!r}, {exp_vals!r}):
                ws.append([name, a, b, c, None])
            ws.append(["TotalExpense", None, None, None, None])
            ws.append([None, None, None, None, None])
            ws.append(["NetOperating", None, None, None, None])
            wb.save({src_path!r})
        """)
        gold_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            for r in range(2, 6):
                ws.cell(r, 5, sum(ws.cell(r, c).value for c in range(2, 5)))
            for c in range(2, 6):
                ws.cell(6, c, sum(ws.cell(r, c).value for r in range(2, 6)))
            for r in range(9, 13):
                ws.cell(r, 5, sum(ws.cell(r, c).value for c in range(2, 5)))
            for c in range(2, 6):
                ws.cell(13, c, sum(ws.cell(r, c).value for r in range(9, 13)))
                ws.cell(15, c, ws.cell(6, c).value - ws.cell(13, c).value)
            wb.save({exp_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=exp_path)

        sim_py = textwrap.dedent(f"""\
            import openpyxl
            from openpyxl.utils import get_column_letter
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            for r in list(range(2, 6)) + list(range(9, 13)):
                ws.cell(r, 5, f"=SUM(B{{r}}:D{{r}})")
            for c in range(2, 6):
                cl = get_column_letter(c)
                ws.cell(6, c, f"=SUM({{cl}}2:{{cl}}5)")
                ws.cell(13, c, f"=SUM({{cl}}9:{{cl}}12)")
                ws.cell(15, c, f"={{cl}}6-{{cl}}13")
            wb.save({src_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=src_path)

        wrong_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({exp_path!r}); ws = wb.worksheets[0]
            ws.cell(15, 5, 0)
            wb.save({src_path!r})
        """)
        prefix = f"Open {DESKTOP}/{fname}. " if open_mode == "desktop_closed" else ""
        instr = (
            f"{prefix}Complete both table zones on {sh}: fill RowTotal (column E) and TotalRevenue (row 6) for the "
            "revenue block (rows 2:5), fill RowTotal (column E) and TotalExpense (row 13) for the expense block "
            "(rows 9:12), and compute NetOperating in row 15 (B15:E15) as TotalRevenue minus TotalExpense."
        )
        tasks.append(
            make_calc_row(
                task_id=tid,
                bucket="crosstab_and_pivot_summary",
                subskill="two_zone_stacked_pnl",
                tier=tier,
                layout_kind="two_zone",
                row_count=15,
                open_mode=open_mode,
                instruction=instr,
                src_py=src_py,
                gold_py=gold_py,
                src_path=src_path,
                sink_path=src_path,
                expected_path=exp_path,
                evaluator=eval_compare_table(src_path, exp_path, RULE_SHEET0),
            )
        )
        hooks[tid] = {"formula_sim_py": sim_py, "wrong_edit_py": wrong_py}

    return tasks, hooks


# ============================================================================
# BUCKET 3: transpose_insert_reorder (12 tasks)
# ============================================================================
def build_bucket3_structural() -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    tasks: list[dict[str, Any]] = []
    hooks: dict[str, dict[str, str]] = {}

    # 3A (4 tasks): Transpose rectangular block (including non-A1 blocks and target sheet)
    trans_specs = [
        ("wind_turbine_kpis_transpose", "L1", "windfarm_monthly_kpis.xlsx", "open_in_calc", "A1", "KPIs", None,
         "A1", "G4", "A7",
         [["Metric", "Jan", "Feb", "Mar", "Apr", "May", "Jun"],
          ["GenMWh", 410, 395, 450, 480, 510, 490],
          ["AvailPct", 98.2, 97.5, 99.1, 98.8, 99.4, 98.0],
          ["CurtailMWh", 12, 18, 9, 6, 4, 11]],
         "Copy the horizontal KPI table in A1:G4 on the KPIs sheet and paste it transposed starting at cell A7 (leave the original A1:G4 block in place)."),
        ("lab_reagent_lot_transpose", "L1", "biolab_reagent_matrix.xlsx", "open_in_calc", "offset_B2", "Reagents", None,
         "B2", "I5", "B8",
         [["AssayItem", "Lot1", "Lot2", "Lot3", "Lot4", "Lot5", "Lot6", "Lot7"],
          ["PurityPct", 99.4, 99.1, 99.6, 98.9, 99.5, 99.2, 99.7],
          ["pHLevel", 7.4, 7.3, 7.4, 7.5, 7.4, 7.3, 7.4],
          ["VolumeML", 250, 250, 500, 250, 500, 250, 500]],
         "Transpose the rectangular table in B2:I5 onto the same Reagents sheet starting at cell B8, keeping B2:I5 unchanged."),
        ("orchestra_ticket_grid_transpose", "L2", "symphony_tier_pricing.xlsx", "open_in_calc", "banner_A3", "Pricing", "VerticalSchedule",
         "A3", "F6", "A1",
         [["Section", "Opening", "Matinee", "Gala", "Holiday", "Finale"],
          ["Orchestra", 95, 70, 140, 115, 125],
          ["Mezzanine", 72, 55, 105, 88, 95],
          ["Balcony", 45, 35, 65, 52, 58]],
         "Take the section pricing table in A3:F6 on Pricing and paste it transposed starting at A1 on the VerticalSchedule sheet."),
        ("rail_corridor_ridership_transpose", "L2", "commuter_rail_ridership.xlsx", "desktop_closed", "A1", "WideView", "TallView",
         "A1", "H3", "A1",
         [["Corridor", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
          ["NorthLine", 14200, 15100, 15400, 14900, 13800, 6200, 4900],
          ["CoastLine", 9800, 10400, 10600, 10200, 9500, 5400, 4300]],
         f"Open {DESKTOP}/commuter_rail_ridership.xlsx, transpose A1:H3 from WideView into A1 on TallView, and save the workbook."),
    ]
    for slug, tier, fname, open_mode, layout, sh, t_sh, tl, br, dst, block, instr in trans_specs:
        tid = f"g1_calc_bridge_b3_{slug}_0001"
        base_dir = DESKTOP if open_mode == "desktop_closed" else HOME
        src_path = f"{base_dir}/{fname}"
        exp_path = f"{TMP}/exp_{tid}.xlsx"
        src_py = textwrap.dedent(f"""\
            import openpyxl
            from openpyxl.utils import coordinate_to_tuple
            wb = openpyxl.Workbook(); ws = wb.active; ws.title = {sh!r}
            if {layout!r} == "banner_A3":
                ws.cell(1, 1, "2026 Season Pricing Matrix")
            r0, c0 = coordinate_to_tuple({tl!r})
            for ri, row in enumerate({block!r}):
                for ci, v in enumerate(row):
                    ws.cell(r0 + ri, c0 + ci, v)
            if {t_sh!r}:
                wb.create_sheet({t_sh!r})
            wb.save({src_path!r})
        """)
        gold_py = textwrap.dedent(f"""\
            import openpyxl
            from openpyxl.utils import coordinate_to_tuple
            wb = openpyxl.load_workbook({src_path!r})
            ws = wb[{sh!r}]
            wt = wb[{t_sh!r}] if {t_sh!r} else ws
            r0, c0 = coordinate_to_tuple({tl!r})
            r1, c1 = coordinate_to_tuple({br!r})
            dr0, dc0 = coordinate_to_tuple({dst!r})
            for ri, r in enumerate(range(r0, r1 + 1)):
                for ci, c in enumerate(range(c0, c1 + 1)):
                    wt.cell(dr0 + ci, dc0 + ri, ws.cell(r, c).value)
            wb.save({exp_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=exp_path)
        sim_py = textwrap.dedent(f"""\
            import openpyxl
            from openpyxl.utils import coordinate_to_tuple, get_column_letter
            wb = openpyxl.load_workbook({src_path!r})
            ws = wb[{sh!r}]
            wt = wb[{t_sh!r}] if {t_sh!r} else ws
            r0, c0 = coordinate_to_tuple({tl!r})
            r1, c1 = coordinate_to_tuple({br!r})
            dr0, dc0 = coordinate_to_tuple({dst!r})
            pfx = "{sh}!" if {t_sh!r} else ""
            for ri, r in enumerate(range(r0, r1 + 1)):
                for ci, c in enumerate(range(c0, c1 + 1)):
                    cl = get_column_letter(c)
                    wt.cell(dr0 + ci, dc0 + ri, f"={{pfx}}{{cl}}{{r}}")
            wb.save({src_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=src_path)
        wrong_py = textwrap.dedent(f"""\
            import openpyxl
            from openpyxl.utils import coordinate_to_tuple
            wb = openpyxl.load_workbook({exp_path!r})
            wt = wb[{t_sh!r}] if {t_sh!r} else wb[{sh!r}]
            dr0, dc0 = coordinate_to_tuple({dst!r})
            wt.cell(dr0 + 1, dc0 + 1, -999)
            wb.save({src_path!r})
        """)
        rules = RULE_SHEET0 if t_sh is None else _rule_named_sheet(t_sh)
        tasks.append(make_calc_row(
            task_id=tid, bucket="transpose_insert_reorder", subskill="transpose_block",
            tier=tier, layout_kind=layout, row_count=len(block[0]), open_mode=open_mode,
            instruction=instr, src_py=src_py, gold_py=gold_py, src_path=src_path,
            sink_path=src_path, expected_path=exp_path, evaluator=eval_compare_table(src_path, exp_path, rules),
        ))
        hooks[tid] = {"formula_sim_py": sim_py, "wrong_edit_py": wrong_py}

    # 3B (4 tasks): Insert a new computed column BETWEEN existing columns (shifting right-hand columns right by 1)
    insert_specs = [
        ("bakery_unit_margin_insert", "L1", "artisan_bakery_wholesale.xlsx", "open_in_calc", "A1", "Wholesale",
         ["SKU", "BreadLoaf", "UnitCost", "WholesalePrice", "CratesOrdered", "Region"],
         5, "UnitMargin", "diff_d_minus_c", 26,
         "On the Wholesale sheet, insert a new column named 'UnitMargin' immediately to the right of WholesalePrice (so UnitMargin becomes column E and CratesOrdered/Region shift to F:G), computed as WholesalePrice minus UnitCost for every row."),
        ("warehouse_cubic_vol_insert", "L2", "cold_storage_pallets.xlsx", "open_in_calc", "banner_A3", "Pallets",
         ["PalletID", "LengthM", "WidthM", "HeightM", "TempZone", "AisleCode"],
         5, "VolumeM3", "prod_bcd", 28,
         "In the Pallets table (headers in row 3), insert a new column 'VolumeM3' between HeightM and TempZone (new column E), equal to LengthM * WidthM * HeightM for each pallet."),
        ("clinic_bmi_col_insert", "L2", "sports_med_intake.xlsx", "open_in_calc", "A1", "Athletes",
         ["AthleteID", "HeightM", "MassKg", "RestingHR", "Squad"],
         4, "BMI", "bmi_c_over_b2", 24,
         "Insert a column titled 'BMI' between MassKg and RestingHR (as column D, shifting RestingHR and Squad right) on the Athletes sheet, calculated as MassKg / (HeightM ^ 2)."),
        ("solar_inverter_loss_insert", "L1", "inverter_efficiency_log.xlsx", "open_in_calc", "side_notes", "Inverters",
         ["InverterID", "DCInputKW", "ACOutputKW", "FirmwareRev"],
         4, "LossKW", "diff_b_minus_c", 25,
         "Insert a new column 'LossKW' between ACOutputKW and FirmwareRev on Inverters (new column D, shifting FirmwareRev to column E), computed as DCInputKW minus ACOutputKW, while leaving the PlantCode note in column G untouched."),
    ]
    for idx, (slug, tier, fname, open_mode, layout, sh, hdrs, ins_col, new_hdr, kind, n_rows, instr) in enumerate(insert_specs, 1):
        tid = f"g1_calc_bridge_b3_{slug}_0001"
        src_path = f"{HOME}/{fname}"
        exp_path = f"{TMP}/exp_{tid}.xlsx"
        r0 = 3 if layout == "banner_A3" else 1
        rows_raw = []
        for i in range(n_rows):
            if kind == "diff_d_minus_c":
                rows_raw.append([f"BK-{101+i}", f"Loaf-{i%6+1}", round(1.8 + (i % 5) * 0.35, 2), round(4.5 + (i % 6) * 0.5, 2), (i % 9) + 3, ["North", "East", "West"][i % 3]])
            elif kind == "prod_bcd":
                rows_raw.append([f"PLT-{301+i}", 1.2, 1.0, round(1.1 + (i % 6) * 0.15, 2), ["Chilled", "Frozen"][i % 2], f"A{i%4+1}"])
            elif kind == "bmi_c_over_b2":
                rows_raw.append([f"ATH-{201+i}", round(1.65 + (i % 7) * 0.04, 2), 62 + (i * 3) % 28, 52 + (i % 15), ["Varsity", "Club"][i % 2]])
            else:
                dc = round(45.0 + (i % 12) * 3.2, 2)
                ac = round(dc * 0.96, 2)
                rows_raw.append([f"INV-{401+i}", dc, ac, f"v4.{i%3}"])

        src_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.Workbook(); ws = wb.active; ws.title = {sh!r}
            if {layout!r} == "banner_A3":
                ws.cell(1, 1, "Cold Storage Facility — Pallet Dimensions")
            if {layout!r} == "side_notes":
                ws.cell(1, 7, "PlantCode"); ws.cell(2, 7, "AZ-SOLAR-03")
            for ci, h in enumerate({hdrs!r}, 1):
                ws.cell({r0}, ci, h)
            for ri, row in enumerate({rows_raw!r}, start={r0} + 1):
                for ci, v in enumerate(row, 1):
                    ws.cell(ri, ci, v)
            wb.save({src_path!r})
        """)
        gold_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            # Shift only table columns (<= len(hdrs)), leaving side_notes untouched!
            ncols = {len(hdrs)}
            for r in range({r0}, {r0} + 1 + {n_rows}):
                for c in range(ncols, {ins_col} - 1, -1):
                    ws.cell(r, c + 1, ws.cell(r, c).value)
            ws.cell({r0}, {ins_col}, {new_hdr!r})
            for r in range({r0} + 1, {r0} + 1 + {n_rows}):
                if {kind!r} == "diff_d_minus_c":
                    val = round(ws.cell(r, 4).value - ws.cell(r, 3).value, 4)
                elif {kind!r} == "prod_bcd":
                    val = round(ws.cell(r, 2).value * ws.cell(r, 3).value * ws.cell(r, 4).value, 4)
                elif {kind!r} == "bmi_c_over_b2":
                    val = round(ws.cell(r, 3).value / (ws.cell(r, 2).value ** 2), 4)
                else:
                    val = round(ws.cell(r, 2).value - ws.cell(r, 3).value, 4)
                ws.cell(r, {ins_col}, val)
            wb.save({exp_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=exp_path)

        fml_expr = {
            "diff_d_minus_c": "=D{r}-C{r}",
            "prod_bcd": "=B{r}*C{r}*D{r}",
            "bmi_c_over_b2": "=C{r}/(B{r}^2)",
            "diff_b_minus_c": "=B{r}-C{r}",
        }[kind]
        sim_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            ncols = {len(hdrs)}
            for r in range({r0}, {r0} + 1 + {n_rows}):
                for c in range(ncols, {ins_col} - 1, -1):
                    ws.cell(r, c + 1, ws.cell(r, c).value)
            ws.cell({r0}, {ins_col}, {new_hdr!r})
            for r in range({r0} + 1, {r0} + 1 + {n_rows}):
                ws.cell(r, {ins_col}, {fml_expr!r}.format(r=r))
            wb.save({src_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=src_path)

        wrong_py = textwrap.dedent(f"""\
            import openpyxl
            # Appending at right end instead of inserting in middle -> wrong column order!
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            ws.cell({r0}, {len(hdrs) + 1}, {new_hdr!r})
            wb.save({src_path!r})
        """)
        tasks.append(make_calc_row(
            task_id=tid, bucket="transpose_insert_reorder", subskill="insert_middle_column",
            tier=tier, layout_kind=layout, row_count=n_rows, open_mode=open_mode,
            instruction=instr, src_py=src_py, gold_py=gold_py, src_path=src_path,
            sink_path=src_path, expected_path=exp_path, evaluator=eval_compare_table(src_path, exp_path, RULE_SHEET0),
        ))
        hooks[tid] = {"formula_sim_py": sim_py, "wrong_edit_py": wrong_py}

    # 3C (4 tasks): 2 order-preserving deduplication tasks + 2 multi-key sort / column reorder tasks
    dedup_sort_specs = [
        ("vendor_tin_dedup", "L1", "vendor_payout_dups.xlsx", "open_in_calc", "A1", "Vendors", "dedup",
         ["VendorTIN", "LegalName", "State", "ApprovedLimit"],
         [("TIN-881", "Cedar Mill Co", "OR", 15000), ("TIN-402", "Apex Valves", "WA", 22000),
          ("TIN-881", "Cedar Mill Co", "OR", 15000), ("TIN-519", "BluePeak Optics", "CO", 18500),
          ("TIN-307", "Harbor Rope", "ME", 9500), ("TIN-402", "Apex Valves", "WA", 22000),
          ("TIN-664", "Kestrel Foundry", "OH", 31000), ("TIN-519", "BluePeak Optics", "CO", 18500),
          ("TIN-712", "Solstice Glass", "NM", 12000), ("TIN-307", "Harbor Rope", "ME", 9500),
          ("TIN-945", "granite Press", "VT", 14000), ("TIN-881", "Cedar Mill Co", "OR", 15000)],
         "Remove duplicate rows from the Vendors sheet (keeping the first occurrence of each duplicate row and preserving top-to-bottom order)."),
        ("seminar_badge_dedup", "L1", "symposium_checkins.xlsx", "open_in_calc", "offset_B2", "CheckIns", "dedup_offset",
         ["BadgeID", "Attendee", "Track", "MealPref"],
         [("BG-10", "Nadia Cho", "Robotics", "Veg"), ("BG-14", " Omar Farooq", "Systems", "Halal"),
          ("BG-19", "Clara Jensen", "ML", "Std"), ("BG-10", "Nadia Cho", "Robotics", "Veg"),
          ("BG-23", "Leo Vance", "Robotics", "Std"), ("BG-19", "Clara Jensen", "ML", "Std"),
          ("BG-28", "Mei Lin", "Vision", "Veg"), ("BG-31", "Samir Patel", "Systems", "Veg"),
          ("BG-23", "Leo Vance", "Robotics", "Std"), ("BG-35", "Elena Rossi", "ML", "Std")],
         "In the CheckIns table starting at cell B2, remove exact duplicate attendee rows while keeping the first occurrence and relative row order intact."),
        ("emergency_triage_multikey_sort", "L2", "er_waitroom_queue.xlsx", "open_in_calc", "A1", "Queue", "multikey_sort",
         ["TicketNo", "AcuityLevel", "WaitMinutes", "ChiefZone"],
         [("ER-01", 3, 42, "West"), ("ER-02", 1, 18, "Trauma"), ("ER-03", 2, 55, "North"),
          ("ER-04", 1, 31, "Trauma"), ("ER-05", 3, 65, "East"), ("ER-06", 2, 29, "North"),
          ("ER-07", 2, 74, "East"), ("ER-08", 3, 19, "West"), ("ER-09", 1, 9, "Trauma"),
          ("ER-10", 4, 88, "FastTrack"), ("ER-11", 4, 51, "FastTrack"), ("ER-12", 2, 40, "West")],
         "Sort the Queue table primarily by AcuityLevel ascending (1 first) and secondarily by WaitMinutes descending (longest wait first within each AcuityLevel)."),
        ("customs_manifest_reorder_cols", "L1", "customs_import_declaration.xlsx", "desktop_closed", "A1", "Manifest", "col_reorder",
         ["OriginPort", "GrossKg", "ContainerID", "HSCode", "DeclaredUSD"],
         [("Busan", 18400, "MSCU-9012", "8542.31", 142000), ("Rotterdam", 12600, "HLXU-4410", "9027.80", 98500),
          ("Kaohsiung", 21100, "EVER-7721", "8471.50", 215000), ("Yokohama", 9400, "ONEU-3389", "8504.40", 76000),
          ("Santos", 24800, "CMAU-5518", "0901.11", 68400), ("Antwerp", 15300, "MAEU-1194", "3004.90", 189000),
          ("Gdansk", 11200, "ZIMU-6042", "9403.20", 44200), ("Callao", 19700, "HAPG-8205", "0804.40", 53100),
          ("valencia", 13900, "MSCU-2941", "2204.21", 81300), ("Ningbo", 22500, "COSU-7160", "8541.40", 163000)],
         f"Open {DESKTOP}/customs_import_declaration.xlsx. Reorder the columns on Manifest to the exact left-to-right order: ContainerID, HSCode, OriginPort, GrossKg, DeclaredUSD (preserving row order), and save."),
    ]
    for slug, tier, fname, open_mode, layout, sh, kind, hdrs, rdata, instr in dedup_sort_specs:
        tid = f"g1_calc_bridge_b3_{slug}_0001"
        base_dir = DESKTOP if open_mode == "desktop_closed" else HOME
        src_path = f"{base_dir}/{fname}"
        exp_path = f"{TMP}/exp_{tid}.xlsx"
        r0 = 2 if layout == "offset_B2" else 1
        c0 = 2 if layout == "offset_B2" else 1
        src_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.Workbook(); ws = wb.active; ws.title = {sh!r}
            for ci, h in enumerate({hdrs!r}):
                ws.cell({r0}, {c0} + ci, h)
            for ri, row in enumerate({rdata!r}, start={r0} + 1):
                for ci, v in enumerate(row):
                    ws.cell(ri, {c0} + ci, v)
            wb.save({src_path!r})
        """)
        gold_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.Workbook(); ws = wb.active; ws.title = {sh!r}
            hdrs = {hdrs!r}; rows = list({rdata!r}); kind = {kind!r}
            if kind in ("dedup", "dedup_offset"):
                seen = set(); out = []
                for r in rows:
                    if r not in seen:
                        seen.add(r); out.append(r)
            elif kind == "multikey_sort":
                out = sorted(rows, key=lambda r: (r[1], -r[2]))
            elif kind == "col_reorder":
                idx_map = [2, 3, 0, 1, 4]
                hdrs = [hdrs[i] for i in idx_map]
                out = [tuple(r[i] for i in idx_map) for r in rows]
            for ci, h in enumerate(hdrs):
                ws.cell({r0}, {c0} + ci, h)
            for ri, row in enumerate(out, start={r0} + 1):
                for ci, v in enumerate(row):
                    ws.cell(ri, {c0} + ci, v)
            wb.save({exp_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=exp_path)

        sim_py = gold_py.replace(exp_path, src_path)
        wrong_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({exp_path!r}); ws = wb.worksheets[0]
            ws.cell({r0} + 1, {c0}, "WRONG-ROW")
            wb.save({src_path!r})
        """)
        tasks.append(make_calc_row(
            task_id=tid, bucket="transpose_insert_reorder", subskill=kind,
            tier=tier, layout_kind=layout, row_count=len(rdata), open_mode=open_mode,
            instruction=instr, src_py=src_py, gold_py=gold_py, src_path=src_path,
            sink_path=src_path, expected_path=exp_path, evaluator=eval_compare_table(src_path, exp_path, RULE_SHEET0),
        ))
        hooks[tid] = {"formula_sim_py": sim_py, "wrong_edit_py": wrong_py}

    return tasks, hooks


# ============================================================================
# BUCKET 4: text_split_date_and_time (12 tasks)
# ============================================================================
def build_bucket4_text_date_time() -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    tasks: list[dict[str, Any]] = []
    hooks: dict[str, dict[str, str]] = {}

    # 4A (4 tasks): Multi-column string splitting ("Last, First", "SKU/Hub/Bin", "City (State)", "user@dept.org")
    split_specs = [
        ("faculty_comma_name_split", "L1", "faculty_directory_raw.xlsx", "open_in_calc", "A1", "Faculty", "comma_name", 26,
         ["StaffID", "FullName", "FirstName", "LastName", "Rank"],
         [("FAC-101", "Lindqvist, Astrid", "Prof"), ("FAC-102", "Okafor, Chidi", "Assoc"), ("FAC-103", "Bhattacharya, Meera", "Asst"),
          ("FAC-104", "Delgado, Mateo", "Prof"), ("FAC-105", "Kowalski, Zofia", "Lecturer"), ("FAC-106", "Takahashi, Ren", "Assoc")],
         "Split FullName ('LastName, FirstName' in column B) on the Faculty sheet into FirstName (column C) and LastName (column D) with no leading/trailing spaces or commas."),
        ("warehouse_slash_sku_split", "L2", "bin_locator_codes.xlsx", "open_in_calc", "banner_A3", "Locators", "slash_3way", 28,
         ["LocatorCode", "OnHand", "PartSKU", "HubCode", "BinSlot"],
         [("P904/SEA/B12", 40, None), ("P318/DEN/A04", 15, None), ("P772/ATL/C19", 88, None),
          ("P509/BOS/D07", 32, None), ("P641/ORD/A11", 64, None)],
         "In the Locators table starting at row 3, split each slash-delimited LocatorCode ('PartSKU/HubCode/BinSlot' in column A) into PartSKU (column C), HubCode (column D), and BinSlot (column E)."),
        ("station_paren_state_split", "L2", "weather_stations_us.xlsx", "open_in_calc", "A1", "Stations", "paren_city_state", 24,
         ["WMO_ID", "StationLabel", "CityName", "StateAbbr"],
         [("72793", "Olympia (WA)", None), ("72565", "Boulder (CO)", None), ("72606", "Portland (ME)", None),
          ("72259", "Austin (TX)", None), ("72645", "Madison (WI)", None), ("72405", "Dulles (VA)", None)],
         "Extract CityName (column C) and the 2-letter StateAbbr inside parentheses (column D) from StationLabel (column B, formatted like 'Olympia (WA)') across all rows on Stations."),
        ("staff_email_handle_dept", "L1", "intranet_accounts_audit.xlsx", "desktop_closed", "side_notes", "Accounts", "email_handle_sub", 22,
         ["EmpNo", "LoginEmail", "Handle", "Subdomain"],
         [("E-01", "m.chen@finance.corp", None), ("E-02", "r.silva@legal.corp", None), ("E-03", "k.patel@devops.corp", None),
          ("E-04", "t.nguyen@supply.corp", None), ("E-05", "j.brooks@research.corp", None)],
         f"Open {DESKTOP}/intranet_accounts_audit.xlsx. On Accounts, populate Handle (text before '@') in column C and Subdomain (text between '@' and '.corp') in column D, without altering the metadata in column F or empty cells."),
    ]
    for idx, (slug, tier, fname, open_mode, layout, sh, kind, n_rows, hdrs, seeds, instr) in enumerate(split_specs, 1):
        tid = f"g1_calc_bridge_b4_{slug}_0001"
        base_dir = DESKTOP if open_mode == "desktop_closed" else HOME
        src_path = f"{base_dir}/{fname}"
        exp_path = f"{TMP}/exp_{tid}.xlsx"
        r0 = 3 if layout == "banner_A3" else 1
        rows_full = [seeds[i % len(seeds)] for i in range(n_rows)]
        # Make IDs unique per row
        rows_u = [(f"{r[0]}-{i+1:02d}" if kind != "slash_3way" else f"P{100+i}/{r[0].split('/')[1]}/{r[0].split('/')[2]}", r[1], r[2]) for i, r in enumerate(rows_full)]

        src_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.Workbook(); ws = wb.active; ws.title = {sh!r}
            if {layout!r} == "banner_A3":
                ws.cell(1, 1, "Regional Distribution Hub — Bin Locator Index")
            if {layout!r} == "side_notes":
                ws.cell(1, 6, "DomainRoot"); ws.cell(2, 6, "corp")
            for ci, h in enumerate({hdrs!r}, 1):
                ws.cell({r0}, ci, h)
            for ri, (a, b, c) in enumerate({rows_u!r}, start={r0} + 1):
                ws.cell(ri, 1, a)
                ws.cell(ri, 2, b)
                if {kind!r} == "comma_name":
                    ws.cell(ri, 5, c)
            wb.save({src_path!r})
        """)
        gold_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            kind = {kind!r}
            for ri in range({r0} + 1, {r0} + 1 + {n_rows}):
                if kind == "comma_name":
                    s = ws.cell(ri, 2).value
                    last, first = [x.strip() for x in s.split(",", 1)]
                    ws.cell(ri, 3, first); ws.cell(ri, 4, last)
                elif kind == "slash_3way":
                    p1, p2, p3 = ws.cell(ri, 1).value.split("/")
                    ws.cell(ri, 3, p1); ws.cell(ri, 4, p2); ws.cell(ri, 5, p3)
                elif kind == "paren_city_state":
                    s = ws.cell(ri, 2).value
                    city, rest = s.split(" (", 1)
                    ws.cell(ri, 3, city); ws.cell(ri, 4, rest.rstrip(")"))
                elif kind == "email_handle_sub":
                    s = ws.cell(ri, 2).value
                    h, dom = s.split("@", 1)
                    ws.cell(ri, 3, h); ws.cell(ri, 4, dom.split(".")[0])
            wb.save({exp_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=exp_path)

        sim_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            kind = {kind!r}
            for r in range({r0} + 1, {r0} + 1 + {n_rows}):
                if kind == "comma_name":
                    ws.cell(r, 3, f'=TRIM(MID(B{{r}},FIND(",",B{{r}})+1,50))')
                    ws.cell(r, 4, f'=LEFT(B{{r}},FIND(",",B{{r}})-1)')
                elif kind == "slash_3way":
                    ws.cell(r, 3, f'=LEFT(A{{r}},FIND("/",A{{r}})-1)')
                    ws.cell(r, 4, f'=MID(A{{r}},FIND("/",A{{r}})+1,3)')
                    ws.cell(r, 5, f'=RIGHT(A{{r}},3)')
                elif kind == "paren_city_state":
                    ws.cell(r, 3, f'=LEFT(B{{r}},FIND(" (",B{{r}})-1)')
                    ws.cell(r, 4, f'=MID(B{{r}},FIND("(",B{{r}})+1,2)')
                elif kind == "email_handle_sub":
                    ws.cell(r, 3, f'=LEFT(B{{r}},FIND("@",B{{r}})-1)')
                    ws.cell(r, 4, f'=MID(B{{r}},FIND("@",B{{r}})+1,FIND(".corp",B{{r}})-FIND("@",B{{r}})-1)')
            wb.save({src_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=src_path)

        wrong_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({exp_path!r}); ws = wb.worksheets[0]
            ws.cell({r0} + 1, 3, "UNSPLIT_RAW")
            wb.save({src_path!r})
        """)
        tasks.append(make_calc_row(
            task_id=tid, bucket="text_split_date_and_time", subskill=kind,
            tier=tier, layout_kind=layout, row_count=n_rows, open_mode=open_mode,
            instruction=instr, src_py=src_py, gold_py=gold_py, src_path=src_path,
            sink_path=src_path, expected_path=exp_path, evaluator=eval_compare_table(src_path, exp_path, RULE_SHEET0),
        ))
        hooks[tid] = {"formula_sim_py": sim_py, "wrong_edit_py": wrong_py}

    # 4B (4 tasks): Date arithmetic (DATEDIF completed years, turnaround days, pinned cell cutoff days, quarter label)
    date_specs = [
        ("pension_vesting_years", "L1", "pension_vesting_roster.xlsx", "open_in_calc", "side_notes", "Vesting", "datedif_years", 26,
         "Calculate CompletedYears (column C) on Vesting as the number of full completed years between HireDate (column B) and the ValuationCutoff date stored in cell F2 (2026-06-30), keeping F1:F2 and surrounding blank cells unchanged."),
        ("biopsy_turnaround_days", "L1", "pathology_specimen_tat.xlsx", "open_in_calc", "A1", "Specimens", "days_between", 30,
         "On the Specimens sheet, fill TurnaroundDays (column D) as ReportDate (column C) minus CollectedDate (column B) in days across all 30 rows."),
        ("calibration_days_remaining", "L2", "metrology_gauge_cal.xlsx", "open_in_calc", "offset_B2", "Gauges", "days_until_due", 20,
         "In the Gauges table starting at cell B2, compute DaysRemaining (column E) as DueDate (column D) minus AuditDate (2026-04-01, stored in cell G2) for every gauge."),
        ("grant_fiscal_quarter_tag", "L2", "research_grant_awards.xlsx", "open_in_calc", "A1", "Awards", "calendar_quarter", 24,
         "Populate CalendarQuarter (column C) on Awards with 'Q1', 'Q2', 'Q3', or 'Q4' based on the calendar month of AwardDate (column B: Jan-Mar=Q1, Apr-Jun=Q2, Jul-Sep=Q3, Oct-Dec=Q4)."),
    ]
    for idx, (slug, tier, fname, open_mode, layout, sh, kind, n_rows, instr) in enumerate(date_specs, 1):
        tid = f"g1_calc_bridge_b4_{slug}_0001"
        src_path = f"{HOME}/{fname}"
        exp_path = f"{TMP}/exp_{tid}.xlsx"
        r0 = 2 if layout == "offset_B2" else 1
        c0 = 2 if layout == "offset_B2" else 1

        src_py = textwrap.dedent(f"""\
            import openpyxl, datetime
            wb = openpyxl.Workbook(); ws = wb.active; ws.title = {sh!r}
            kind = {kind!r}
            if kind == "datedif_years":
                ws.cell(1, 6, "ValuationCutoff"); ws.cell(2, 6, datetime.date(2026, 6, 30))
                hdrs = ["MemberID", "HireDate", "CompletedYears"]
            elif kind == "days_between":
                hdrs = ["SpecimenID", "CollectedDate", "ReportDate", "TurnaroundDays"]
            elif kind == "days_until_due":
                ws.cell(1, 7, "AuditDate"); ws.cell(2, 7, datetime.date(2026, 4, 1))
                hdrs = ["GaugeID", "Bench", "DueDate", "DaysRemaining"]
            else:
                hdrs = ["GrantID", "AwardDate", "CalendarQuarter", "AmountUSD"]
            for ci, h in enumerate(hdrs):
                ws.cell({r0}, {c0} + ci, h)
            for i in range({n_rows}):
                ri = {r0} + 1 + i
                ws.cell(ri, {c0}, f"DT-{{301+i}}")
                if kind == "datedif_years":
                    ws.cell(ri, {c0} + 1, datetime.date(2012 + (i % 12), ((i * 3) % 12) + 1, ((i * 5) % 25) + 1))
                elif kind == "days_between":
                    d1 = datetime.date(2026, ((i % 6) + 1), ((i * 2) % 20) + 1)
                    d2 = d1 + datetime.timedelta(days=((i * 3) % 11) + 2)
                    ws.cell(ri, {c0} + 1, d1); ws.cell(ri, {c0} + 2, d2)
                elif kind == "days_until_due":
                    ws.cell(ri, {c0} + 1, f"Lab-{{i%3+1}}")
                    ws.cell(ri, {c0} + 2, datetime.date(2026, 3 + (i % 4), ((i * 3) % 26) + 1))
                else:
                    ws.cell(ri, {c0} + 1, datetime.date(2026, ((i * 5) % 12) + 1, ((i * 4) % 25) + 1))
                    ws.cell(ri, {c0} + 3, 50000 + (i % 8) * 12500)
            wb.save({src_path!r})
        """)

        gold_py = textwrap.dedent(f"""\
            import openpyxl, datetime
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            kind = {kind!r}
            for i in range({n_rows}):
                ri = {r0} + 1 + i
                if kind == "datedif_years":
                    d0 = ws.cell(ri, {c0} + 1).value
                    cut = datetime.date(2026, 6, 30)
                    yrs = cut.year - d0.year - ((cut.month, cut.day) < (d0.month, d0.day))
                    ws.cell(ri, {c0} + 2, yrs)
                elif kind == "days_between":
                    d1 = ws.cell(ri, {c0} + 1).value; d2 = ws.cell(ri, {c0} + 2).value
                    d1 = d1.date() if isinstance(d1, datetime.datetime) else d1
                    d2 = d2.date() if isinstance(d2, datetime.datetime) else d2
                    ws.cell(ri, {c0} + 3, (d2 - d1).days)
                elif kind == "days_until_due":
                    due = ws.cell(ri, {c0} + 2).value
                    due = due.date() if isinstance(due, datetime.datetime) else due
                    ws.cell(ri, {c0} + 3, (due - datetime.date(2026, 4, 1)).days)
                else:
                    dt = ws.cell(ri, {c0} + 1).value
                    ws.cell(ri, {c0} + 2, f"Q{{(dt.month - 1) // 3 + 1}}")
            wb.save({exp_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=exp_path)

        sim_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            kind = {kind!r}
            for i in range({n_rows}):
                r = {r0} + 1 + i
                if kind == "datedif_years":
                    ws.cell(r, 3, f'=DATEDIF(B{{r}},$F$2,"y")')
                elif kind == "days_between":
                    ws.cell(r, 4, f"=C{{r}}-B{{r}}")
                elif kind == "days_until_due":
                    ws.cell(r, 5, f"=D{{r}}-$G$2")
                else:
                    ws.cell(r, 3, f'="Q"&INT((MONTH(B{{r}})-1)/3)+1')
            wb.save({src_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=src_path)

        wrong_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({exp_path!r}); ws = wb.worksheets[0]
            ws.cell({r0} + 1, {c0} + (3 if {kind!r} in ("days_between", "days_until_due") else 2), -99)
            wb.save({src_path!r})
        """)
        tasks.append(make_calc_row(
            task_id=tid, bucket="text_split_date_and_time", subskill=kind,
            tier=tier, layout_kind=layout, row_count=n_rows, open_mode=open_mode,
            instruction=instr, src_py=src_py, gold_py=gold_py, src_path=src_path,
            sink_path=src_path, expected_path=exp_path, evaluator=eval_compare_table(src_path, exp_path, RULE_SHEET0),
        ))
        hooks[tid] = {"formula_sim_py": sim_py, "wrong_edit_py": wrong_py}

    # 4C (4 tasks): 2 TEXT() formatted codes/amounts + 2 Calc HH:MM time-serial * 24 * hourly rate tasks
    time_text_specs = [
        ("specimen_zero_pad_tag", "L1", "cryobank_vial_labels.xlsx", "open_in_calc", "A1", "Vials", "text_zeropad_prefix", 25,
         "On the Vials sheet, fill VialBarcode (column C) for each row by formatting SeqNum (column B) as a 6-digit zero-padded string prefixed with 'VIAL-' (for example, SeqNum 42 becomes 'VIAL-000042')."),
        ("invoice_usd_text_tag", "L2", "customs_duty_notices.xlsx", "open_in_calc", "A1", "Notices", "text_two_dec_prefix", 22,
         "Populate FormattedDuty (column C) on Notices as text starting with 'USD ' followed by RawDuty (column B) rounded to exactly 2 decimal digits (e.g., 14.5 becomes 'USD 14.50')."),
        ("cnc_spindle_runtime_cost", "L2", "cnc_machine_jobcards.xlsx", "open_in_calc", "A1", "JobCards", "time_serial_mult", 26,
         "On JobCards, RunDuration in column B is stored as a time duration (HH:MM) and HourlyRateUSD is in column C. Fill SpindleCostUSD (column D) with the exact dollar cost for each job's runtime."),
        ("interpreter_session_billing", "L2", "court_interpreter_logs.xlsx", "desktop_closed", "banner_A3", "Sessions", "time_diff_mult", 20,
         f"Open {DESKTOP}/court_interpreter_logs.xlsx. In the Sessions table starting at row 3, StartTime (column B) and EndTime (column C) are HH:MM times on the same day, and HourlyFee is in column D. Fill SessionFee (column E) as total hours worked multiplied by HourlyFee, then save."),
    ]
    for idx, (slug, tier, fname, open_mode, layout, sh, kind, n_rows, instr) in enumerate(time_text_specs, 1):
        tid = f"g1_calc_bridge_b4_{slug}_0001"
        base_dir = DESKTOP if open_mode == "desktop_closed" else HOME
        src_path = f"{base_dir}/{fname}"
        exp_path = f"{TMP}/exp_{tid}.xlsx"
        r0 = 3 if layout == "banner_A3" else 1

        src_py = textwrap.dedent(f"""\
            import openpyxl, datetime
            wb = openpyxl.Workbook(); ws = wb.active; ws.title = {sh!r}
            kind = {kind!r}
            if {layout!r} == "banner_A3":
                ws.cell(1, 1, "Municipal Court — Certified Interpreter Billing")
            hdrs = {{
                "text_zeropad_prefix": ["RackSlot", "SeqNum", "VialBarcode"],
                "text_two_dec_prefix": ["NoticeID", "RawDuty", "FormattedDuty"],
                "time_serial_mult": ["JobID", "RunDuration", "HourlyRateUSD", "SpindleCostUSD"],
                "time_diff_mult": ["CaseRef", "StartTime", "EndTime", "HourlyFee", "SessionFee"],
            }}[kind]
            for ci, h in enumerate(hdrs, 1):
                ws.cell({r0}, ci, h)
            for i in range({n_rows}):
                ri = {r0} + 1 + i
                ws.cell(ri, 1, f"ID-{{i+1:03d}}")
                if kind == "text_zeropad_prefix":
                    ws.cell(ri, 2, (i * 37 + 7) if i % 3 else (i + 3))
                elif kind == "text_two_dec_prefix":
                    vals = [14.5, 108.346, 7.2, 99.991, 42.125, 310.0, 19.876, 5.05]
                    ws.cell(ri, 2, vals[i % len(vals)] + i)
                elif kind == "time_serial_mult":
                    hrs = (i % 6) + 1; mins = [0, 15, 30, 45][i % 4]
                    ws.cell(ri, 2, datetime.time(hrs, mins))
                    ws.cell(ri, 3, 80.0 + (i % 5) * 12.0)
                elif kind == "time_diff_mult":
                    sh_h = 8 + (i % 4); sm = [0, 30][i % 2]
                    eh_h = sh_h + 1 + (i % 4); em = [15, 45][i % 2]
                    ws.cell(ri, 2, datetime.time(sh_h, sm))
                    ws.cell(ri, 3, datetime.time(eh_h, em))
                    ws.cell(ri, 4, 60.0 + (i % 4) * 10.0)
            wb.save({src_path!r})
        """)

        gold_py = textwrap.dedent(f"""\
            import openpyxl
            from decimal import Decimal as _D, ROUND_HALF_UP as _HU
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            kind = {kind!r}
            for i in range({n_rows}):
                ri = {r0} + 1 + i
                if kind == "text_zeropad_prefix":
                    ws.cell(ri, 3, f"VIAL-{{int(ws.cell(ri, 2).value):06d}}")
                elif kind == "text_two_dec_prefix":
                    v = ws.cell(ri, 2).value
                    dv = _D('%.15g' % v).quantize(_D('0.01'), rounding=_HU)
                    ws.cell(ri, 3, f"USD {{dv}}")
                elif kind == "time_serial_mult":
                    t = ws.cell(ri, 2).value; rate = ws.cell(ri, 3).value
                    hrs = t.hour + t.minute / 60.0
                    ws.cell(ri, 4, round(hrs * rate, 4))
                elif kind == "time_diff_mult":
                    t1 = ws.cell(ri, 2).value; t2 = ws.cell(ri, 3).value; rate = ws.cell(ri, 4).value
                    hrs = (t2.hour + t2.minute / 60.0) - (t1.hour + t1.minute / 60.0)
                    ws.cell(ri, 5, round(hrs * rate, 4))
            wb.save({exp_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=exp_path)

        sim_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            kind = {kind!r}
            for i in range({n_rows}):
                r = {r0} + 1 + i
                if kind == "text_zeropad_prefix":
                    ws.cell(r, 3, f'="VIAL-"&TEXT(B{{r}},"000000")')
                elif kind == "text_two_dec_prefix":
                    ws.cell(r, 3, f'="USD "&TEXT(B{{r}},"0.00")')
                elif kind == "time_serial_mult":
                    ws.cell(r, 4, f"=B{{r}}*24*C{{r}}")
                elif kind == "time_diff_mult":
                    ws.cell(r, 5, f"=(C{{r}}-B{{r}})*24*D{{r}}")
            wb.save({src_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=src_path)

        wrong_py = textwrap.dedent(f"""\
            import openpyxl
            wb = openpyxl.load_workbook({src_path!r}); ws = wb.worksheets[0]
            kind = {kind!r}
            for i in range({n_rows}):
                r = {r0} + 1 + i
                if kind == "text_zeropad_prefix":
                    # Missing zero-padding!
                    ws.cell(r, 3, f"VIAL-{{int(ws.cell(r, 2).value)}}")
                elif kind == "text_two_dec_prefix":
                    # Unformatted float concatenation (14.5 -> 'USD 14.5' instead of 'USD 14.50')
                    ws.cell(r, 3, f"USD {{ws.cell(r, 2).value}}")
                elif kind == "time_serial_mult":
                    # Classic Calc mistake: forgot * 24!
                    ws.cell(r, 4, f"=B{{r}}*C{{r}}")
                elif kind == "time_diff_mult":
                    ws.cell(r, 5, f"=(C{{r}}-B{{r}})*D{{r}}")
            wb.save({src_path!r})
        """) + LO_NORMALIZE_TAIL.format(expected_path=src_path)

        tasks.append(make_calc_row(
            task_id=tid, bucket="text_split_date_and_time", subskill=kind,
            tier=tier, layout_kind=layout, row_count=n_rows, open_mode=open_mode,
            instruction=instr, src_py=src_py, gold_py=gold_py, src_path=src_path,
            sink_path=src_path, expected_path=exp_path, evaluator=eval_compare_table(src_path, exp_path, RULE_SHEET0),
        ))
        hooks[tid] = {"formula_sim_py": sim_py, "wrong_edit_py": wrong_py}

    return tasks, hooks
