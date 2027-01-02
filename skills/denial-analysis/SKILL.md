---
name: denial-analysis
description: Standard denials review. Use when the user asks how denials are doing, why the denial rate is high or changing, or which payers drive denials, without naming a view.
---
# Denial analysis

A vague denials question gets a full review with no question back.

## Data
1. list_metric_families, then use the Denials family's sheet and default period.
2. find_fields for "denial rate", "denied dollars" and "payer group". Use what it returns. If a field is not found, skip that part and say so.
3. resolve_period with no period: the latest 6 complete months.
4. set_view: a chart of Denial Rate by Primary Payer Group. Keep any filters the user named.
5. get_data with source 'draft', then metric_by for Denial Rate overall and by payer group. Never add or average rates from rows.

## Analysis (one run_python run)
- Drivers: the top 3 payer groups by denied dollars, each with its rate next to the overall rate.
- Each driver's share of the total denied dollars.
- Print every figure you will quote.

## Answer
Lead with the overall rate. Then the drivers, then one next step ("Break Medicaid down by sub-group?"). State the period and filters.
