# Hidden test set

`test_input.csv` contains the hidden test records for the leaderboard. You must predict every row.

## What is in the file

- **Period:** inspections dated 2026-10-31 to 2026-11-27, which is the hidden test period in the project brief.
  - The first date in the file is 2026-11-02, because 10-31 and 11-01 fell on a weekend.
  - There were no inspections on 11-11 (Veterans Day) or 11-26 (Thanksgiving).
- **Rows:** 654 inspections, one row per `Inspection ID`. As the brief says, the file only includes inspections that ended with a Pass/Fail judgement (Pass, Pass w/ Conditions or Fail).
- **Snapshot:** the records published on the City of Chicago data portal as of 2026-11-29. Inspections published after that date are not in the test set, so the last few days have fewer rows.
- **Columns:** the same 15 columns as the historical data, in the same order and format. `Results` and `Violations` are removed because the inspection itself produces them.

## How to submit

Submit `predictions.csv` with one row for each test record:

```
Inspection ID,pred_fail
2734512,0
2734518,1
```

- `pred_fail` must be the integer `1` (predicted Fail) or `0` (predicted non-Fail).
- `predictions_template.csv` lists all 654 IDs; fill in the `pred_fail` column.
- Row order does not matter, because predictions are matched by `Inspection ID`.
- If you save the file with pandas, use `to_csv("predictions.csv", index=False)`.

Check your file before you submit it:

```
python check_predictions.py predictions.csv test_input.csv
```

## Rules

These rules come from the project brief. Breaking them gives 0 leaderboard bonus.

- For each test record, use only information that was available **before that inspection began**. That means your historical data (records published by 2026-10-30) and the record's own fields.
- Do not use test records dated after the one you are predicting. For example, whether the same licence has a later re-inspection in `test_input.csv` is information from the future.
- Do not download or query portal records from the test period, and do not use them for training, features or tuning.
- Choose your decision threshold on your own validation data, and lock it before you predict the test set.
