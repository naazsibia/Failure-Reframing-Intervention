import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_pipeline as ap  # noqa: E402

CODE_FILES = {"2021": "reflection_codes_2021.csv", "2022": "reflection_codes_2022.csv"}
RESPONSE_ID_COL = {"2021": "QualtricsID_firstSurvey", "2022": "demographic responseID"}
ENGAGED = 1


def prepare(config):
    year = config["year"]
    with contextlib.redirect_stdout(io.StringIO()):
        df = ap.LOADERS[year](config["csv_path"])
        df = ap.restrict_to_assigned(df, config)
        grade_col = config.get("course_grade_col")
        if grade_col in df.columns:
            df[grade_col] = pd.to_numeric(df[grade_col], errors="coerce")
        df = ap.parse_expected_grade_columns(df, config.get("expected_grade_cols", []), year)
        df = ap.build_scale_scores(df, {**config["scales"], **config.get("baseline_scales", {})})
        df = ap.add_background_variables(df, config)
    return df


def d_confidence_interval(d, n1, n2, z=1.96):
    se = np.sqrt((n1 + n2) / (n1 * n2) + d ** 2 / (2 * (n1 + n2)))
    return d - z * se, d + z * se


def compare(df, config):
    with contextlib.redirect_stdout(io.StringIO()):
        tests = ap.run_hypothesis_tests(df, config)
    tests["ci_low"], tests["ci_high"] = d_confidence_interval(
        tests["effect_size"], tests["n_treat"], tests["n_control"])
    return tests


def is_treatment(df, config):
    return df[config["treatment_col"]].astype(str) == str(config["treatment_value"])


def main():
    os.makedirs(ap.OUTPUT_DIR, exist_ok=True)
    results = []
    for config in (ap.CONFIG_2021, ap.CONFIG_2022):
        year = config["year"]
        df = prepare(config)
        codes = pd.read_csv(CODE_FILES[year]).rename(
            columns={"response_id": RESPONSE_ID_COL[year], "code": "reflection_code"})
        df = df.merge(codes, on=RESPONSE_ID_COL[year], how="left")
        treat = is_treatment(df, config)
        engaged = df["reflection_code"] == ENGAGED

        samples = {
            "full sample": df,
            "engaged, both conditions": df[engaged],
            "engaged treatment vs. full control": df[~treat | engaged],
        }
        for label, sample in samples.items():
            tests = compare(sample.copy(), config)
            tests.insert(0, "sample", label)
            tests.insert(0, "year", year)
            results.append(tests)
        print(f"{year}: engaged treatment = {int((treat & engaged).sum())}, "
              f"engaged control = {int((~treat & engaged).sum())}")

    out = pd.concat(results, ignore_index=True)
    cols = ["year", "sample", "outcome_label", "n_treat", "n_control", "mean_treat",
            "mean_control", "effect_size", "ci_low", "ci_high", "p_value", "p_value_fdr"]
    out[cols].round(3).to_csv(os.path.join(ap.OUTPUT_DIR, "robustness_tests.csv"), index=False)
    print(out[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()