import os
import re

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
import warnings

warnings.filterwarnings("ignore")

RESTRICT_TO_SE_MIDDLE_QUARTILE = False
N_BOOT = 2000
BOOT_SEED = 42
ALPHA = 0.05
OUTPUT_DIR = "output"
MEDIATOR_COVERAGE_THRESHOLD = 0.85
COURSE_GRADE_LABEL = "Course grade"


CONFIG_2021 = dict(
    year="2021",
    csv_path="data_2021.csv",
    treatment_col="Group_ChallOrStrat",
    treatment_value=1,
    control_value=2,
    scales={
        "Self-Efficacy": ["SelfEfficacy_1", "SelfEfficacy_2", "SelfEfficacy_3", "SelfEfficacy_4"],
        "Belonging": ["IntendedProgr_AttitudeCS_1", "IntendedProgr_AttitudeCS_2", "IntendedProgr_AttitudeCS_3"],
        "Challenges": ["ExpOfMistake_1", "ExpOfMistake_2", "ExpOfMistake_3", "ExpOfMistake_4"],
        "Negative affect": [f"Wellbeing_{i}" for i in range(1, 11)],
    },
    validation_only_scales={
        "Challenges (all 6 items, not analyzed)": [f"ExpOfMistake_{i}" for i in range(1, 7)],
    },
    baseline_scales={},
    baseline_items={},
    single_item_outcomes={
        "Intention to major in CS": "IntendedProgr_AttitudeCS_4",
        "Worries - sufficiency (1)": "WorriesIntellCap_1",
        "Worries - sufficiency (2)": "WorriesIntellCap_2",
        "Perceived Potential (1)": "PerceivedPotential_1",
        "Perceived Potential (2)": "PerceivedPotential_2",
    },
    expected_grade_cols=["PerceivedPotential_2"],
    course_grade_col="Grade",
    item_pairs={
        "Worries - sufficiency": ["WorriesIntellCap_1", "WorriesIntellCap_2"],
    },
    background_vars=dict(
        pe_informal_col="Programming_1",
        pe_formal_col="Programming_2",
        gender_col="Gender",
        gender_man_value=1,
        gender_woman_value=2,
        domestic_international_col="Domestic_International",
        domestic_value=1,
        international_value=2,
        initial_intention_col="consider_CSMajor",
        initial_intention_valid_codes=[1, 2, 3, 4, 5, 6, 7],
        initial_intention_threshold=4,
    ),
)

CONFIG_2022 = dict(
    year="2022",
    csv_path="data_2022.csv",
    treatment_col="FL_37_DO",
    treatment_value="ChallengesQuotes",
    control_value="StrategiesQuotes",
    scales={
        "Self-Efficacy": ["Q1_1.3", "Q1_2.3", "Q1_3.3", "Q1_4.3"],
        "Belonging": ["Q26_1", "Q26_2", "Q26_3"],
        "Challenges": ["Q20_1", "Q20_2", "Q20_3", "Q20_4"],
    },
    validation_only_scales={
        "Challenges (all 6 items, not analyzed)": [f"Q20_{i}" for i in range(1, 7)],
    },
    baseline_scales={
        "Self-Efficacy (baseline)": ["QID69_1", "QID69_2", "QID69_3", "QID69_4"],
    },
    baseline_items={
        "Perceived Potential baseline (1)": "Q12_x",
        "Perceived Potential baseline (2)": "Q13_x",
    },
    single_item_outcomes={
        "Intention to major in CS": "Q26_4",
        "Worries - sufficiency (1)": "Q1.1_y",
        "Worries - sufficiency (2)": "Q2.1",
        "Perceived Potential (1)": "Q12_y",
        "Perceived Potential (2)": "Q13_y",
    },
    expected_grade_cols=["Q13_x", "Q13_y"],
    course_grade_col="grade",
    item_pairs={
        "Worries - sufficiency": ["Q1.1_y", "Q2.1"],
    },
    background_vars=dict(
        pe_informal_col="Q23_1",
        pe_formal_col="Q23_2",
        gender_col="Q2_x",
        gender_man_value=1,
        gender_woman_value=2,
        domestic_international_col="Q4_x",
        domestic_value=1,
        international_value=2,
        initial_intention_col="Q45",
        initial_intention_valid_codes=[1, 2, 3, 5, 6, 7],
        initial_intention_threshold=4,
    ),
)


def load_2021(path):
    df = pd.read_csv(path)
    if {"participated_firstSurvey", "participated_final"}.issubset(df.columns):
        df = df[(df["participated_firstSurvey"] == 1) & (df["participated_final"] == 1)]
    return df.copy()


def load_2022(path):
    df = pd.read_csv(path)
    needed = {"demographic responseID", "end of term responseID"}
    if needed.issubset(df.columns):
        df = df.dropna(subset=list(needed))
    return df.copy()


LOADERS = {"2021": load_2021, "2022": load_2022}


LETTER_TO_PCT = {
    "A+": 95.0, "A": 87.0, "A-": 82.0,
    "B+": 78.0, "B": 74.5, "B-": 71.0,
    "C+": 68.0, "C": 64.5, "C-": 61.0,
    "D+": 58.0, "D": 54.5, "D-": 51.0,
}


EXPECTED_GRADE_MIN_PLAUSIBLE = 10

_RANGE_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:-|–|—|TO|~)\s*(\d+(?:\.\d+)?)$")
_NUM_WITH_TEXT_RE = re.compile(r"^(?:~|ABOUT|AROUND|APPROX\.?|APPROXIMATELY)?\s*(\d+(?:\.\d+)?)\s*\+?$")
_LETTER_RE = re.compile(r"^([A-D][+-]?|F)$")
_DECADE_RE = re.compile(r"\b([1-9]0)\s*'?S\b")
_ANY_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


EXTRACT_NUMBERS_FROM_TEXT = True


def parse_expected_grade(raw):
    if pd.isna(raw) or str(raw).strip() == "":
        return np.nan, "blank"
    s = str(raw).strip()
    try:
        v, cat = float(s), "number"
    except ValueError:
        s2 = (s.upper().replace("%", "").replace("PERCENT", "")
              .replace("’", "'").strip().rstrip("."))
        m_letter = _LETTER_RE.match(s2)
        m_range = _RANGE_RE.match(s2)
        m_num = _NUM_WITH_TEXT_RE.match(s2)
        if m_letter:
            letter = m_letter.group(1)
            if letter == "F":
                return np.nan, "letter F (excluded)"
            v, cat = LETTER_TO_PCT[letter], "letter grade -> band midpoint"
        elif m_range:
            lo, hi = float(m_range.group(1)), float(m_range.group(2))
            v, cat = (lo + hi) / 2, "range -> midpoint"
        elif m_num:
            v, cat = float(m_num.group(1)), "number with % or text"
        elif EXTRACT_NUMBERS_FROM_TEXT:
            s3 = _DECADE_RE.sub(lambda m: str(int(m.group(1)) + 5), s2)
            nums = [float(x) for x in _ANY_NUM_RE.findall(s3)]
            if len(nums) == 1:
                v, cat = nums[0], "free text: one number extracted"
            elif len(nums) == 2:
                v, cat = sum(nums) / 2, "free text: two numbers -> midpoint"
            else:
                return np.nan, "unparseable"
        else:
            return np.nan, "unparseable"
    if v < EXPECTED_GRADE_MIN_PLAUSIBLE or v > 100:
        return np.nan, "out of range (excluded)"
    return v, cat


def parse_expected_grade_columns(df, cols, year):
    df = df.copy()
    mapping_rows = []
    for col in cols:
        if col not in df.columns:
            print(f"  [expected grade] column '{col}' not found -- skipped")
            continue
        raw = df[col]
        parsed = raw.map(parse_expected_grade)
        df[col + "__raw"] = raw
        df[col] = parsed.map(lambda t: t[0])
        cats = parsed.map(lambda t: t[1])
        print(f"\n  [expected grade] {col}: how answers were handled (n = {len(raw)} rows)")
        print("    " + cats.value_counts().to_string().replace("\n", "\n    "))
        bad = raw[cats.isin(["unparseable", "out of range (excluded)", "letter F (excluded)"])]
        if len(bad):
            examples = bad.astype(str).value_counts().head(25)
            print(f"    excluded answers (up to 25 most common):")
            print("      " + examples.to_string().replace("\n", "\n      "))
        for r, (v, c) in zip(raw, parsed):
            mapping_rows.append(dict(year=year, column=col, raw=r, parsed=v, category=c))
    if mapping_rows:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        (pd.DataFrame(mapping_rows).drop_duplicates(subset=["column", "raw"])
         .to_csv(f"{OUTPUT_DIR}/{year}_expected_grade_parsing.csv", index=False))
    return df


def cronbach_alpha(item_df):
    item_df = item_df.dropna()
    k = item_df.shape[1]
    n = item_df.shape[0]
    if k < 2 or n < 3:
        return np.nan, n
    item_vars = item_df.var(axis=0, ddof=1)
    total_var = item_df.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return np.nan, n
    alpha = (k / (k - 1)) * (1 - item_vars.sum() / total_var)
    return alpha, n


def spearman_brown(item_df):
    item_df = item_df.dropna()
    n = len(item_df)
    if item_df.shape[1] != 2 or n < 3:
        return np.nan, n
    if item_df.iloc[:, 0].std() == 0 or item_df.iloc[:, 1].std() == 0:
        return np.nan, n
    r = stats.pearsonr(item_df.iloc[:, 0], item_df.iloc[:, 1])[0]
    if r <= -1:
        return np.nan, n
    return 2 * r / (1 + r), n


def item_total_correlations(item_df):
    item_df = item_df.dropna()
    total = item_df.sum(axis=1)
    out = {}
    for col in item_df.columns:
        rest = total - item_df[col]
        if item_df[col].std() == 0 or rest.std() == 0:
            out[col] = np.nan
        else:
            out[col] = stats.pearsonr(item_df[col], rest)[0]
    return out


def build_scale_scores(df, scales):
    for name, items in scales.items():
        cols = [c for c in items if c in df.columns]
        if not cols:
            continue
        numeric = df[cols].apply(pd.to_numeric, errors="coerce")
        df[name] = numeric.sum(axis=1, min_count=len(cols))
    return df


def run_validation(df, scales, item_pairs=None, expected_n_items=None):
    expected_n_items = expected_n_items or {}
    rows = []
    for name, items in scales.items():
        cols = [c for c in items if c in df.columns]
        missing = [c for c in items if c not in df.columns]
        if len(cols) < 2:
            rows.append(dict(scale=name, n_items=len(cols), n=np.nan,
                              cronbach_alpha=np.nan, spearman_brown=np.nan,
                              note="fewer than 2 items found in data",
                              weak_items="-"))
            continue
        item_df = df[cols].apply(pd.to_numeric, errors="coerce")
        alpha, n = cronbach_alpha(item_df)
        itc = item_total_correlations(item_df)
        weak_items = [c for c, r in itc.items() if pd.notna(r) and r < 0.3]
        note = ("OK" if alpha >= 0.7 else "LOW RELIABILITY (<0.70)") if pd.notna(alpha) else "insufficient data"
        if missing:
            note += f"; MISSING COLUMNS: {', '.join(missing)}"
        rows.append(dict(
            scale=name, n_items=len(cols), n=n,
            cronbach_alpha=alpha, spearman_brown=np.nan,
            note=note,
            weak_items=", ".join(weak_items) if weak_items else "-",
        ))

    for name, items in (item_pairs or {}).items():
        cols = [c for c in items if c in df.columns]
        if len(cols) != 2:
            rows.append(dict(scale=name, n_items=len(cols), n=np.nan,
                              cronbach_alpha=np.nan, spearman_brown=np.nan,
                              note="two-item pair: both items not found in data",
                              weak_items="-"))
            continue
        item_df = df[cols].apply(pd.to_numeric, errors="coerce")
        rho, n = spearman_brown(item_df)
        rows.append(dict(
            scale=name, n_items=2, n=n,
            cronbach_alpha=np.nan, spearman_brown=rho,
            note="two items: Spearman-Brown reported instead of alpha",
            weak_items="-",
        ))
    return pd.DataFrame(rows)


def _coerce_for_match(series, target):
    s_num = pd.to_numeric(series, errors="coerce")
    try:
        t_num = float(target)
        if s_num.notna().sum() > 0:
            return s_num, t_num
    except (TypeError, ValueError):
        pass
    return series.astype(str).str.strip(), str(target).strip()


def split_by_group(df, group_col, treat_val, control_val):
    s_t, t = _coerce_for_match(df[group_col], treat_val)
    s_c, c = _coerce_for_match(df[group_col], control_val)
    return (s_t == t), (s_c == c)


def print_item_codes(df, config):
    items = []
    for group in ("scales", "baseline_scales"):
        for cols in config.get(group, {}).values():
            items += cols
    for label, col in config["single_item_outcomes"].items():
        if "Perceived Potential" not in label:
            items.append(col)
    rows = []
    for col in dict.fromkeys(items):
        if col not in df.columns:
            continue
        vals = sorted(pd.to_numeric(df[col], errors="coerce").dropna().unique())
        ints = [int(v) for v in vals if float(v).is_integer()]
        gap = bool(ints) and len(ints) == len(vals) and ints != list(range(ints[0], ints[-1] + 1))
        rows.append(dict(item=col, codes=" ".join(f"{v:g}" for v in vals),
                         flag="SKIPS A CODE -- check recode values" if gap else ""))
    print("\n  [item codes] distinct response codes per rating item:")
    print("    " + pd.DataFrame(rows).to_string(index=False).replace("\n", "\n    "))


def restrict_to_assigned(df, config):
    col = config["treatment_col"]
    print(f"\n[diagnostic] '{col}' value counts (incl. NaN), dtype={df[col].dtype}:")
    print(df[col].value_counts(dropna=False).to_string())
    is_t, is_c = split_by_group(df, col, config["treatment_value"], config["control_value"])
    keep = is_t | is_c
    dropped = int((~keep).sum())
    df = df[keep].copy()
    print(f"\n  INCLUDED SAMPLE: N = {len(df)} "
          f"({int(is_t.sum())} treatment, {int(is_c.sum())} control); "
          f"dropped {dropped} rows with no condition assignment")
    return df


def compare_groups(df, value_col, group_col, treat_val, control_val, alpha=ALPHA):
    sub = df[[value_col, group_col]].copy()
    sub[value_col] = pd.to_numeric(sub[value_col], errors="coerce")
    is_treat, is_control = split_by_group(sub, group_col, treat_val, control_val)
    g1 = sub.loc[is_treat, value_col].dropna()
    g2 = sub.loc[is_control, value_col].dropna()
    n1, n2 = len(g1), len(g2)
    if n1 < 3 or n2 < 3:
        return None

    try:
        p_norm1 = stats.shapiro(g1)[1] if n1 <= 5000 else np.nan
        p_norm2 = stats.shapiro(g2)[1] if n2 <= 5000 else np.nan
    except Exception:
        p_norm1 = p_norm2 = np.nan

    stat, p_val = stats.ttest_ind(g1, g2, equal_var=False)
    pooled_sd = np.sqrt(((n1 - 1) * g1.var(ddof=1) + (n2 - 1) * g2.var(ddof=1)) / (n1 + n2 - 2))
    effect = (g1.mean() - g2.mean()) / pooled_sd if pooled_sd > 0 else np.nan

    return dict(
        outcome=value_col, n_treat=n1, n_control=n2,
        mean_treat=g1.mean(), mean_control=g2.mean(),
        sd_treat=g1.std(), sd_control=g2.std(),
        shapiro_p_treat=p_norm1, shapiro_p_control=p_norm2,
        test="Welch t-test", statistic=stat, p_value=p_val,
        effect_size_name="Cohen's d", effect_size=effect,
    )


def all_outcome_cols(df, config):
    outcomes = {}
    for scale_name in config["scales"]:
        if scale_name in df.columns:
            outcomes[scale_name] = scale_name
    outcomes.update(config["single_item_outcomes"])
    if config.get("course_grade_col") in df.columns:
        outcomes[COURSE_GRADE_LABEL] = config["course_grade_col"]
    return outcomes


def mediation_outcome_cols(df, config):
    outcomes = dict(config["single_item_outcomes"])
    if config.get("course_grade_col") in df.columns:
        outcomes[COURSE_GRADE_LABEL] = config["course_grade_col"]
    return outcomes


def _run_tests(df, config, outcomes, fdr=True):
    rows = []
    for label, col in outcomes.items():
        if col not in df.columns:
            print(f"  (skipped '{label}': column '{col}' not found)")
            continue
        res = compare_groups(df, col, config["treatment_col"],
                              config["treatment_value"], config["control_value"])
        if res:
            res["outcome_label"] = label
            rows.append(res)
    table = pd.DataFrame(rows)
    if len(table) and fdr:
        reject, p_adj, _, _ = multipletests(table["p_value"], alpha=ALPHA, method="fdr_bh")
        table["p_value_fdr"] = p_adj
        table["significant_fdr_05"] = reject
    return table


def run_hypothesis_tests(df, config):
    return _run_tests(df, config, all_outcome_cols(df, config), fdr=True)


def run_balance_checks(df, config):
    outcomes = {name: name for name in config.get("baseline_scales", {}) if name in df.columns}
    outcomes.update(config.get("baseline_items", {}))
    if not outcomes:
        return pd.DataFrame()
    return _run_tests(df, config, outcomes, fdr=False)


def _fit_paths(data, x_col_bin, m_cols, y_col):
    X = data[x_col_bin].values.astype(float)
    Y = data[y_col].values.astype(float)
    M = data[m_cols].values.astype(float)

    Xc = sm.add_constant(X)
    c = sm.OLS(Y, Xc).fit().params[1]

    a = np.array([sm.OLS(M[:, i], Xc).fit().params[1] for i in range(len(m_cols))])

    XM = sm.add_constant(np.column_stack([X, M]))
    res_y = sm.OLS(Y, XM).fit()
    c_prime = res_y.params[1]
    b = np.asarray(res_y.params[2:2 + len(m_cols)])

    return c, c_prime, a, b


def _bootstrap_p_value(boot_samples, point_estimate):
    if len(boot_samples) == 0 or pd.isna(point_estimate):
        return np.nan
    if point_estimate >= 0:
        p_one_sided = np.mean(boot_samples <= 0)
    else:
        p_one_sided = np.mean(boot_samples >= 0)
    return float(min(1.0, 2 * p_one_sided))


def parallel_mediation(df, x_col, m_cols, y_col, treat_val, control_val,
                        n_boot=N_BOOT, seed=BOOT_SEED, ci=95):
    cols_needed = [x_col] + m_cols + [y_col]
    data = df[cols_needed].copy()
    for m in m_cols + [y_col]:
        data[m] = pd.to_numeric(data[m], errors="coerce")

    is_treat, is_control = split_by_group(data, x_col, treat_val, control_val)
    mask = is_treat | is_control
    data = data[mask].copy()
    data["_X"] = is_treat[mask].astype(float).values
    data = data.dropna(subset=m_cols + [y_col])

    n = len(data)
    if n < 20:
        raise ValueError(f"only {n} complete cases (need >= 20)")

    c_hat, cprime_hat, a_hat, b_hat = _fit_paths(data, "_X", m_cols, y_col)
    indirect_hat = a_hat * b_hat

    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    boot_c, boot_cprime, boot_indirect = [], [], []
    for _ in range(n_boot):
        samp = rng.choice(idx, size=n, replace=True)
        d_boot = data.iloc[samp]
        try:
            c_b, cp_b, a_b, b_b = _fit_paths(d_boot, "_X", m_cols, y_col)
            boot_c.append(c_b)
            boot_cprime.append(cp_b)
            boot_indirect.append(a_b * b_b)
        except Exception:
            continue
    boot_c = np.array(boot_c)
    boot_cprime = np.array(boot_cprime)
    boot_indirect = np.array(boot_indirect)

    lo_pct, hi_pct = (100 - ci) / 2, 100 - (100 - ci) / 2
    rows = []
    for i, m in enumerate(m_cols):
        lo, hi = np.percentile(boot_indirect[:, i], [lo_pct, hi_pct])
        p_val = _bootstrap_p_value(boot_indirect[:, i], indirect_hat[i])
        rows.append(dict(
            mediator=m, path_a=a_hat[i], path_b=b_hat[i],
            indirect_effect=indirect_hat[i],
            ci_lower=lo, ci_upper=hi, p_value=p_val,
            ci_excludes_zero=not (lo <= 0 <= hi),
        ))
    paths_df = pd.DataFrame(rows)

    total_indirect = indirect_hat.sum()
    boot_total = boot_indirect.sum(axis=1)
    ti_lo, ti_hi = np.percentile(boot_total, [lo_pct, hi_pct])

    c_lo, c_hi = np.percentile(boot_c, [lo_pct, hi_pct])
    cprime_lo, cprime_hi = np.percentile(boot_cprime, [lo_pct, hi_pct])

    summary = dict(
        outcome=y_col, n=n,
        total_effect_c=c_hat,
        total_effect_ci_lower=c_lo, total_effect_ci_upper=c_hi,
        total_effect_p=_bootstrap_p_value(boot_c, c_hat),
        direct_effect_cprime=cprime_hat,
        direct_effect_ci_lower=cprime_lo, direct_effect_ci_upper=cprime_hi,
        direct_effect_p=_bootstrap_p_value(boot_cprime, cprime_hat),
        total_indirect_effect=total_indirect,
        total_indirect_ci_lower=ti_lo,
        total_indirect_ci_upper=ti_hi,
        proportion_mediated=(total_indirect / c_hat) if c_hat != 0 else np.nan,
    )
    return paths_df, summary


def run_mediation_family(df, config, mediator_cols, family_label):
    raw_results = {}
    all_paths_rows = []
    for label, y_col in mediation_outcome_cols(df, config).items():
        if y_col not in df.columns:
            continue
        try:
            paths, summ = parallel_mediation(
                df, config["treatment_col"], mediator_cols, y_col,
                config["treatment_value"], config["control_value"],
            )
            paths.insert(0, "outcome", label)
            raw_results[label] = (paths, summ)
            all_paths_rows.append(paths)
        except Exception as e:
            print(f"\n  Outcome: {label} -- skipped ({e})")

    mediation_results = {}
    if not all_paths_rows:
        return mediation_results

    all_paths = pd.concat(all_paths_rows, ignore_index=True)
    reject, p_adj, _, _ = multipletests(all_paths["p_value"], alpha=ALPHA, method="fdr_bh")
    all_paths["p_value_fdr"] = p_adj
    all_paths["significant_fdr_05"] = reject

    print(f"\n  [{family_label}] mediators = {mediator_cols}")
    print(f"  ({len(all_paths)} mediator x outcome indirect-effect tests in this family; "
          f"FDR-corrected across all of them)")

    for label, (paths, summ) in raw_results.items():
        corrected = (all_paths[all_paths["outcome"] == label]
                     .drop(columns=["outcome"]).reset_index(drop=True))
        mediation_results[label] = (corrected, summ)

        unstable = abs(summ["total_effect_c"]) < abs(summ["total_indirect_effect"])
        note = ("  (** total effect is smaller than the indirect effect -- "
                 "proportion mediated is unstable here, don't over-interpret the % **)"
                 if unstable else "")

        print(f"\n  Outcome: {label}  (n={summ['n']})")
        print(f"    total effect c        = {summ['total_effect_c']:.4f} "
              f"[{summ['total_effect_ci_lower']:.4f}, {summ['total_effect_ci_upper']:.4f}] "
              f"boot-p={summ['total_effect_p']:.3f} (uncorrected, informational)")
        print(f"    direct effect c'      = {summ['direct_effect_cprime']:.4f} "
              f"[{summ['direct_effect_ci_lower']:.4f}, {summ['direct_effect_ci_upper']:.4f}] "
              f"boot-p={summ['direct_effect_p']:.3f} (uncorrected, informational)")
        print(f"    total indirect effect = {summ['total_indirect_effect']:.4f} "
              f"[{summ['total_indirect_ci_lower']:.4f}, {summ['total_indirect_ci_upper']:.4f}]")
        print(f"    proportion mediated    = {summ['proportion_mediated']:.3f}{note}")
        cols = ["mediator", "path_a", "path_b", "indirect_effect", "ci_lower", "ci_upper",
                "p_value", "p_value_fdr", "significant_fdr_05"]
        print("    " + corrected[cols].to_string(index=False).replace("\n", "\n    "))

    return mediation_results


def add_background_variables(df, config):
    bv = config.get("background_vars")
    if not bv:
        return df
    df = df.copy()

    informal_col, formal_col = bv.get("pe_informal_col"), bv.get("pe_formal_col")
    if informal_col in df.columns and formal_col in df.columns:
        informal = pd.to_numeric(df[informal_col], errors="coerce")
        formal = pd.to_numeric(df[formal_col], errors="coerce")

        def _pe(i, f):
            if pd.isna(i) or pd.isna(f):
                return np.nan
            if i < 3 and f < 3:
                return 0.0
            if i > 3 and f < 3:
                return 1.0
            if f > 3:
                return 2.0
            return np.nan

        df["Prior Programming Experience"] = [_pe(i, f) for i, f in zip(informal, formal)]

    gender_col = bv.get("gender_col")
    if gender_col and gender_col in df.columns:
        g = pd.to_numeric(df[gender_col], errors="coerce")
        man_v, woman_v = bv.get("gender_man_value"), bv.get("gender_woman_value")
        df["Gender (Woman=1/Man=0)"] = g.map(
            lambda x: 1.0 if x == woman_v else (0.0 if x == man_v else np.nan)
        )

    di_col = bv.get("domestic_international_col")
    if di_col and di_col in df.columns:
        di = pd.to_numeric(df[di_col], errors="coerce")
        dom_v, intl_v = bv.get("domestic_value"), bv.get("international_value")
        df["International (vs. Domestic)"] = di.map(
            lambda x: 1.0 if x == intl_v else (0.0 if x == dom_v else np.nan)
        )

    ii_col = bv.get("initial_intention_col")
    if ii_col and ii_col in df.columns:
        ii = pd.to_numeric(df[ii_col], errors="coerce")
        codes = bv.get("initial_intention_valid_codes", [1, 2, 3, 4, 5, 6, 7])
        thresh = bv.get("initial_intention_threshold", 4)
        print(f"\n  [initial intention] raw codes in '{ii_col}' "
              f"(valid codes {codes}; > {thresh} counted as considering CS; "
              f"anything else set to missing):")
        print("    " + df[ii_col].value_counts(dropna=False).sort_index()
              .to_string().replace("\n", "\n    "))
        valid = ii.where(ii.isin(codes))
        n_yes = int((valid > thresh).sum())
        n_no = int((valid <= thresh).sum())
        print(f"    -> considering CS: {n_yes}, not considering: {n_no}, "
              f"missing/invalid: {int(valid.isna().sum())}")
        df["Initially Considered CS Major"] = valid.map(
            lambda x: np.nan if pd.isna(x) else (1.0 if x > thresh else 0.0)
        )

    return df


MODERATOR_LEVEL_LABELS = {
    "Gender (Woman=1/Man=0)": {0.0: "Man", 1.0: "Woman"},
    "Prior Programming Experience": {0.0: "None", 1.0: "Informal", 2.0: "Formal"},
    "International (vs. Domestic)": {0.0: "Domestic", 1.0: "International"},
    "Initially Considered CS Major": {0.0: "No", 1.0: "Yes"},
}


def run_subgroup_comparisons(df, config, moderator_defs, alpha=ALPHA):
    outcomes = all_outcome_cols(df, config)
    rows = []
    for mod_label, mod_col in moderator_defs:
        if mod_col not in df.columns:
            continue
        labels = MODERATOR_LEVEL_LABELS.get(mod_col, {})
        levels = sorted(df[mod_col].dropna().unique().tolist())
        for lv in levels:
            lv_label = labels.get(lv, f"{lv:g}")
            sub_df = df[df[mod_col] == lv]
            for out_label, y_col in outcomes.items():
                res = compare_groups(sub_df, y_col, config["treatment_col"],
                                      config["treatment_value"], config["control_value"])
                if res is None:
                    continue
                rows.append(dict(
                    moderator=mod_label, level=lv_label, outcome=out_label,
                    n_treat=res["n_treat"], n_control=res["n_control"],
                    mean_treat=res["mean_treat"], mean_control=res["mean_control"],
                    p_value=res["p_value"], effect_size=res["effect_size"],
                ))
    result = pd.DataFrame(rows)
    if len(result):
        reject, p_adj, _, _ = multipletests(result["p_value"], alpha=alpha, method="fdr_bh")
        result["p_value_fdr"] = p_adj
        result["significant_fdr_05"] = reject
    return result


def analyze_year(config):
    print(f"\n{'=' * 78}\n{config['year']} ANALYSIS\n{'=' * 78}")
    df = LOADERS[config["year"]](config["csv_path"])
    df = restrict_to_assigned(df, config)
    print_item_codes(df, config)

    grade_col = config.get("course_grade_col")
    if grade_col in df.columns:
        df[grade_col] = pd.to_numeric(df[grade_col], errors="coerce")
        is_t, is_c = split_by_group(df, config["treatment_col"],
                                     config["treatment_value"], config["control_value"])
        has = df[grade_col].notna()
        print(f"\n  [course grade] '{grade_col}' available for {int(has.sum())} of {len(df)} "
              f"included students ({int((has & is_t).sum())} treatment, "
              f"{int((has & is_c).sum())} control)")
    else:
        candidates = [c for c in df.columns
                      if re.search(r"grade|mark|final|score", str(c), re.I)]
        print(f"\n  [course grade] column '{grade_col}' not found -- course grade not analyzed. "
              f"Columns that might hold it: {candidates if candidates else 'none found'}")

    df = parse_expected_grade_columns(df, config.get("expected_grade_cols", []), config["year"])

    all_scales = {**config["scales"], **config.get("baseline_scales", {})}
    df = build_scale_scores(df, all_scales)
    df = add_background_variables(df, config)

    if RESTRICT_TO_SE_MIDDLE_QUARTILE:
        if "Self-Efficacy" in df.columns:
            df["_se_q"] = pd.qcut(df["Self-Efficacy"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])
            df = df[df["_se_q"] == "Q3"]

    print("\n--- Measure validation (Cronbach's alpha; Spearman-Brown for two-item measures) ---")
    validation = run_validation(
        df,
        {**all_scales, **config.get("validation_only_scales", {})},
        config.get("item_pairs"),
    )
    print(validation.to_string(index=False))

    print("\n--- Balance checks: baseline (pre-treatment) measures, uncorrected ---")
    balance = run_balance_checks(df, config)
    if len(balance):
        cols = ["outcome_label", "n_treat", "n_control", "mean_treat", "mean_control",
                "p_value", "effect_size"]
        print(balance[cols].to_string(index=False))
    else:
        print("  No baseline measures this year.")

    print("\n--- Hypothesis tests: treatment vs. control, end-of-term outcomes + course grade (FDR-corrected) ---")
    tests = run_hypothesis_tests(df, config)
    if len(tests):
        alpha_lookup = validation.set_index("scale")["cronbach_alpha"]
        tests["alpha"] = tests["outcome_label"].map(alpha_lookup)
        cols = ["outcome_label", "alpha", "n_treat", "n_control", "mean_treat", "mean_control",
                "test", "p_value", "p_value_fdr", "significant_fdr_05",
                "effect_size_name", "effect_size"]
        print(tests[cols].to_string(index=False))
    else:
        print("No outcomes with sufficient data.")

    print("\n--- Mediation: X=treatment, M=end-of-term scales, Y=each outcome (separately) ---")
    mediator_cols = [name for name in config["scales"] if name in df.columns]
    coverage = {m: df[m].notna().mean() for m in mediator_cols}
    print("\n  Mediator coverage (share of included students with a non-missing scale score):")
    for m, cov in coverage.items():
        print(f"    {m}: {cov:.1%}")

    low_cov = [m for m in mediator_cols if coverage[m] < MEDIATOR_COVERAGE_THRESHOLD]
    core_mediators = [m for m in mediator_cols if m not in low_cov]

    if low_cov:
        print(f"  NOTE: {low_cov} have much more missing data than the other mediators, so a "
              f"CORE robustness check without them is run after the FULL model.")

    print(f"\n  === FULL mediator set ===")
    mediation_full = run_mediation_family(df, config, mediator_cols, "FULL")

    mediation_core = {}
    if low_cov and len(core_mediators) >= 1:
        print(f"\n  === CORE mediator set (robustness check, excludes low-coverage: {low_cov}) ===")
        mediation_core = run_mediation_family(df, config, core_mediators, "CORE robustness check")

    print("\n--- Subgroup analysis: treatment vs. control WITHIN each background-variable level ---")
    moderator_defs = [
        (name, name) for name in [
            "Gender (Woman=1/Man=0)",
            "Prior Programming Experience",
            "International (vs. Domestic)",
            "Initially Considered CS Major",
        ] if name in df.columns
    ]
    subgroups = run_subgroup_comparisons(df, config, moderator_defs)
    if len(subgroups):
        print(f"  ({len(subgroups)} subgroup x outcome tests; FDR-corrected across all of them)")
        cols = ["moderator", "level", "outcome", "n_treat", "n_control",
                "mean_treat", "mean_control", "p_value", "p_value_fdr", "significant_fdr_05"]
        print(subgroups[cols].to_string(index=False))
    else:
        print("  No background variables with sufficient data to test.")

    return dict(df=df, validation=validation, balance=balance, tests=tests,
                mediation=mediation_full, mediation_core=mediation_core,
                subgroups=subgroups)


def side_by_side(results_2021, results_2022):
    print(f"\n{'=' * 78}\nSIDE-BY-SIDE COMPARISON: 2021 vs 2022 (kept separate, not pooled)\n{'=' * 78}")
    keep = ["alpha", "mean_treat", "mean_control", "p_value_fdr", "significant_fdr_05", "effect_size"]

    def _subset(tests):
        if not len(tests):
            return pd.DataFrame()
        present = [c for c in keep if c in tests.columns]
        return tests.set_index("outcome_label")[present]

    t21 = _subset(results_2021["tests"])
    t22 = _subset(results_2022["tests"])
    combined = t21.join(t22, lsuffix="_2021", rsuffix="_2022", how="outer")
    print(combined.to_string())
    return combined


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    results_2021 = analyze_year(CONFIG_2021)
    results_2022 = analyze_year(CONFIG_2022)
    comparison = side_by_side(results_2021, results_2022)

    for year, res in [("2021", results_2021), ("2022", results_2022)]:
        res["validation"].to_csv(f"{OUTPUT_DIR}/{year}_measure_validation.csv", index=False)
        res["tests"].to_csv(f"{OUTPUT_DIR}/{year}_hypothesis_tests.csv", index=False)
        if len(res["balance"]):
            res["balance"].to_csv(f"{OUTPUT_DIR}/{year}_balance_checks.csv", index=False)
        for family_name, family in [("full", res["mediation"]), ("core", res.get("mediation_core", {}))]:
            for label, (paths, summ) in family.items():
                safe_label = re.sub(r"[^A-Za-z0-9_]+", "_", label).strip("_")
                paths.to_csv(f"{OUTPUT_DIR}/{year}_mediation_{family_name}_{safe_label}.csv", index=False)
        if len(res.get("subgroups", [])):
            res["subgroups"].to_csv(f"{OUTPUT_DIR}/{year}_subgroup_comparisons.csv", index=False)
    comparison.to_csv(f"{OUTPUT_DIR}/2021_vs_2022_comparison.csv")

    print(f"\nAll result tables written to ./{OUTPUT_DIR}/")