#!/usr/bin/env python3
"""Rice_3k tabPFN_Dy 当地样本量学习曲线。

唯一代码参考：coo-2-0-0-2-run_tabPFN_rice_3k.py。
沿用 TabPFN-2.6、CUDA、原始 trainFill/testFill 划分及类别编码。
参考脚本实际只用当地训练样本拟合，没有跨环境预训练或模型续训。
依赖：numpy、pandas、torch、tabpfn（支持参考脚本的 V2_6 API）、
scipy、openpyxl；模型权重及 GPU 环境须与参考脚本相同。

正比例样本数 max(1, floor(N_local_original * percentage / 100))。
每个比例独立无放回抽样 10 次；100% 也保留全部重复。
沿用原脚本最少 5 个训练样本的规则；不足时记录 NaN，不补样。
所有比例/重复共用同一环境的完整原始测试集；不设 0% 基线。
输出到脚本所在目录；NaN 在 Excel 显示为空白，Status 解释原因。
Summary 的 PCC_std 为样本标准差（ddof=1），有效次数不足 2 时为空。
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion


IN_PATH = "/home/zhoujb/project/tmpProject/260811/1-0-1-Rice_3606/trainTestData/"
OUT_FILE = Path(__file__).resolve().parent / "rice_3k_tabpfn_dy_learning_curve.xlsx"
TRAITS = ["Yield_per_plant", "Plant_height", "Grain_length_to_width_ratio"]
PERCENTAGES = [1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
N_REPEATS = 10
SEED = 0
MIN_TRAIN_SAMPLES = 5
MAX_SAMPLES_V26 = 50000
MAX_FEATURES_V26 = 2000
DEVICE = "cuda"


def build_tabpfn_v26_model(categorical_features_indices, ignore_pretraining_limits):
    return TabPFNRegressor.create_default_for_version(
        ModelVersion.V2_6,
        device=DEVICE,
        random_state=0,
        categorical_features_indices=categorical_features_indices,
        ignore_pretraining_limits=ignore_pretraining_limits,
        n_preprocessing_jobs=1,
    )


def calc_pcc(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2:
        return np.nan, "test_samples_lt_2"
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        return np.nan, "nonfinite_target_or_prediction"
    if np.std(y_true) == 0:
        return np.nan, "constant_test_target"
    if np.std(y_pred) == 0:
        return np.nan, "constant_prediction"
    pcc = float(pearsonr(y_true, y_pred)[0])
    return (pcc, "ok") if np.isfinite(pcc) else (np.nan, "undefined_pcc")


def save_results(results):
    raw = pd.DataFrame(results)
    summary = raw.groupby(
        ["Trait", "year", "location", "Model", "SamplePct"],
        as_index=False, sort=False,
    ).agg(
        N_local=("N_local", "first"),
        PCC_mean=("PCC", "mean"),
        PCC_std=("PCC", "std"),
        N_valid=("PCC", "count"),
    )
    with pd.ExcelWriter(OUT_FILE, engine="openpyxl") as writer:
        raw.to_excel(writer, sheet_name="RawResults", index=False)
        summary.to_excel(writer, sheet_name="Summary", index=False)


def main():
    import openpyxl  # noqa: F401; 在模型运行前检查输出依赖。

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Please check GPU, CUDA, PyTorch, and driver installation."
        )
    print(f"Using device: {DEVICE}; GPU: {torch.cuda.get_device_name(0)}", flush=True)
    results = []

    for trait_id, target in enumerate(TRAITS):
        print(f"\nRunning trait: {target}", flush=True)
        train_file = Path(IN_PATH) / f"trainFill-{target}.txt"
        test_file = Path(IN_PATH) / f"testFill-{target}.txt"
        # 保留参考脚本缺少文件时跳过该性状的行为。
        if not train_file.exists() or not test_file.exists():
            print(f"Skip {target}: missing input file: {train_file} or {test_file}", flush=True)
            continue
        train_df = pd.read_table(train_file)
        test_df = pd.read_table(test_file)
        fea_cols = [c for c in train_df.columns if c.startswith("fea_")]

        # 原脚本的类别字典仅使用环境元数据，不使用测试集表型。
        all_loc = pd.concat([train_df["location"], test_df["location"]]).unique()
        all_year = pd.concat([train_df["year"], test_df["year"]]).unique()
        loc2id = {v: i for i, v in enumerate(all_loc)}
        year2id = {v: i for i, v in enumerate(all_year)}
        for data in (train_df, test_df):
            data["location_id"] = data["location"].map(loc2id)
            data["year_id"] = data["year"].map(year2id)
        feature_cols = fea_cols + ["location_id", "year_id"]
        categorical_features_indices = [
            feature_cols.index("location_id"), feature_cols.index("year_id")
        ]
        pairs = (
            train_df[["year", "location"]].drop_duplicates()
            .sort_values(["year", "location"])
        )

        for env_id, (year, location) in enumerate(pairs.itertuples(index=False, name=None)):
            train_data = train_df.loc[
                (train_df["year"] == year) & (train_df["location"] == location)
            ]
            test_data = test_df.loc[
                (test_df["year"] == year) & (test_df["location"] == location)
            ]
            if test_data.empty:
                print(f"Skip {target} {year}_{location}: no test samples", flush=True)
                continue
            if train_data.empty:
                print(f"Skip {target} {year}_{location}: no matched training samples", flush=True)
                continue
            if not np.isfinite(train_data[target].to_numpy(dtype=float)).all():
                raise ValueError(f"{target} {year}_{location}: nonfinite training labels")

            X_test = test_data[feature_cols].values
            y_test = test_data[target].values
            print(f"Environment: {year}_{location}; local={len(train_data)}; "
                  f"test={len(test_data)}", flush=True)

            for percentage in PERCENTAGES:
                n_local = max(1, len(train_data) * percentage // 100)
                ignore_pretraining_limits = (
                    n_local > MAX_SAMPLES_V26 or len(feature_cols) > MAX_FEATURES_V26
                )
                if ignore_pretraining_limits:
                    print(f"Warning: ignore_pretraining_limits=True; "
                          f"train_samples={n_local}, features={len(feature_cols)}", flush=True)

                for repeat in range(1, N_REPEATS + 1):
                    rng = np.random.default_rng(np.random.SeedSequence(
                        [SEED, trait_id, env_id, percentage, repeat]
                    ))
                    # 排序保持原始行序，100% 时与原脚本当地训练表一致。
                    positions = np.sort(rng.choice(len(train_data), n_local, replace=False))
                    sampled = train_data.iloc[positions]
                    pcc, status = np.nan, "training_samples_lt_5"
                    if n_local >= MIN_TRAIN_SAMPLES:
                        # 每次独立创建模型；random_state=0 沿用原实现。
                        np.random.seed(SEED)
                        torch.manual_seed(SEED)
                        torch.cuda.manual_seed_all(SEED)
                        model = build_tabpfn_v26_model(
                            categorical_features_indices, ignore_pretraining_limits
                        )
                        try:
                            model.fit(sampled[feature_cols].values, sampled[target].values)
                            predictions = model.predict(X_test)
                            pcc, status = calc_pcc(y_test, predictions)
                        finally:
                            del model
                            torch.cuda.empty_cache()
                    results.append(dict(
                        Trait=target, year=year, location=location, Model="tabPFN_Dy",
                        SamplePct=percentage, N_local=n_local, Repeat=repeat,
                        PCC=pcc, Status=status,
                    ))
                print(f"  {percentage}% (n={n_local}): {N_REPEATS} repeats recorded", flush=True)

            # 每完成一个环境写入累计结果；无效重复也保留，便于核对。
            save_results(results)

    if not results:
        raise ValueError("No evaluable environments found; check input files and environment labels")
    print(f"\nSaved: {OUT_FILE}", flush=True)


if __name__ == "__main__":
    main()
