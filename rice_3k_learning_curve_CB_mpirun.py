#!/usr/bin/env python3
"""Rice_3k 当地样本量学习曲线；仅在直接运行本脚本时训练。

依赖：numpy、pandas、scipy、catboost、openpyxl、mpire。
运行：python rice_3k_learning_curve_CB.py
结果：脚本所在目录/rice_3k_learning_curve_cb.xlsx。
三个性状并行，各自每完成一个环境保存临时 pkl，全部成功后统一合并。
临时目录每次运行独立；成功后删除，失败时保留（不自动断点续跑）。
每个性状仍使用 48 个 CatBoost 线程，请分配足够 CPU 和内存。

环境按 (year, location) 定义，沿用原始 train/test 文件，不重新划分。
正比例样本数 = max(1, floor(当地原始训练样本数 * 比例))。
各比例、重复独立无放回抽样；三种策略共享同一批当地样本。
CB_FitAll：其他环境全部训练样本 + 抽中的当地样本。
CB_FitOne：仅抽中的当地样本。
CB_FT：与 CB_FitAll 相同的数据预训练，再用抽中的当地样本续训。
CB_FT 两阶段各 1000 次迭代；每轮重新训练，不跨比例/重复继承模型。
0% 仅计算一次 CB_FitAll，Repeat=0；正比例 Repeat=1..10。
NaN 在 Excel 中显示为空白；Status 说明原因，不补样、不重抽。
Summary 的 PCC_std 使用样本标准差（ddof=1），有效次数不足 2 时为空。
"""

from pathlib import Path
from tempfile import mkdtemp
import shutil

from mpire import WorkerPool

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from scipy.stats import pearsonr


IN_PATH = "/data2/zhoujb/project/cropVarCefComb/processData/1-0-1-Rice_3606/trainTestData/"
OUT_PATH = Path(__file__).resolve().parent / "rice_3k_learning_curve_cb.xlsx"
TRAITS = ["Yield_per_plant", "Plant_height", "Grain_length_to_width_ratio"]
PERCENTAGES = [1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
N_JOBS = 3
N_REPEATS = 10
SEED = 0
# 保留原模型参数；显式固定随机种子（原脚本未显式设置）。
MODEL_PARAMS = dict(iterations=1000, thread_count=48, verbose=0, random_seed=SEED)
CAT_FEATURES = ["location", "year"]


def fit_model(data, target, features, init_model=None):
    """不更改 CatBoost 的常量标签限制，也不为小样本调整参数。"""
    if len(data) < 2:
        return None, "training_samples_lt_2"
    if data[target].nunique() < 2:
        return None, "constant_training_target"
    pool = Pool(data[features], label=data[target], cat_features=CAT_FEATURES)
    model = CatBoostRegressor(**MODEL_PARAMS)
    if init_model is None:
        model.fit(pool)
    else:
        model.fit(pool, init_model=init_model)
    return model, "ok"


def evaluate(model, status, test_pool, y_true):
    if model is None:
        return np.nan, status
    if len(y_true) < 2:
        return np.nan, "test_samples_lt_2"
    if not np.isfinite(y_true).all():
        return np.nan, "nonfinite_test_target"
    if np.all(y_true == y_true[0]):
        return np.nan, "constant_test_target"
    predictions = np.asarray(model.predict(test_pool), dtype=float)
    if not np.isfinite(predictions).all():
        return np.nan, "nonfinite_predictions"
    if np.all(predictions == predictions[0]):
        return np.nan, "constant_predictions"
    pcc = float(pearsonr(y_true, predictions)[0])
    return (pcc, "ok") if np.isfinite(pcc) else (np.nan, "undefined_pcc")


def save_results(results):
    raw = pd.DataFrame(results)
    keys = ["Trait", "year", "location", "Model", "SamplePct"]
    summary = raw.groupby(keys, as_index=False, sort=False).agg(
        N_local=("N_local", "first"),
        PCC_mean=("PCC", "mean"),
        PCC_std=("PCC", "std"),
        N_valid=("PCC", "count"),
    )
    with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as writer:
        raw.to_excel(writer, sheet_name="RawResults", index=False)
        summary.to_excel(writer, sheet_name="Summary", index=False)


def save_trait_results(results, result_path):
    # 先完整写入新文件，再替换检查点，避免中断破坏上一次保存。
    pending_path = result_path.with_suffix(".pkl.tmp")
    pd.to_pickle(results, pending_path)
    pending_path.replace(result_path)


def run_trait(trait_id, target, tmp_dir):
    # spawn 下参数属于各进程；隔离 CatBoost 辅助日志，不改变训练参数。
    train_dir = Path(tmp_dir) / f"catboost_{trait_id}"
    train_dir.mkdir()
    MODEL_PARAMS["train_dir"] = str(train_dir)
    try:
        return run_trait_impl(trait_id, target, tmp_dir)
    finally:
        MODEL_PARAMS.pop("train_dir", None)


def run_trait_impl(trait_id, target, tmp_dir):
    result_path = Path(tmp_dir) / f"{trait_id}_{target}.pkl"
    results = []
    print("Running trait:", target, flush=True)
    train_df = pd.read_table(Path(IN_PATH) / f"train-{target}.txt")
    test_df = pd.read_table(Path(IN_PATH) / f"test-{target}.txt")
    for data in (train_df, test_df):
        data["location"] = data["location"].astype(str)
        data["year"] = data["year"].astype(str)

    features = [c for c in train_df.columns if c.startswith("fea_")]
    features += CAT_FEATURES
    # 不静默删掉原始训练记录；输入标签异常时直接报告。
    if not np.isfinite(train_df[target].to_numpy(dtype=float)).all():
        raise ValueError(f"{target}: training targets contain NaN or infinity")
    pairs = (
        train_df[["year", "location"]].drop_duplicates()
        .sort_values(["year", "location"])
    )

    for env_id, (year, location) in enumerate(
        pairs.itertuples(index=False, name=None)
    ):
        local_mask = (train_df["year"] == year) & (train_df["location"] == location)
        local_data = train_df.loc[local_mask]
        other_data = train_df.loc[~local_mask]
        test_data = test_df.loc[
            (test_df["year"] == year) & (test_df["location"] == location)
        ]
        if test_data.empty:
            print(f"Skipping {target}, {year}, {location}: no test samples", flush=True)
            continue

        # 预测 Pool 无需标签；完整测试集始终保持不变。
        test_pool = Pool(test_data[features], cat_features=CAT_FEATURES)
        y_true = test_data[target].to_numpy(dtype=float)
        common = dict(Trait=target, year=year, location=location)
        print(f"  Environment: {year}, {location}; local={len(local_data)}; "
              f"test={len(test_data)}", flush=True)

        baseline, status = fit_model(other_data, target, features)
        pcc, status = evaluate(baseline, status, test_pool, y_true)
        results.append(dict(common, Model="CB_FitAll", SamplePct=0,
                            N_local=0, Repeat=0, PCC=pcc, Status=status))
        del baseline

        for percentage in PERCENTAGES:
            n_local = max(1, len(local_data) * percentage // 100)
            for repeat in range(1, N_REPEATS + 1):
                # 每个性状/环境/比例/重复有独立、可复现的随机数流。
                rng = np.random.default_rng(np.random.SeedSequence(
                    [SEED, trait_id, env_id, percentage, repeat]
                ))
                positions = np.sort(rng.choice(len(local_data), n_local, replace=False))
                sampled = local_data.iloc[positions]
                # 恢复原始行顺序，100% 时与原脚本完整训练表一致。
                combined = pd.concat([other_data, sampled]).sort_index()
                row = dict(common, SamplePct=percentage, N_local=n_local, Repeat=repeat)

                whole_model, status = fit_model(combined, target, features)
                pcc, status = evaluate(whole_model, status, test_pool, y_true)
                results.append(dict(row, Model="CB_FitAll", PCC=pcc, Status=status))
                del whole_model

                one_model, status = fit_model(sampled, target, features)
                pcc, status = evaluate(one_model, status, test_pool, y_true)
                results.append(dict(row, Model="CB_FitOne", PCC=pcc, Status=status))
                del one_model

                # 继承原实现：独立训练第一阶段，然后 init_model 续训。
                first_model, first_status = fit_model(combined, target, features)
                if first_model is None:
                    sec_model, status = None, "first_stage_" + first_status
                else:
                    sec_model, status = fit_model(
                        sampled, target, features, init_model=first_model
                    )
                pcc, status = evaluate(sec_model, status, test_pool, y_true)
                results.append(dict(row, Model="CB_FT", PCC=pcc, Status=status))
                del first_model, sec_model

            print(f"    {percentage}% (n={n_local}): {N_REPEATS} repeats done", flush=True)

        # 每完成一个环境，仅更新本性状的临时结果。
        save_trait_results(results, result_path)

    # 没有匹配测试环境时也写入空列表，保留原来的跳过逻辑。
    save_trait_results(results, result_path)
    return str(result_path)


def main():
    # 在长时间训练前检查 Excel 写入依赖。
    import openpyxl  # noqa: F401

    tmp_dir = mkdtemp(prefix="rice_cb_tmp_", dir=str(OUT_PATH.parent))
    print(f"Temporary results: {tmp_dir}", flush=True)
    try:
        tasks = [(i, target, tmp_dir) for i, target in enumerate(TRAITS)]
        with WorkerPool(n_jobs=N_JOBS, start_method="spawn") as pool:
            # map 按输入顺序返回；不按任务完成顺序合并。
            result_paths = pool.map(run_trait, tasks, chunk_size=1)

        results = []
        for result_path in result_paths:
            results.extend(pd.read_pickle(result_path))
        if not results:
            raise ValueError("No training environments have matching test samples")
        save_results(results)
    except BaseException:
        print(f"Run failed; temporary results retained: {tmp_dir}", flush=True)
        raise
    else:
        shutil.rmtree(tmp_dir)
        print(f"Saved: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
