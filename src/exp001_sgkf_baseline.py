"""
exp001: 校准验证尺子 —— 10 个原始基础特征 + StratifiedGroupKFold(groups=Group)
"""
from cv_framework import (
    BASE_CAT_COLS,
    BASE_FEATURE_COLS,
    evaluate_lgb,
    load_raw_data,
)


def main() -> None:
    train, test, sample_sub = load_raw_data()
    evaluate_lgb(
        exp_id="exp001_sgkf_baseline",
        train_df=train,
        test_df=test,
        sample_sub=sample_sub,
        feature_cols=BASE_FEATURE_COLS,
        cat_cols=BASE_CAT_COLS,
        save_submission=False,
    )


if __name__ == "__main__":
    main()
