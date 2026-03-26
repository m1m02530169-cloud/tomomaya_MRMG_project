#MRMG_UniNet実行用コード
import os
from pipeline import run_mrmg_uninet_pipeline
from data_load import load_train_data, load_seijou_data, load_ijou_data
from config import categories, webhook_url, output_dir


def main():
    os.makedirs(output_dir, exist_ok=True)
    for cls in categories:
        auc = run_mrmg_uninet_pipeline(
            classname=cls,
            #load_train_data=load_train_data,
            #load_seijou_data=load_seijou_data,
            #load_ijou_data=load_ijou_data,
            webhook_url=webhook_url,
            output_dir=output_dir,
        )
        print(f"{cls} AUC: {auc:.4f}")

if __name__ == "__main__":
    main()
