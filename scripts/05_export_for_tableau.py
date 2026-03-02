

import os
import json
import csv
from pyspark.sql import SparkSession
from config.spark_config import SPARK_APP_NAME, SPARK_MASTER, SPARK_CONFIG


def get_spark():
    builder = SparkSession.builder.appName(SPARK_APP_NAME).master(SPARK_MASTER)
    for k, v in SPARK_CONFIG.items():
        builder = builder.config(k, v)
    return builder.getOrCreate()


def main():
    os.makedirs("data/tableau", exist_ok=True)

    metrics_rows = []
    cm_rows = []
    kmeans_rows = []

    with open("results/model_metrics.jsonl", "r") as f:
        for line in f:
            r = json.loads(line)

            metrics_rows.append({
                "model": r.get("model"),
                "type": r.get("type"),
                "auc_roc": r.get("auc_roc"),
                "precision_pos1": r.get("precision_pos1"),
                "recall_pos1": r.get("recall_pos1"),
                "f1_pos1": r.get("f1_pos1"),
                "silhouette": r.get("silhouette"),
                "train_seconds": r.get("train_seconds"),
            })

            cm = r.get("confusion_matrix")
            if cm and len(cm) == 2 and len(cm[0]) == 2:
                tn, fp = cm[0]
                fn, tp = cm[1]
                cm_rows.extend([
                    {"model": r["model"], "metric": "TN", "value": tn},
                    {"model": r["model"], "metric": "FP", "value": fp},
                    {"model": r["model"], "metric": "FN", "value": fn},
                    {"model": r["model"], "metric": "TP", "value": tp},
                ])

            cl = r.get("cluster_label_counts_sample")
            if cl:
                for (cluster, label, count) in cl:
                    kmeans_rows.append({
                        "model": r.get("model"),
                        "cluster": cluster,
                        "label": label,
                        "count": count
                    })

    metrics_csv = "data/tableau/model_metrics.csv"
    with open(metrics_csv, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["model", "type", "auc_roc", "precision_pos1", "recall_pos1",
                        "f1_pos1", "silhouette", "train_seconds"],
        )
        w.writeheader()
        w.writerows(metrics_rows)
    print("Wrote", metrics_csv)

    cm_csv = "data/tableau/confusion_matrix_long.csv"
    with open(cm_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "metric", "value"])
        w.writeheader()
        w.writerows(cm_rows)
    print("Wrote", cm_csv)

    kmeans_csv = "data/tableau/kmeans_cluster_label_counts.csv"
    with open(kmeans_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "cluster", "label", "count"])
        w.writeheader()
        w.writerows(kmeans_rows)
    print("Wrote", kmeans_csv)

    spark = get_spark()
    df = spark.read.parquet("data/parquet/features/train_tfidf").select("label", "char_len").limit(200000)

    out_dir = "data/tableau/features_sample_csv"
    df.coalesce(1).write.mode("overwrite").option("header", True).csv(out_dir)

    print("Wrote sample CSV folder:", out_dir)
    print("Use the part-*.csv inside this folder in Tableau.")
    spark.stop()


if __name__ == "__main__":
    main()
