

import os
import json
import time

from pyspark.sql import SparkSession
from pyspark import StorageLevel
from pyspark.sql import functions as F

from pyspark.ml.classification import LogisticRegression, LinearSVC, NaiveBayes
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

from pyspark.mllib.evaluation import MulticlassMetrics, BinaryClassificationMetrics
from pyspark.ml.functions import vector_to_array

from config.spark_config import SPARK_APP_NAME, SPARK_MASTER, SPARK_CONFIG


def get_spark():
    builder = SparkSession.builder.appName(SPARK_APP_NAME).master(SPARK_MASTER)
    for k, v in SPARK_CONFIG.items():
        builder = builder.config(k, v)
    return builder.getOrCreate()


def save_jsonl(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def confusion_precision_recall_f1(pred_df):
    rdd = pred_df.select("prediction", "label").rdd.map(lambda r: (float(r[0]), float(r[1])))
    m = MulticlassMetrics(rdd)
    cm = m.confusionMatrix().toArray().tolist()
    precision = m.precision(1.0)
    recall = m.recall(1.0)
    f1 = m.fMeasure(1.0)
    return cm, precision, recall, f1


def auc_from_scores(pred_df, score_col="score"):
    score_and_labels = pred_df.select(F.col(score_col).cast("double"), F.col("label").cast("double")) \
                              .rdd.map(lambda r: (float(r[0]), float(r[1])))
    bcm = BinaryClassificationMetrics(score_and_labels)
    return float(bcm.areaUnderROC)


def score_from_rawprediction(pred_df, raw_col="rawPrediction"):
  
    return pred_df.withColumn("score", vector_to_array(F.col(raw_col)).getItem(1))


def score_from_probability(pred_df, prob_col="probability"):
   
    return pred_df.withColumn("score", vector_to_array(F.col(prob_col)).getItem(1))


def main():
    spark = get_spark()

    os.makedirs("logs/spark_checkpoints", exist_ok=True)
    spark.sparkContext.setCheckpointDir("logs/spark_checkpoints")

    data_path = "data/parquet/features/train_tfidf"
    df = spark.read.parquet(data_path).select("features", "label", "char_len")

    df = df.persist(StorageLevel.MEMORY_AND_DISK)
    df.count()
    df = df.checkpoint(eager=True)

    train, test = df.randomSplit([0.8, 0.2], seed=42)
    train = train.persist(StorageLevel.MEMORY_AND_DISK)
    test = test.persist(StorageLevel.MEMORY_AND_DISK)
    train.count()
    test.count()

    os.makedirs("results", exist_ok=True)
    out_path = "results/model_metrics.jsonl"
    open(out_path, "w").close()

    try:
      
        t0 = time.time()
        lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=10, regParam=0.1)
        lr_model = lr.fit(train)
        lr_pred = lr_model.transform(test)

        lr_scored = score_from_rawprediction(lr_pred, "rawPrediction")
        auc_lr = auc_from_scores(lr_scored, "score")
        cm, p, r, f1 = confusion_precision_recall_f1(lr_pred)

        rec = {
            "model": "LogisticRegression",
            "type": "classification",
            "auc_roc": auc_lr,
            "precision_pos1": float(p),
            "recall_pos1": float(r),
            "f1_pos1": float(f1),
            "confusion_matrix": cm,
            "train_seconds": float(time.time() - t0),
        }
        save_jsonl(out_path, rec)
        print(f"LogisticRegression => AUC={auc_lr:.4f}, P(1)={p:.4f}, R(1)={r:.4f}, F1(1)={f1:.4f}, time={rec['train_seconds']:.1f}s")
        print("Confusion matrix [[TN, FP],[FN, TP]]:", cm)

      
        t0 = time.time()
        svc = LinearSVC(featuresCol="features", labelCol="label", maxIter=10, regParam=0.1)
        svc_model = svc.fit(train)
        svc_pred = svc_model.transform(test)

        svc_scored = score_from_rawprediction(svc_pred, "rawPrediction")
        auc_svc = auc_from_scores(svc_scored, "score")
        cm, p, r, f1 = confusion_precision_recall_f1(svc_pred)

        rec = {
            "model": "LinearSVC",
            "type": "classification",
            "auc_roc": auc_svc,
            "precision_pos1": float(p),
            "recall_pos1": float(r),
            "f1_pos1": float(f1),
            "confusion_matrix": cm,
            "train_seconds": float(time.time() - t0),
        }
        save_jsonl(out_path, rec)
        print(f"LinearSVC => AUC={auc_svc:.4f}, P(1)={p:.4f}, R(1)={r:.4f}, F1(1)={f1:.4f}, time={rec['train_seconds']:.1f}s")
        print("Confusion matrix [[TN, FP],[FN, TP]]:", cm)

    
        t0 = time.time()
        nb = NaiveBayes(featuresCol="features", labelCol="label", modelType="multinomial", smoothing=1.0)
        nb_model = nb.fit(train)
        nb_pred = nb_model.transform(test)

        nb_scored = score_from_probability(nb_pred, "probability")
        auc_nb = auc_from_scores(nb_scored, "score")
        cm, p, r, f1 = confusion_precision_recall_f1(nb_pred)

        rec = {
            "model": "NaiveBayes",
            "type": "classification",
            "auc_roc": auc_nb,
            "precision_pos1": float(p),
            "recall_pos1": float(r),
            "f1_pos1": float(f1),
            "confusion_matrix": cm,
            "train_seconds": float(time.time() - t0),
        }
        save_jsonl(out_path, rec)
        print(f"NaiveBayes => AUC={auc_nb:.4f}, P(1)={p:.4f}, R(1)={r:.4f}, F1(1)={f1:.4f}, time={rec['train_seconds']:.1f}s")
        print("Confusion matrix [[TN, FP],[FN, TP]]:", cm)

    
        t0 = time.time()
        km_train = train.select("features", "label").sample(withReplacement=False, fraction=0.20, seed=42) \
                        .persist(StorageLevel.MEMORY_AND_DISK)
        km_train.count()

        kmeans = KMeans(featuresCol="features", predictionCol="cluster", k=5, maxIter=10, seed=42)
        km_model = kmeans.fit(km_train)
        km_pred = km_model.transform(km_train)

        evaluator = ClusteringEvaluator(
            featuresCol="features", predictionCol="cluster",
            metricName="silhouette", distanceMeasure="squaredEuclidean"
        )
        silhouette = float(evaluator.evaluate(km_pred))

        cluster_label = (km_pred.groupBy("cluster", "label").count()
                         .orderBy("cluster", "label"))
        cl_rows = [(int(r["cluster"]), int(r["label"]), int(r["count"])) for r in cluster_label.take(50)]

        rec = {
            "model": "KMeans_k5",
            "type": "clustering",
            "silhouette": silhouette,
            "cluster_label_counts_sample": cl_rows,
            "train_seconds": float(time.time() - t0),
        }
        save_jsonl(out_path, rec)
        print(f"KMeans_k5 => silhouette={silhouette:.4f}, time={rec['train_seconds']:.1f}s")

        km_train.unpersist()

    finally:
        try:
            train.unpersist()
            test.unpersist()
            df.unpersist()
        except Exception:
            pass
        spark.stop()

    print("Saved metrics to results/model_metrics.jsonl")


if __name__ == "__main__":
    main()