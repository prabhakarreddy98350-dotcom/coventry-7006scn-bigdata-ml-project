

import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, HashingTF, IDF

from config.spark_config import SPARK_APP_NAME, SPARK_MASTER, SPARK_CONFIG


def get_spark():
    builder = SparkSession.builder.appName(SPARK_APP_NAME).master(SPARK_MASTER)
    for k, v in SPARK_CONFIG.items():
        builder = builder.config(k, v)
    return builder.getOrCreate()


def main():
    spark = get_spark()

    in_path = "data/parquet/librispeech_lm/train"
    df = spark.read.parquet(in_path)


    df = df.sample(withReplacement=False, fraction=0.02, seed=42)

 
    df.printSchema()
    possible_text_cols = ["text", "sentence", "transcript", "normalized_text", "content"]
    text_col = next((c for c in possible_text_cols if c in df.columns), None)
    if text_col is None:
        raise ValueError(f"Could not find a text column. Columns found: {df.columns}")


    df = df.select(F.col(text_col).alias("text")).dropna()
    df = df.withColumn("text", F.trim(F.col("text")))
    df = df.filter(F.length("text") > 0)


    df = df.withColumn("char_len", F.length("text"))

    
    df = df.withColumn("label", F.when(F.col("char_len") < 200, F.lit(0)).otherwise(F.lit(1)))


    tokenizer = RegexTokenizer(inputCol="text", outputCol="tokens", pattern="\\W+")
    remover = StopWordsRemover(inputCol="tokens", outputCol="filtered")

    df1 = tokenizer.transform(df)
    df2 = remover.transform(df1)


    hashingTF = HashingTF(inputCol="filtered", outputCol="tf", numFeatures=(1 << 16))
    df3 = hashingTF.transform(df2)


    idf = IDF(inputCol="tf", outputCol="features")
    idf_model = idf.fit(df3)

    featurized = (
        idf_model.transform(df3)
        .select("features", "label", "char_len")
        .filter(F.col("label").isin([0, 1]))
    )

    out_path = "data/parquet/features/train_tfidf"
    os.makedirs(out_path, exist_ok=True)
    featurized.write.mode("overwrite").parquet(out_path)

    print("Saved binary features to:", out_path)
    featurized.groupBy("label").count().show()

    spark.stop()


if __name__ == "__main__":
    main()