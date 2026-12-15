"""Supplier on-time scorecard with Apache Spark (PySpark).

1. Generates SYNTHETIC purchase-order lines at scale (default 5 million) inside Spark.
2. Writes them as Parquet, partitioned by month.
3. Reads them back and computes, per supplier and month: orders, on-time %, average and p90 delay.
4. Flags SLA breaches from the SOP: below 90% on time for two months in a row (window function).

Run (needs Java 17+):  python spark/supplier_scorecard.py --rows 5000000
Works the same on Databricks: drop the SparkSession builder and point --out at a DBFS / Volume path.
"""
import argparse
import time
from pathlib import Path

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

ROOT = Path(__file__).resolve().parent.parent
SUPPLIERS = ["Shakti Industrial", "Om Components", "Bharat Hydraulics", "Deccan Electricals", "Sagar Packaging",
             "Nova Fasteners"]
WAREHOUSES = ["Pune", "Indore", "Chennai"]


def generate(spark, rows, seed=7):
    """Synthetic PO lines. Each supplier has its own late-delivery probability, which drifts by month."""
    sup = F.element_at(F.array(*[F.lit(s) for s in SUPPLIERS]), (F.col("id") % len(SUPPLIERS) + 1).cast("int"))
    late_p = (F.when(sup == "Bharat Hydraulics", 0.14).when(sup == "Om Components", 0.11)
               .when(sup == "Nova Fasteners", 0.09).otherwise(0.05))
    return (spark.range(rows)
            .withColumn("supplier", sup)
            .withColumn("warehouse", F.element_at(F.array(*[F.lit(w) for w in WAREHOUSES]),
                                                  (F.floor(F.rand(seed) * 3) + 1).cast("int")))
            .withColumn("order_date", F.date_add(F.lit("2026-01-01"), F.floor(F.rand(seed + 1) * 334).cast("int")))
            .withColumn("lead_time_days", (F.floor(F.rand(seed + 2) * 19) + 3).cast("int"))
            .withColumn("promised_date", F.date_add("order_date", F.col("lead_time_days")))
            .withColumn("month", F.date_format("order_date", "yyyy-MM"))
            # summer months are worse for everyone, so some suppliers drift across the 90% line
            .withColumn("p_late", late_p + F.when(F.month("order_date").isin(6, 7, 8), 0.04).otherwise(0.0))
            .withColumn("is_late", F.rand(seed + 3) < F.col("p_late"))
            .withColumn("delay_days", F.when(F.col("is_late"), (F.floor(F.rand(seed + 4) * 12) + 1).cast("int"))
                        .otherwise(F.lit(0)))
            .withColumn("quantity", F.element_at(F.array(*[F.lit(q) for q in (100, 200, 250, 500, 1000)]),
                                                 (F.floor(F.rand(seed + 5) * 5) + 1).cast("int")))
            .withColumnRenamed("id", "po_line_id")
            .drop("p_late"))


def scorecard(lines):
    monthly = (lines.groupBy("supplier", "month")
               .agg(F.count("*").alias("orders"),
                    F.round(100 * F.avg(F.when(F.col("is_late"), 0).otherwise(1)), 2).alias("on_time_pct"),
                    F.round(F.avg(F.when(F.col("is_late"), F.col("delay_days"))), 2).alias("avg_delay_days_late"),
                    F.percentile_approx(F.when(F.col("is_late"), F.col("delay_days")), 0.9).alias("p90_delay_days")))
    w = Window.partitionBy("supplier").orderBy("month")
    return (monthly
            .withColumn("prev_on_time_pct", F.lag("on_time_pct").over(w))
            .withColumn("sla_breach", (F.col("on_time_pct") < 90) & (F.col("prev_on_time_pct") < 90))
            .orderBy("supplier", "month"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=5_000_000)
    ap.add_argument("--out", default=str(ROOT / "var" / "spark"))
    args = ap.parse_args()

    spark = (SparkSession.builder.appName("supplier-scorecard").master("local[*]")
             .config("spark.ui.enabled", "false").config("spark.sql.shuffle.partitions", "8").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    t0 = time.perf_counter()
    generate(spark, args.rows).write.mode("overwrite").partitionBy("month").parquet(f"{args.out}/po_lines")
    t1 = time.perf_counter()
    lines = spark.read.parquet(f"{args.out}/po_lines")
    card = scorecard(lines).cache()
    n_groups = card.count()
    t2 = time.perf_counter()

    card.toPandas().to_csv(ROOT / "reports" / "spark_supplier_scorecard.csv", index=False)
    breaches = card.filter("sla_breach").groupBy("supplier").count().orderBy(F.desc("count")).collect()
    overall = (lines.groupBy("supplier").agg(F.round(100 * F.avg(F.when(F.col("is_late"), 0).otherwise(1)), 2)
                                             .alias("on_time_pct")).orderBy("on_time_pct").collect())
    print(f"rows: {args.rows:,} | generate + write Parquet: {t1 - t0:.1f}s | read + scorecard: {t2 - t1:.1f}s "
          f"| {n_groups} supplier-months | cores: {spark.sparkContext.defaultParallelism}")
    print("on-time % (worst first):", ", ".join(f"{r['supplier']} {r['on_time_pct']}" for r in overall))
    print("SLA breach months:", ", ".join(f"{r['supplier']} {r['count']}" for r in breaches) or "none")
    spark.stop()


if __name__ == "__main__":
    main()
