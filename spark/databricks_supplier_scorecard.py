# Databricks notebook source
# MAGIC %md
# MAGIC # Supplier on-time scorecard (Databricks, serverless)
# MAGIC Same logic as `spark/supplier_scorecard.py`: synthetic PO lines generated in Spark, written to a Delta table,
# MAGIC then on-time %, p90 delay and SLA breaches (below 90% on time two months running) per supplier and month.
# MAGIC Serverless-compatible: no `.cache()` and no `sparkContext`. All data is SYNTHETIC.

# COMMAND ----------

import time
from pyspark.sql import Window, functions as F

ROWS = 5_000_000
SUPPLIERS = ["Shakti Industrial", "Om Components", "Bharat Hydraulics", "Deccan Electricals", "Sagar Packaging", "Nova Fasteners"]
WAREHOUSES = ["Pune", "Indore", "Chennai"]
seed = 7

sup = F.element_at(F.array(*[F.lit(s) for s in SUPPLIERS]), (F.col("id") % len(SUPPLIERS) + 1).cast("int"))
late_p = (F.when(sup == "Bharat Hydraulics", 0.14).when(sup == "Om Components", 0.11)
           .when(sup == "Nova Fasteners", 0.09).otherwise(0.05))
lines = (spark.range(ROWS)
         .withColumn("supplier", sup)
         .withColumn("warehouse", F.element_at(F.array(*[F.lit(w) for w in WAREHOUSES]), (F.floor(F.rand(seed) * 3) + 1).cast("int")))
         .withColumn("order_date", F.date_add(F.lit("2026-01-01"), F.floor(F.rand(seed + 1) * 334).cast("int")))
         .withColumn("month", F.date_format("order_date", "yyyy-MM"))
         .withColumn("p_late", late_p + F.when(F.month("order_date").isin(6, 7, 8), 0.04).otherwise(0.0))
         .withColumn("is_late", F.rand(seed + 3) < F.col("p_late"))
         .withColumn("delay_days", F.when(F.col("is_late"), (F.floor(F.rand(seed + 4) * 12) + 1).cast("int")).otherwise(F.lit(0)))
         .drop("p_late"))

t0 = time.time()
lines.write.mode("overwrite").partitionBy("month").saveAsTable("workspace.default.scm_po_lines")
t_write = time.time() - t0
print(f"Wrote {ROWS:,} rows to workspace.default.scm_po_lines in {t_write:.1f}s")

# COMMAND ----------

t1 = time.time()
po = spark.table("workspace.default.scm_po_lines")
monthly = (po.groupBy("supplier", "month")
           .agg(F.count("*").alias("orders"),
                F.round(100 * F.avg(F.when(F.col("is_late"), 0).otherwise(1)), 2).alias("on_time_pct"),
                F.round(F.avg(F.when(F.col("is_late"), F.col("delay_days"))), 2).alias("avg_delay_days_late"),
                F.percentile_approx(F.when(F.col("is_late"), F.col("delay_days")), 0.9).alias("p90_delay_days")))
w = Window.partitionBy("supplier").orderBy("month")
card = (monthly.withColumn("prev_on_time_pct", F.lag("on_time_pct").over(w))
        .withColumn("sla_breach", (F.col("on_time_pct") < 90) & (F.col("prev_on_time_pct") < 90)))
card.write.mode("overwrite").saveAsTable("workspace.default.scm_supplier_scorecard")
t_card = time.time() - t1
breaches = (spark.table("workspace.default.scm_supplier_scorecard").filter("sla_breach")
            .groupBy("supplier").count().orderBy(F.desc("count")))
print(f"Scorecard: {card.count()} supplier-months in {t_card:.1f}s")
display(breaches)

# COMMAND ----------

display(spark.table("workspace.default.scm_supplier_scorecard").orderBy("supplier", "month"))
