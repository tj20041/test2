import sys
from awsglue.transforms import *
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from awsglue.context import GlueContext
from awsglue.job import Job
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

args = getResolvedOptions(sys.argv, ['JOB_NAME'])
sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session
job = Job(glueContext)
job.init(args['JOB_NAME'], args)

# Read orders data
orders_df = spark.createDataFrame(
    [
        ("ORD-501", 1001, 150.50, "2026-08-10"),
        ("ORD-502", 1002, 89.99, "2026-08-11"),
    ],
    ["order_id", "customer_id", "order_amount", "order_date"]
)

# Read customer details data
customers_df = spark.createDataFrame(
    [
        (1001, "Acme Corp", "Enterprise"),
        (1002, "Beta LLC", "SMB"),
    ],
    ["customer_id", "customer_name", "segment"]
)

# Join orders with customer profiles.
# NOTE: Both orders_df and customers_df declare a column named "customer_id".
# Dropping the duplicate "customer_id" from the right-hand side (customers_df)
# BEFORE the join ensures the resulting DataFrame contains exactly one
# unambiguous "customer_id" column (sourced from orders_df). This prevents
# Catalyst's AnalysisException: [AMBIGUOUS_REFERENCE] when later referencing
# F.col("customer_id") in .select().
enriched_orders = orders_df.join(
    customers_df.drop("customer_id"),
    orders_df.customer_id == customers_df.customer_id,
    "inner"
)

# Defensive schema-validation step: after every join, assert there are no
# duplicate column names in the output. This converts silent schema
# corruption (which would otherwise surface later as a cryptic
# AMBIGUOUS_REFERENCE deep in a downstream .select()) into a loud,
# diagnosable failure right at the join site.
if len(enriched_orders.columns) != len(set(enriched_orders.columns)):
    duplicate_columns = [
        col for col in set(enriched_orders.columns)
        if enriched_orders.columns.count(col) > 1
    ]
    raise ValueError(
        "Duplicate column names detected in enriched_orders after join: "
        f"{duplicate_columns}. This will cause AMBIGUOUS_REFERENCE errors "
        "in downstream select() calls. Drop or alias the duplicate columns "
        "before joining."
    )

# Select final fields for downstream reporting.
# All references are now unambiguous because the join above eliminated the
# duplicate "customer_id" column from customers_df prior to the join.
final_df = enriched_orders.select(
    F.col("customer_id"),
    F.col("order_id"),
    F.col("customer_name"),
    F.col("order_amount")
)

# Process final dataset
final_df.collect()

job.commit()
