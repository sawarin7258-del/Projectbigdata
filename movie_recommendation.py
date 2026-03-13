from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALS
from pyspark.sql.functions import col

# =========================
# 1. Create Spark Session
# =========================
spark = SparkSession.builder \
    .appName("MovieRecommendationSystem") \
    .getOrCreate()

# =========================
# 2. Load Dataset
# =========================
ratings = spark.read.csv("ratings.csv", header=True, inferSchema=True)
movies = spark.read.csv("movies.csv", header=True, inferSchema=True)

print("Ratings Data")
ratings.show(5)

print("Movies Data")
movies.show(5)

# =========================
# 3. Prepare Data
# =========================
ratings = ratings.select(
    col("userId"),
    col("movieId"),
    col("rating")
)

# =========================
# 4. Split Data
# =========================
train, test = ratings.randomSplit([0.8, 0.2])

# =========================
# 5. Build ALS Model
# =========================
als = ALS(
    userCol="userId",
    itemCol="movieId",
    ratingCol="rating",
    coldStartStrategy="drop",
    nonnegative=True
)

model = als.fit(train)

# =========================
# 6. Evaluate Model
# =========================
predictions = model.transform(test)

print("Predictions")
predictions.show(10)

# =========================
# 7. Recommend Movies
# =========================
user_recommendations = model.recommendForAllUsers(5)

print("Movie Recommendations")
user_recommendations.show(5, False)

# =========================
# 8. Join Movie Title
# =========================
from pyspark.sql.functions import explode

rec_movies = user_recommendations.select(
    col("userId"),
    explode(col("recommendations")).alias("rec")
)

final_rec = rec_movies.select(
    col("userId"),
    col("rec.movieId"),
    col("rec.rating")
).join(movies, "movieId")

print("Final Recommendation")
final_rec.show(10)

spark.stop()