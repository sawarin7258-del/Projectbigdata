from pyspark.sql import SparkSession
from pyspark.sql.functions import count

# สร้าง Spark session
spark = SparkSession.builder \
    .appName("Spotify Data Analysis") \
    .getOrCreate()

# โหลด dataset
df = spark.read.csv("processed_song_raw_data.csv", header=True, inferSchema=True)

# แสดงข้อมูล 5 แถวแรก
df.show(5)

# แสดงโครงสร้างข้อมูล
df.printSchema()

# วิเคราะห์ศิลปินที่มีเพลงมากที่สุด
top_artists = df.groupBy("artist_name") \
    .agg(count("*").alias("total_songs")) \
    .orderBy("total_songs", ascending=False)

# แสดงผลลัพธ์
top_artists.show(10)