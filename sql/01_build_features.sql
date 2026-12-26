-- One row per distinct post, plus the attributes used to slice evaluation results.
DROP TABLE IF EXISTS model_posts;
CREATE TABLE model_posts AS
WITH ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (PARTITION BY dedup_key ORDER BY post_id) AS rn
    FROM posts
    WHERE LENGTH(dedup_key) > 0
)
SELECT post_id,
       text,
       label,
       original_class,
       split,
       CASE WHEN LENGTH(text) < 50 THEN 'short (<50)'
            WHEN LENGTH(text) < 100 THEN 'medium (50-99)'
            ELSE 'long (100+)' END AS length_band,
       CASE WHEN raw_text LIKE '%RT @%' THEN 'retweet'
            WHEN raw_text LIKE '%@%' THEN 'mentions a user'
            ELSE 'no mention' END AS audience,
       -- Did every annotator pick the same class?
       CASE WHEN MAX(votes_hate, votes_offensive, votes_neither) = n_annotators
            THEN 'unanimous' ELSE 'split vote' END AS agreement
FROM ranked
WHERE rn = 1;
