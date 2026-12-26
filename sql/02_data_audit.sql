-- Class balance and annotator disagreement per split.
SELECT split,
       COUNT(*) AS posts,
       SUM(label) AS hate_posts,
       ROUND(100.0 * AVG(label), 2) AS hate_pct,
       ROUND(100.0 * SUM(CASE WHEN label = 1 AND agreement = 'split vote' THEN 1 ELSE 0 END)
             / SUM(label), 1) AS pct_hate_with_split_vote
FROM model_posts
GROUP BY split
ORDER BY posts DESC;
