-- Precision and recall per slice, computed from logged test predictions.
WITH long AS (
    SELECT 'length' AS slice, length_band AS value, label, flagged FROM scored
    UNION ALL SELECT 'audience', audience, label, flagged FROM scored
    UNION ALL SELECT 'annotators', agreement, label, flagged FROM scored
    UNION ALL SELECT 'overall', 'all', label, flagged FROM scored
)
SELECT slice, value,
       COUNT(*) AS posts,
       SUM(label) AS hate_posts,
       SUM(label * flagged) AS caught,
       SUM(flagged) AS flagged,
       ROUND(1.0 * SUM(label * flagged) / NULLIF(SUM(label), 0), 3) AS recall,
       ROUND(1.0 * SUM(label * flagged) / NULLIF(SUM(flagged), 0), 3) AS precision
FROM long
GROUP BY slice, value
ORDER BY slice, value;
