CREATE TABLE public.north_snow_depth (
    station text NOT NULL CHECK (station ~ '^[A-Z0-9]{3,6}$'),
    observed_on date NOT NULL,
    -- Null when the record gives no value. A trace reads 0.0001.
    snow_depth_in double precision CHECK (snow_depth_in >= 0),
    PRIMARY KEY (station, observed_on)
);

-- One row per loaded station: its snow depth on the target date, and that depth's rank among
-- the target and the circle's counts before it, 1 for the deepest, ties sharing a rank. Only
-- earlier counts take part, so a past count is ranked as it would have been on its own day.
-- counts_ranked is how many of those dates have a reading; both stay null without one on
-- the target.
CREATE FUNCTION public.north_snow_on(circle integer, target date)
RETURNS TABLE (
    station text,
    snow_depth_in double precision,
    depth_rank integer,
    counts_ranked integer
)
LANGUAGE sql
STABLE
SET search_path = pg_catalog, public
AS $$
    WITH compared AS (
        SELECT c.count_date AS day
        FROM public.cbc_count AS c
        WHERE c.circle_id = circle AND c.count_date < target
        UNION
        SELECT target
    ),
    loaded AS (
        SELECT DISTINCT n.station FROM public.north_snow_depth AS n
    ),
    reading AS (
        SELECT n.station, n.snow_depth_in
        FROM public.north_snow_depth AS n
        JOIN compared AS d ON d.day = n.observed_on
        WHERE n.snow_depth_in IS NOT NULL
    )
    SELECT
        l.station,
        t.snow_depth_in,
        CASE
            WHEN t.snow_depth_in IS NOT NULL
                THEN 1 + count(r.snow_depth_in) FILTER (WHERE r.snow_depth_in > t.snow_depth_in)
        END::integer,
        CASE WHEN t.snow_depth_in IS NOT NULL THEN count(r.snow_depth_in) END::integer
    FROM loaded AS l
    LEFT JOIN public.north_snow_depth AS t ON t.station = l.station AND t.observed_on = target
    LEFT JOIN reading AS r ON r.station = l.station
    GROUP BY l.station, t.snow_depth_in
$$;

CREATE VIEW public.cbc_count_north_snow AS
SELECT
    c.circle_id,
    c.count_number,
    c.count_year,
    c.count_date,
    s.station,
    s.snow_depth_in,
    s.depth_rank,
    s.counts_ranked
FROM public.cbc_count AS c
CROSS JOIN LATERAL public.north_snow_on(c.circle_id, c.count_date) AS s
WHERE c.count_date IS NOT NULL;
