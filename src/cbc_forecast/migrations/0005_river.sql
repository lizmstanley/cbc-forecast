CREATE TABLE public.river_gauge (
    site_id text PRIMARY KEY CHECK (site_id ~ '^USGS-[0-9]{8,15}$'),
    river text NOT NULL,
    name text NOT NULL
);

-- One row per gauge, day, and measure with a published daily mean. A day USGS gives no value
-- for has no row.
CREATE TABLE public.river_daily (
    site_id text NOT NULL REFERENCES public.river_gauge (site_id),
    observed_on date NOT NULL,
    measure text NOT NULL CHECK (measure IN ('discharge_cfs', 'water_temp_c')),
    value double precision NOT NULL,
    -- False while USGS still calls the value provisional and may revise it.
    is_approved boolean NOT NULL,
    -- USGS qualifiers, such as ESTIMATED on winter discharge when ice affects the gauge.
    qualifiers text[] NOT NULL,
    PRIMARY KEY (site_id, observed_on, measure),
    CHECK (measure <> 'discharge_cfs' OR value >= 0)
);

-- One row per gauge with a reading on the target date: each measure's value and its rank among
-- the target and the circle's counts before it, 1 for the lowest, ties sharing a rank. Only
-- earlier counts take part, so a past count is ranked as it would have been on its own day.
-- counts_with_* is how many of those dates have a reading; all three stay null without one on
-- the target.
CREATE FUNCTION public.river_on(circle integer, target date)
RETURNS TABLE (
    site_id text,
    river text,
    discharge_cfs double precision,
    discharge_rank integer,
    counts_with_discharge integer,
    water_temp_c double precision,
    water_temp_rank integer,
    counts_with_water_temp integer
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
    ranked AS (
        SELECT
            t.site_id,
            t.measure,
            t.value,
            1 + count(r.value) FILTER (WHERE r.value < t.value) AS value_rank,
            count(r.value) AS counts_ranked
        FROM public.river_daily AS t
        JOIN public.river_daily AS r ON r.site_id = t.site_id AND r.measure = t.measure
        JOIN compared AS d ON d.day = r.observed_on
        WHERE t.observed_on = target
        GROUP BY t.site_id, t.measure, t.value
    )
    SELECT
        g.site_id,
        g.river,
        q.value,
        q.value_rank::integer,
        q.counts_ranked::integer,
        w.value,
        w.value_rank::integer,
        w.counts_ranked::integer
    FROM public.river_gauge AS g
    LEFT JOIN ranked AS q ON q.site_id = g.site_id AND q.measure = 'discharge_cfs'
    LEFT JOIN ranked AS w ON w.site_id = g.site_id AND w.measure = 'water_temp_c'
    WHERE q.value IS NOT NULL OR w.value IS NOT NULL
$$;

CREATE VIEW public.cbc_count_river AS
SELECT
    c.circle_id,
    c.count_number,
    c.count_year,
    c.count_date,
    r.site_id,
    r.river,
    r.discharge_cfs,
    r.discharge_rank,
    r.counts_with_discharge,
    r.water_temp_c,
    r.water_temp_rank,
    r.counts_with_water_temp
FROM public.cbc_count AS c
CROSS JOIN LATERAL public.river_on(c.circle_id, c.count_date) AS r
WHERE c.count_date IS NOT NULL;
