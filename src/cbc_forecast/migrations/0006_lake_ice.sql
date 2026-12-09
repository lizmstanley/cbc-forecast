CREATE TABLE public.lake (
    dnr_lake_id text PRIMARY KEY CHECK (dnr_lake_id ~ '^[0-9]{8}$'),
    name text NOT NULL,
    location public.geometry(Point, 4326) NOT NULL
);

CREATE TABLE public.lake_ice_report (
    dnr_lake_id text NOT NULL REFERENCES public.lake (dnr_lake_id) ON DELETE CASCADE,
    event text NOT NULL CHECK (event IN ('ice_in', 'ice_out')),
    reported_on date NOT NULL,
    source text NOT NULL CHECK (source <> ''),
    -- Six months back puts a December or January ice-in and the next spring's ice-out in one
    -- winter, numbered like the MOU's count year.
    winter integer NOT NULL
        GENERATED ALWAYS AS (extract(year FROM reported_on - interval '6 months')::integer) STORED,
    PRIMARY KEY (dnr_lake_id, event, reported_on, source)
);

-- One row per stored lake. Frozen is whether the lake's latest report on or before the target
-- is an ice-in, false when its winter's first ice-in comes later, and null when DNR has no
-- ice-in for that winter. Past winters are those before the target's winter with an ice-in,
-- judged the same way on the same day of the season. Meant for count season: many springs
-- have no ice-out report, so a spring date can read frozen.
CREATE FUNCTION public.lake_ice_on(target date)
RETURNS TABLE (
    dnr_lake_id text,
    name text,
    ice_in date,
    ice_out date,
    frozen boolean,
    past_winters integer,
    past_winters_frozen integer,
    typical_ice_in date
)
LANGUAGE sql
STABLE
SET search_path = pg_catalog, public
AS $$
    WITH season AS (
        SELECT
            extract(year FROM target - interval '6 months')::integer AS winter,
            target - make_date(extract(year FROM target - interval '6 months')::integer, 7, 1)
                AS day_of_season
    ),
    report AS (
        SELECT
            r.dnr_lake_id,
            r.event,
            r.reported_on,
            r.winter,
            r.reported_on - make_date(r.winter, 7, 1) AS day_of_season
        FROM public.lake_ice_report AS r
        CROSS JOIN season AS s
        WHERE r.winter <= s.winter
    ),
    lake_winter AS (
        SELECT
            r.dnr_lake_id,
            r.winter,
            min(r.reported_on) FILTER (WHERE r.event = 'ice_in') AS ice_in,
            min(r.day_of_season) FILTER (WHERE r.event = 'ice_in') AS ice_in_day,
            max(r.reported_on) FILTER (WHERE r.event = 'ice_out') AS ice_out,
            (array_agg(r.event ORDER BY r.reported_on DESC, r.event)
                FILTER (WHERE r.day_of_season <= s.day_of_season))[1] AS latest_event
        FROM report AS r
        CROSS JOIN season AS s
        GROUP BY r.dnr_lake_id, r.winter
    ),
    judged AS (
        SELECT
            w.dnr_lake_id,
            w.winter,
            w.ice_in,
            w.ice_in_day,
            w.ice_out,
            CASE
                WHEN w.ice_in IS NULL THEN NULL
                WHEN w.latest_event IS NOT NULL THEN w.latest_event = 'ice_in'
                ELSE false
            END AS frozen
        FROM lake_winter AS w
    ),
    past AS (
        SELECT
            j.dnr_lake_id,
            count(*)::integer AS past_winters,
            count(*) FILTER (WHERE j.frozen)::integer AS past_winters_frozen,
            percentile_disc(0.5) WITHIN GROUP (ORDER BY j.ice_in_day) AS typical_ice_in_day
        FROM judged AS j
        CROSS JOIN season AS s
        WHERE j.winter < s.winter AND j.ice_in IS NOT NULL
        GROUP BY j.dnr_lake_id
    )
    SELECT
        l.dnr_lake_id,
        l.name,
        j.ice_in,
        j.ice_out,
        j.frozen,
        coalesce(p.past_winters, 0),
        coalesce(p.past_winters_frozen, 0),
        make_date(s.winter, 7, 1) + p.typical_ice_in_day
    FROM public.lake AS l
    CROSS JOIN season AS s
    LEFT JOIN judged AS j ON j.dnr_lake_id = l.dnr_lake_id AND j.winter = s.winter
    LEFT JOIN past AS p ON p.dnr_lake_id = l.dnr_lake_id
$$;

CREATE VIEW public.cbc_count_lake_ice AS
SELECT
    c.circle_id,
    c.count_number,
    c.count_year,
    c.count_date,
    i.dnr_lake_id,
    i.name,
    -- Null until load-land-cover stores the circle's boundary.
    public.ST_Covers(ci.boundary, l.location) AS is_inside_circle,
    i.ice_in,
    i.ice_out,
    i.frozen,
    i.past_winters,
    i.past_winters_frozen,
    i.typical_ice_in
FROM public.cbc_count AS c
JOIN public.cbc_circle AS ci ON ci.circle_id = c.circle_id
CROSS JOIN LATERAL public.lake_ice_on(c.count_date) AS i
JOIN public.lake AS l ON l.dnr_lake_id = i.dnr_lake_id
WHERE c.count_date IS NOT NULL;

CREATE VIEW public.cbc_count_lake_ice_total AS
SELECT
    circle_id,
    count_number,
    count_year,
    count_date,
    count(*)::integer AS lakes,
    count(frozen)::integer AS lakes_known,
    count(*) FILTER (WHERE frozen)::integer AS lakes_frozen
FROM public.cbc_count_lake_ice
GROUP BY circle_id, count_number, count_year, count_date;
