-- A view cannot know which daily record and time zone belong to a circle, so the function
-- takes them and callers pass the circle's settings.
DROP VIEW public.cbc_count_airport_weather;
DROP FUNCTION public.airport_weather_on(date);

-- One row per hourly station with readings in the window: the target day and the 14 days
-- before it, as local days in the time zone. Snow depth and precipitation come from the daily
-- climate record, because the hourly reports carry no snow depth and, before the 1990s, only
-- some hours carry precipitation.
CREATE FUNCTION public.airport_weather_on(target date, daily_station text, time_zone text)
RETURNS TABLE (
    station text,
    low_f double precision,
    high_f double precision,
    mean_wind_mph double precision,
    freezing_degree_days double precision,
    snow_depth_in double precision,
    precip_in double precision
)
LANGUAGE sql
STABLE
SET search_path = pg_catalog, public
AS $$
    WITH reading AS (
        SELECT
            h.station,
            (h.observed_at AT TIME ZONE time_zone)::date AS local_day,
            h.temperature_f,
            h.wind_speed_kt
        FROM public.weather_hourly AS h
        WHERE h.observed_at >= (target - 14)::timestamp AT TIME ZONE time_zone
            AND h.observed_at < (target + 1)::timestamp AT TIME ZONE time_zone
    ),
    -- A day with fewer than 20 of its 24 hourly readings gets no value: a mean or range from
    -- a few hours would skew toward whatever part of the day was reported.
    day_summary AS (
        SELECT
            r.station,
            r.local_day,
            CASE WHEN count(r.temperature_f) >= 20 THEN min(r.temperature_f) END AS low_f,
            CASE WHEN count(r.temperature_f) >= 20 THEN max(r.temperature_f) END AS high_f,
            CASE WHEN count(r.temperature_f) >= 20 THEN avg(r.temperature_f) END AS mean_f,
            CASE WHEN count(r.wind_speed_kt) >= 20 THEN avg(r.wind_speed_kt) * 1.15078 END
                AS mean_wind_mph
        FROM reading AS r
        GROUP BY r.station, r.local_day
    ),
    prior_days AS (
        SELECT
            d.station,
            CASE
                WHEN count(d.mean_f) = 14 THEN sum(greatest(0, 32 - d.mean_f))
            END AS freezing_degree_days
        FROM day_summary AS d
        WHERE d.local_day < target
        GROUP BY d.station
    )
    SELECT
        s.station,
        t.low_f,
        t.high_f,
        t.mean_wind_mph,
        p.freezing_degree_days,
        w.snow_depth_in,
        w.precip_in
    FROM (SELECT DISTINCT d.station FROM day_summary AS d) AS s
    LEFT JOIN prior_days AS p ON p.station = s.station
    LEFT JOIN day_summary AS t ON t.station = s.station AND t.local_day = target
    LEFT JOIN public.weather_daily AS w ON w.station = daily_station AND w.observed_on = target
$$;
