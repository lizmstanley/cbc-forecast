-- Null when the report gives no value. A report with no gust had none worth reporting.
ALTER TABLE public.weather_hourly
    ADD COLUMN wind_direction_deg double precision
        CHECK (wind_direction_deg >= 0 AND wind_direction_deg <= 360),
    ADD COLUMN gust_kt double precision CHECK (gust_kt >= 0),
    -- METAR present-weather codes as IEM gives them, such as '-SN BR'.
    ADD COLUMN present_weather text;
