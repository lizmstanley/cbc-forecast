-- METAR sky cover codes of each reported layer, lowest first, as IEM gives them, such as
-- 'FEW BKN'. Null when the report gives none.
ALTER TABLE public.weather_hourly ADD COLUMN sky_cover text;
