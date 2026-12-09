-- The center an Audubon download gives; null for other sources. `center` stays the one the
-- circle's settings give, which load-land-cover sets with the boundary.
ALTER TABLE public.cbc_circle ADD COLUMN audubon_center public.geometry(Point, 4326);

-- Audubon's weather report records cloud and precipitation in terms the MOU's values don't
-- match: partly clear, cloudy, local fog, heavy rain, and rain with snow.
ALTER TABLE public.cbc_count_weather
    DROP CONSTRAINT cbc_count_weather_cloud_am_check,
    DROP CONSTRAINT cbc_count_weather_cloud_pm_check,
    DROP CONSTRAINT cbc_count_weather_precipitation_am_check,
    DROP CONSTRAINT cbc_count_weather_precipitation_pm_check,
    ADD CONSTRAINT cbc_count_weather_cloud_am_check CHECK (cloud_am IN (
        'clear', 'partly_clear', 'partly_cloudy', 'mostly_cloudy', 'cloudy', 'overcast',
        'light_fog', 'local_fog', 'moderate_fog', 'thick_fog', 'fog')),
    ADD CONSTRAINT cbc_count_weather_cloud_pm_check CHECK (cloud_pm IN (
        'clear', 'partly_clear', 'partly_cloudy', 'mostly_cloudy', 'cloudy', 'overcast',
        'light_fog', 'local_fog', 'moderate_fog', 'thick_fog', 'fog')),
    ADD CONSTRAINT cbc_count_weather_precipitation_am_check CHECK (precipitation_am IN (
        'none', 'light', 'light_rain', 'heavy_rain', 'light_snow', 'heavy_snow',
        'rain_and_snow')),
    ADD CONSTRAINT cbc_count_weather_precipitation_pm_check CHECK (precipitation_pm IN (
        'none', 'light', 'light_rain', 'heavy_rain', 'light_snow', 'heavy_snow',
        'rain_and_snow'));
