-- Ordered from open water to fully frozen, so levels compare with < and >.
CREATE TYPE public.ice_cover AS ENUM (
    'open', 'mostly_open', 'partly_open', 'partly_frozen', 'mostly_frozen', 'frozen'
);

CREATE TABLE public.cbc_count_weather (
    circle_id integer NOT NULL,
    count_number integer NOT NULL,
    low_temp_f smallint,
    high_temp_f smallint,
    wind_low_mph smallint CHECK (wind_low_mph >= 0),
    wind_low_direction text CHECK (wind_low_direction IN (
        'n', 'ne', 'e', 'se', 'sse', 's', 'ssw', 'sw', 'w', 'nw', 'calm', 'variable')),
    wind_high_mph smallint CHECK (wind_high_mph >= 0),
    wind_high_direction text CHECK (wind_high_direction IN (
        'n', 'ne', 'e', 'se', 'sse', 's', 'ssw', 'sw', 'w', 'nw', 'calm', 'variable')),
    snow_depth_in numeric(5, 2) CHECK (snow_depth_in >= 0),
    lake_ice public.ice_cover,
    stream_ice public.ice_cover,
    cloud_am text CHECK (cloud_am IN (
        'clear', 'partly_cloudy', 'mostly_cloudy', 'overcast',
        'light_fog', 'moderate_fog', 'thick_fog', 'fog')),
    cloud_pm text CHECK (cloud_pm IN (
        'clear', 'partly_cloudy', 'mostly_cloudy', 'overcast',
        'light_fog', 'moderate_fog', 'thick_fog', 'fog')),
    precipitation_am text CHECK (precipitation_am IN (
        'none', 'light', 'light_rain', 'light_snow', 'heavy_snow')),
    precipitation_pm text CHECK (precipitation_pm IN (
        'none', 'light', 'light_rain', 'light_snow', 'heavy_snow')),
    PRIMARY KEY (circle_id, count_number),
    FOREIGN KEY (circle_id, count_number)
        REFERENCES public.cbc_count (circle_id, count_number) ON DELETE CASCADE
);
