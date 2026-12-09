CREATE EXTENSION IF NOT EXISTS postgis;

-- Null until load-land-cover runs for the circle.
ALTER TABLE public.cbc_circle
    ADD COLUMN center public.geometry(Point, 4326),
    ADD COLUMN boundary public.geometry(Polygon, 4326),
    ADD CONSTRAINT cbc_circle_center_boundary_check
        CHECK ((center IS NULL) = (boundary IS NULL));

CREATE TABLE public.land_cover_share (
    circle_id integer NOT NULL REFERENCES public.cbc_circle (circle_id) ON DELETE CASCADE,
    year integer NOT NULL CHECK (year >= 1985),
    nlcd_class smallint NOT NULL,
    class_name text NOT NULL,
    pixel_count integer NOT NULL CHECK (pixel_count > 0),
    share double precision NOT NULL CHECK (share > 0 AND share <= 1),
    PRIMARY KEY (circle_id, year, nlcd_class)
);
