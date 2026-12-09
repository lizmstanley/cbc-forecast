CREATE TABLE public.cbc_circle (
    circle_id integer PRIMARY KEY CHECK (circle_id > 0),
    name text NOT NULL
);

CREATE TABLE public.cbc_count (
    circle_id integer NOT NULL REFERENCES public.cbc_circle (circle_id) ON DELETE CASCADE,
    count_number integer NOT NULL CHECK (count_number > 0),
    count_year integer NOT NULL,
    -- Null when the published results give no date.
    count_date date,
    -- Null when no species chart gives a participant count for the year.
    participants integer CHECK (participants > 0),
    PRIMARY KEY (circle_id, count_number),
    UNIQUE (circle_id, count_year),
    CHECK (count_date IS NULL OR extract(year FROM count_date) IN (count_year, count_year + 1))
);

CREATE TABLE public.cbc_species_count (
    circle_id integer NOT NULL,
    count_number integer NOT NULL,
    mou_bird_id integer NOT NULL,
    reported_name text NOT NULL,
    scientific_name text NOT NULL,
    species text NOT NULL,
    -- Null for a species seen only in count week.
    number_seen integer CHECK (number_seen >= 0),
    is_count_week boolean NOT NULL,
    PRIMARY KEY (circle_id, count_number, mou_bird_id),
    FOREIGN KEY (circle_id, count_number)
        REFERENCES public.cbc_count (circle_id, count_number) ON DELETE CASCADE,
    CHECK (number_seen IS NOT NULL OR is_count_week)
);

CREATE INDEX cbc_species_count_species_idx ON public.cbc_species_count (species);
