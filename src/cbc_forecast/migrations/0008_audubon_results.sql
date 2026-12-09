-- Audubon circle ids start far above MOU circle ids, so the two never collide.
ALTER TABLE public.cbc_circle
    ADD COLUMN source text NOT NULL DEFAULT 'mou' CHECK (source IN ('mou', 'audubon')),
    ADD COLUMN audubon_code text UNIQUE CHECK (audubon_code <> ''),
    ADD CONSTRAINT cbc_circle_source_fields_check CHECK (
        (source = 'audubon') = (audubon_code IS NOT NULL)
        AND (source = 'audubon') = (circle_id >= 1000000)
    );

CREATE SEQUENCE public.audubon_circle_id START 1000000 OWNED BY public.cbc_circle.circle_id;

-- Null when the source gives no party hours.
ALTER TABLE public.cbc_count ADD COLUMN party_hours numeric CHECK (party_hours > 0);

-- Audubon rows have no MOU bird id, and some have no scientific name.
ALTER TABLE public.cbc_species_count
    DROP CONSTRAINT cbc_species_count_pkey,
    ALTER COLUMN mou_bird_id DROP NOT NULL,
    ALTER COLUMN scientific_name DROP NOT NULL,
    ADD CONSTRAINT cbc_species_count_mou_bird_key UNIQUE (circle_id, count_number, mou_bird_id);

CREATE UNIQUE INDEX cbc_species_count_reported_name_key
    ON public.cbc_species_count (circle_id, count_number, reported_name)
    WHERE mou_bird_id IS NULL;
