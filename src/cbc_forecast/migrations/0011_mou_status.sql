-- Null for results that come with no MOU species table, such as Audubon files.
ALTER TABLE public.cbc_species_count
    ADD COLUMN mou_status text CHECK (mou_status IN ('plain', 'occasional', 'rare', 'first'));
