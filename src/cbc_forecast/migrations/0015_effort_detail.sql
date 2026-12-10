-- Effort beyond party hours, from an Audubon download's effort reports; null when the source
-- doesn't give it.
ALTER TABLE public.cbc_count
    ADD COLUMN foot_miles numeric CHECK (foot_miles >= 0),
    ADD COLUMN car_miles numeric CHECK (car_miles >= 0),
    ADD COLUMN feeder_hours numeric CHECK (feeder_hours >= 0),
    ADD COLUMN owling_hours numeric CHECK (owling_hours >= 0),
    ADD COLUMN owling_miles numeric CHECK (owling_miles >= 0);
