-- The date of the Audubon files a circle loaded from, which Audubon's data citation gives as
-- the date accessed; null for a circle loaded from the MOU's published results.
ALTER TABLE public.cbc_circle ADD COLUMN audubon_accessed_on date;
