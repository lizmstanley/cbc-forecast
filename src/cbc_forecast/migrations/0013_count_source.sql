-- Where each count came from. A circle loaded from an Audubon download can take counts newer
-- than the download from the MOU's published results or from the compiler's own files.
ALTER TABLE public.cbc_count
    ADD COLUMN source text NOT NULL DEFAULT 'mou' CHECK (source IN ('mou', 'audubon', 'file'));

UPDATE public.cbc_count AS c
SET source = circle.source
FROM public.cbc_circle AS circle
WHERE circle.circle_id = c.circle_id AND circle.source <> 'mou';
