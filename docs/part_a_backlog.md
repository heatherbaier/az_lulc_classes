# Part A backlog

Part A's infrastructure is done (connectors, build stages, place tags, `inspect`).
These are deferred and can be added at any time without changing later parts:
a new source is one connector file plus a section in `sources/queries.yaml`, and
the next `azcorpus build` picks it up.

## Sources to fetch with existing connectors
- `chronam`: historical newspapers (the only pre-1970 layer). Slow (~3 s/request); run as a batch job.
- `legiscan`: needs a free `LEGISCAN_API_KEY`.
- `az_mirror`: blocked from cloud IPs; try from the ASU network.

## Sources needing new connectors (methods.md A.1)
- City and county general plans, MAG reports and Existing Land Use documentation
  (curated URL lists + Wayback CDX for earlier editions; PDFs).
- ADWR AMA management plans, Arizona State Land Department, ACC utility IRPs.
- Arizona Republic: ask ASU Library about ProQuest TDM Studio or NewsBank text mining
  (derived data only; not releasable).
- Media Cloud / GDELT for wider news discovery (URLs only; needs trafilatura).

## Pipeline items
- PDF extraction and OCR (`docling`, `ocrmypdf`) for the planning-document connectors.
- Embedding-based relevance classifier (methods.md A.5), to complement the seed lexicon.
- Topic-domain metadata (water, heat, energy, housing, habitat) per passage (A.4).
- Verify the Chesapeake, MAG and CAP LTER term lists in `sources/seed_lexicon.yaml`
  (written from memory; marked partial/approximate).
- Spanish lexicon, if Spanish news passages (Luminaria) should count.
- Check `inspect` output for letter-spacing repairs on NEPATEC (v0.5).
