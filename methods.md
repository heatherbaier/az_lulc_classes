# Methodology for a Text-Derived Southwest LULC Class Scheme

This document covers paper one, which builds a regionally grounded LULC class scheme from text and validates it. The labeled dataset and modeling work are left for paper two.

---

## Part A. Regional corpus

**Output.** A curated, versioned corpus with metadata, which can be released with the paper.

1. **Collect by source type.**
   - News from the Arizona Republic archives through ASU's ProQuest or NewsBank, plus Chronicling America for older papers.
   - Planning documents such as city general plans, MAG reports and Existing Land Use documentation, and county comprehensive plans.
   - Policy and regulatory documents from ADWR (Arizona Department of Water Resources) on its Active Management Areas (AMAs), the Arizona State Land Department, utility resource plans filed with the Arizona Corporation Commission, and federal agencies like BLM and Reclamation.
   - Research abstracts pulled from the OpenAlex API with a Southwest/Arizona geographic filter.
2. **Extract and OCR** with `docling` or `marker` for PDFs and `ocrmypdf`/Tesseract for scanned older plans.
3. **Deduplicate** with MinHash (`datasketch`), since news syndication and plan revisions create a lot of near-duplicates.
4. **Attach metadata** for source type, date, jurisdiction, author agency and topic domain (water, heat, energy, housing, habitat). Store as Parquet.
5. **Filter to land-relevant passages.** Split documents into passages, then keep those that match a seed lexicon or score high on a small embedding-based relevance classifier. This keeps budget documents and sports coverage out of everything downstream.

---

## Part B. Text mining for candidate concepts

**Output.** An inventory of candidate land concepts with counts by source type and time period. This is the evidence everything later rests on.

1. **Build a seed vocabulary** from Chesapeake's 54 classes, NLCD, Anderson, LBCS, MAG's land use codes and CAP LTER's classes. Its job is to anchor the extraction, not to restrict it.
2. **Extract candidate terms** with spaCy noun chunks, phrase mining (gensim `Phrases` or AutoPhrase) and KeyBERT. Add GLiNER for zero-shot tagging of land-type entities so it can surface terms that aren't in the seed list.
3. **Embed and cluster** with sentence-transformers and BERTopic. Use `topics_over_time` for when concepts emerge and `topics_per_class` for differences by source type.
4. **Map co-occurrence networks** in networkx to see which concepts travel together (fallowing with groundwater and the Colorado River, for example).
5. **Compute salience metrics.** These are frequency normalized by source type and decade, burst detection (Kleinberg) for when a concept appears, and the news versus planning-document comparison as its own signal.

---

## Part C. LLM organization into a hierarchy

**Output.** A draft class scheme where every class has a definition, a cover/use breakdown and links to its supporting passages.

1. **Run a TnT-LLM-style loop over the clusters, not raw text.** The LLM summarizes each cluster, drafts a taxonomy, revises it over minibatches ordered by time period, and then does a final review pass.
2. **Force structured output** with a JSON schema validated by pydantic. Each class gets a name, definition, parent, EAGLE-style breakdown (land cover component, land use attribute, other characteristics), supporting passage IDs and counts by source type. A class with no supporting passages is dropped.
3. **Map to the reference schemes.** Tag each class as keep, split, merge or new relative to Chesapeake's 54 classes, NLCD and LBCS. This crosswalk becomes a central table in the paper.
4. **Run with several models** (Claude or GPT, plus an open model like Qwen or Llama) and several random seeds, and save every run for Part E.
5. **Watch for inflation.** LLM-generated taxonomies tend to come out far larger than human-built ones, so cap the hierarchy depth and track node counts.

---

## Part D. Observability gate

**Output.** The screened scheme, with each class assigned a tier and a decision rule. This is a reusable contribution in its own right.

1. **Assign each class a tier**, starting from an LLM draft that you then check by hand.
   - **Tier 1.** Visible in NAIP alone.
   - **Tier 2.** Needs LiDAR or multiple NAIP dates (fallowing, for example).
   - **Tier 3.** Needs ancillary data such as MAG's Existing Land Use, assessor parcel codes, SRP and CAP canal data, mine permits, the USPVDB solar facility database, or the Cropland Data Layer.
   - **Tier 4.** Not mappable, so it's kept as an attribute only.
2. **Run an annotation pilot.** Label a stratified sample of 300 to 500 NAIP chips in Label Studio or CVAT with 2 or 3 annotators who work from written decision rules.
3. **Measure agreement per class** with Fleiss or Cohen's kappa. Classes below a threshold get merged, rewritten or moved down a tier.
4. **Optionally check spectral separability** with Jeffries-Matusita distance or a confusion matrix from a quick random forest, to back up the annotator results.

---

## Part E. Validating the scheme

**Output.** The evidence that the scheme is sound. Together with Parts A through D, this completes paper one.

1. **Recovery test.** Run the whole pipeline on a Chesapeake-region corpus (Maryland and Virginia plans plus regional news) and compare the result to the 54 classes, using matched-class recall and hierarchy agreement (taxonomy F1 or tree edit distance).
2. **Robustness checks.** Compare outputs across models and random seeds, run bootstrap subsamples of the corpus, and drop one source type at a time to see what news alone contributes.
3. **Coverage test.** Measure what share of held-out documents' land concepts the scheme can represent.
4. **Expert check.** Run a short Delphi-style review or Qualtrics survey with people from MAG, ADWR, cities and CAP LTER. Report overlap, omissions and what experts added or removed.
5. **Comparison table.** Count, for each need domain, how many relevant classes NLCD, Chesapeake, MAG and your scheme each have.

---

## Sequencing

Parts A and B can start right away, and a student could own most of Part A. Do a quick version of the Part D annotation pilot early, even with a rough class list. If annotators can't separate xeriscape from bare desert, that needs to be known before the scheme is built around the distinction.
