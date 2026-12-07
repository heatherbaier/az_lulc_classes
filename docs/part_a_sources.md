# Part A: Candidate Sources and Automation Options

Survey of corpora for the regional text corpus (methods.md, Part A), ranked by how well
each can be downloaded automatically. Researched December 2026. Endpoint details marked
"verify" came from secondary sources and should be confirmed before coding against them.

Automation tiers:

- **API**: documented, programmatic access; we can write a collector directly.
- **Bulk**: dataset dumps or gated downloads; one-time pull plus filtering.
- **Scrape**: public web pages or files, no API; needs a polite crawler.
- **Licensed**: vendor platform under a license; text often can't leave the platform.

---

## 1. News

| Source | Tier | Coverage | Access notes | Redistribution |
|---|---|---|---|---|
| **Chronicling America** (LoC) | API | Digitized papers ~1770s–1963, many AZ titles | The old chroniclingamerica.loc.gov API was retired in 2025. Use the loc.gov API: `https://www.loc.gov/collections/chronicling-america/?q=...&fa=location_state:arizona&fo=json`. Page OCR is in the `full_text` field or through the Text Services API. Rate limit is about 20 requests/min. Bulk OCR batches are also offered. | Public domain |
| **Media Cloud** | API | Open-web news, 1.8B+ stories, with source collections by geography (e.g. Arizona state collections) | Free account and API key. Python client `mediacloud`. Returns URLs and metadata, not full text, so a fetch-and-extract step (e.g. `trafilatura`) is needed. Re-ingested in Sept 2025. | Metadata and URLs only |
| **GDELT DOC 2.0** | API | Global online news, 2017+ | `api.gdeltproject.org/api/v2/doc/doc?query=...&mode=artlist&format=json`. No state filter: query by keyword ("Phoenix", "Maricopa", etc.) plus `sourcecountry:US`. Article list modes are limited to roughly a 3-month window per request, so iterate over dates. URLs only. | URLs only |
| **Arizona Mirror** (States Newsroom) | Scrape (RSS/WordPress) | 2018+, state policy, water, land | WordPress site, so the `/wp-json/wp/v2/posts` REST endpoint and RSS feeds are probably available (verify). | CC BY-NC-ND 4.0 (verify on the official site) |
| **Arizona Luminaria** (Tucson) | Scrape (WordPress) | 2021+ | Republishing invited, same WordPress approach. | CC license (verify) |
| **Cronkite News** (ASU / Arizona PBS) | Scrape (WordPress) | 2015+, strong on water and heat | WordPress. ASU-affiliated, which may make a data-sharing request easy. | CC BY-ND 4.0 |
| **AZCIR**, **High Country News**, **Inside Climate News** | Scrape | Investigative, Western land and water | Check each site's republication terms. | Varies |
| **Arizona Republic**, current (Access World News / NewsBank) | Licensed | 1999+ full text | ASU has access, but standard licenses forbid bulk download. NewsBank offers a fee-based "walled garden" text-mining service that requires a project plan. | No |
| **Arizona Republic**, historical (ProQuest TDM Studio) | Licensed | Depends on ASU subscription | TDM Studio Workbench runs Python/R on vendor servers, with datasets up to 2M documents. Only derived data (counts, topics, embeddings) can be exported. Ask ASU Library whether ASU subscribes and whether the Republic is included. | Derived data only |
| **Arizona Republic 1900–2019** (newspapers.com) | Licensed | Page scans | No API. Not suitable for automation. | No |

**Recommendation.** Build the open news pipeline first. That means Chronicling America for
the historical layer, Media Cloud plus GDELT for discovering URLs, and the CC-licensed
Arizona outlets for text we can release. In parallel, ask ASU Library about TDM Studio or
NewsBank for the Republic. Treat it as a non-released "licensed" slice, where we publish
passage IDs and derived statistics only.

---

## 2. Planning documents

| Source | Tier | Access notes |
|---|---|---|
| **MAG Existing Land Use** (2022 and earlier vintages) | API (ArcGIS REST) | `services1.arcgis.com/MdyCMZnX1raZ7TS3/ArcGIS/rest/services/MAG_Land_Use_Viewer/FeatureServer/10/query?f=geojson`, paginated at 2,000 records per request. The class codes and definitions belong in the **seed vocabulary** for Part B, and in Tier 3 ancillary data for Part D. The text documentation and reports on azmag.gov have to be scraped. |
| **MAG reports** (Regional Transportation Plan, socioeconomic projections, etc.) | Scrape | azmag.gov document library has no API. Crawl for PDFs. |
| **City general plans** (Phoenix, Tucson, Mesa, Chandler, Gilbert, Scottsdale, Glendale, Tempe, Peoria, Surprise, Goodyear, Buckeye, Flagstaff, Yuma, Casa Grande, Maricopa…) | Scrape + Wayback | No common API. Keep a hand-curated `sources/plans.yaml` with plan PDF URLs and adoption year. Use the **Internet Archive CDX API** (`web.archive.org/cdx/search/cdx?url=<domain>/*&filter=mimetype:application/pdf&output=json&collapse=urlkey`) to recover earlier plan editions. This gives us the time dimension. |
| **County comprehensive plans** (Maricopa, Pima, Pinal, Yavapai, Coconino, Yuma) | Scrape + Wayback | Same approach. |
| **City and county open data hubs** (ArcGIS Hub) | API | Zoning and land use layers with code tables. Code definitions are useful for the seed vocabulary. |

---

## 3. Policy and regulatory documents

| Source | Tier | Access notes |
|---|---|---|
| **ADWR**: AMA management plans (1st–5th) for Phoenix, Tucson, Pinal, Prescott, and Santa Cruz | Scrape | Plans are linked from `azwater.gov/ama` and the per-AMA pages. Many other records are in ADWR's **DocuShare** public repository. DocuShare sometimes exposes a browsable/REST interface (verify). Also see the ADWR Open Data Portal for spatial data. |
| **Arizona State Land Department** | Scrape | Planning and disposition documents, no API found. |
| **Arizona Corporation Commission eDocket** (utility Integrated Resource Plans, solar siting) | Scrape | `edocket.azcc.gov` has no public API, and search returns at most 500 results. IRPs are filed every ~3 years by APS, TEP, and UNS, so a small, hand-listed set of docket numbers is manageable. |
| **Federal Register** | API | `federalregister.gov/api/v1/documents.json?conditions[agencies][]=reclamation-bureau&conditions[term]=arizona`. Free, no key. Full text is available as XML/HTML. Covers BLM, Reclamation, FWS, and USFS notices. |
| **GovInfo** (GPO) | API + Bulk | Free api.data.gov key. Federal Register XML bulk data from 2000 on, CFR, Congressional reports. |
| **Regulations.gov v4** | API | Free api.data.gov key (1,000 requests/hr). Dockets and documents with `include=attachments` for PDFs. Useful for Reclamation and EPA Colorado River and AZ dockets. |
| **NEPATEC 2.0 / 3.0** (PNNL, Hugging Face) | Bulk | **High value.** 120k+ NEPA documents (EIS, EA, CE) from 60+ agencies with page-level text and metadata, loadable with `datasets`. Gated: requires accepting terms on Hugging Face. Filter to AZ projects (BLM, USFS, Reclamation, DOE solar and transmission). This largely replaces scraping the EPA EIS database and BLM ePlanning. |
| **EPA EIS Database** | Scrape | All EISs since 1987, with PDFs since Oct 2012. No API. Use only to fill gaps in NEPATEC. |
| **BLM National NEPA Register** (eplanning.blm.gov) | Scrape | Redesigned Jan 2026. USGS published a download-automation script, which probably needs updating after the redesign. Also has Resource Management Plans (Phoenix, Safford, Lower Sonoran, etc.). |
| **USFS projects** (Tonto, Coconino, Prescott, Kaibab, Coronado, Apache-Sitgreaves) | Scrape | Forest plan revisions and project pages. Documents are often in Box folders. Some coverage is in NEPATEC. |
| **Reclamation RISE** (data.usbr.gov) | API | Mostly numeric/time-series (hydrology), not text. Useful later as ancillary data, not for the corpus. Text from Reclamation (Colorado River post-2026 guidelines EIS, etc.) comes from NEPATEC, the Federal Register, and usbr.gov. |
| **Arizona Legislature via LegiScan** | API + Bulk | Free API key (30k queries/month). Weekly JSON dataset ZIPs per session from 2010. Bill text covers groundwater, ag-to-urban, and the "Ag-to-Urban" program. CC BY 4.0. |

---

## 4. Research literature

| Source | Tier | Access notes |
|---|---|---|
| **OpenAlex** | API | Free. As of 2025, a free API key is recommended. Use `search=` (title/abstract/fulltext) plus `filter=` on concepts/topics, `authorships.institutions.country_code:US`, and year. There's no geographic filter on study *location*, so query with place terms ("Phoenix", "Sonoran Desert", "Salt River", "Arizona", "Colorado River") and filter locally. Abstracts come as `abstract_inverted_index` and have to be rebuilt. Python: `pyalex`. |
| **Semantic Scholar** | API + Bulk | Free key. Bulk "abstracts" dataset (~100M) and S2ORC open-access full text. Use it to fill in abstracts OpenAlex lacks. |
| **CORE** | API | Free key. Open-access full text (tens of millions). Good for theses and repository papers. |
| **CAP LTER / EDI** | API | PASTA+ REST API (`pasta.lternet.edu`). Search scope `knb-lter-cap`. Dataset abstracts and methods (EML) are short, highly relevant land-cover text, and CAP LTER's land cover classes are already in the seed vocabulary. |
| **ASU KEEP / UA Repository / WRRC** | Scrape (OAI-PMH) | Institutional repositories usually expose OAI-PMH. Theses and Water Resources Research Center reports. |

---

## 5. Historical and other

| Source | Tier | Access notes |
|---|---|---|
| **Arizona Memory Project** (State Library) | API (CONTENTdm, verify) | CONTENTdm web services (`dmwebservices`) often expose an OCR `full` field. Holds historical state documents and reports. Pull item by item. |
| **Internet Archive** (texts) | API | `internetarchive` Python package. Government documents and older plans. |
| **HathiTrust** | API / Research Center | Public-domain AZ government documents and full text through the HTRC for in-copyright derived data. |

---

## Proposed build order

1. **Open APIs (start now):** OpenAlex, Chronicling America, Federal Register, LegiScan,
   NEPATEC (AZ filter), CAP LTER/EDI. These are all keyless or free-key, and they establish the
   common collector interface and Parquet schema.
2. **News discovery:** Media Cloud plus GDELT for URLs, `trafilatura` to extract them, with
   CC-licensed AZ outlets flagged `releasable=true`.
3. **Curated scraping:** `sources/*.yaml` lists for city and county plans, ADWR AMA plans,
   ACC IRP dockets, and MAG reports, plus a Wayback CDX helper for earlier editions.
4. **Licensed:** an ASU Library request about TDM Studio or NewsBank for the Arizona Republic.

## Accounts and keys to request

- api.data.gov (GovInfo, Regulations.gov)
- Media Cloud
- LegiScan
- Semantic Scholar, CORE
- OpenAlex (free key, for polite pool / higher limits)
- Hugging Face account accepting the NEPATEC terms
- ASU Library: TDM Studio / NewsBank text-mining inquiry

## Release considerations

Each record gets a `license` and `releasable` field. Public-domain sources (LoC, federal),
CC BY sources (LegiScan, CC BY outlets) and open-access abstracts can be released as text.
For ND/NC-licensed news, plan to release URLs, metadata and passage IDs, and keep the full
text out of the release. Licensed vendor content is released as derived data only.

## Sources consulted

- LoC Chronicling America API: https://www.loc.gov/apis/additional-apis/chronicling-america-api/ ; Text Services: https://www.loc.gov/apis/micro-services/text-services
- LoC data-exploration notebook: https://libraryofcongress.github.io/data-exploration/loc.gov%20JSON%20API/Chronicling_America/README.html
- ProQuest TDM Studio: https://about.proquest.com/en/products-services/TDM-Studio
- ASU Library, Arizona Republic access: https://askalibrarian.asu.edu/faq/343987 ; ASU news guide: https://libguides.asu.edu/news
- UChicago newspaper text mining guide: https://guides.lib.uchicago.edu/usnews/textmining
- Media Cloud 2.0 paper: https://ojs.aaai.org/index.php/ICWSM/article/view/42778
- GDELT DOC 2.0: https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/
- Federal Register API: https://www.federalregister.gov/reader-aids/developer-resources/rest-api
- GovInfo developers: https://govinfo.gov/developers
- Regulations.gov API: https://open.gsa.gov/api/regulationsgov/
- NEPATEC 2.0: https://huggingface.co/datasets/PNNL/NEPATEC2.0 ; https://www.pnnl.gov/publications/nepatec-v20-standardized-metadata-and-text-corpus-national-environmental-policy-act
- EPA EIS Database: https://cdxapps.epa.gov/cdx-enepa-II/public/action/eis/search
- BLM NEPA Register: https://eplanning.blm.gov/ ; USGS download script: https://www.usgs.gov/software/code-automating-document-downloads-bureau-land-managements-national-nepa-register
- ACC eDocket guide: https://edocket.azcc.gov/assets/eDocketReferenceGuide.pdf
- ADWR AMAs: https://www.azwater.gov/ama
- MAG Existing Land Use layer: https://services1.arcgis.com/MdyCMZnX1raZ7TS3/ArcGIS/rest/services/MAG_Land_Use_Viewer/FeatureServer/10
- Reclamation RISE API: https://data.usbr.gov/rise-api
- LegiScan Arizona datasets: https://legiscan.com/AZ/datasets
- OpenAlex filtering: https://help.openalex.org/api/filtering/ ; work object: https://docs.openalex.org/api-entities/works/work-object
- Semantic Scholar datasets: https://api.semanticscholar.org/datasets/v1/release/latest ; CORE API: https://www.core.ac.uk/services/api
- CAP LTER data portal: https://globalfutures.asu.edu/caplter/data-portal ; EDIutils: https://cran.r-project.org/web/packages/EDIutils/refman/EDIutils.html
- Wayback CDX server: https://github.com/internetarchive/wayback/blob/master/wayback-cdx-server/README.md
- Cronkite News republishing: https://cronkitenews.azpbs.org/?p=84553 ; Arizona Luminaria: https://azluminaria.org/?p=24890
- USFS Tonto projects: https://fs.usda.gov/r03/tonto/projects
- Arizona Memory Project / CONTENTdm notes: https://evanwill.github.io/_drafts/notes/contentdm-tips.html
