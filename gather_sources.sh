azcorpus fetch openalex -q '("Salt River" OR "Gila River") AND (riparian OR canal OR irrigation) AND Arizona' -p from_year=1980 --data-dir /data/hbaier/azcorpus

azcorpus fetch federal_register --config sources/queries.yaml --data-dir /data/hbaier/azcorpus

azcorpus fetch nepatec --config sources/queries.yaml --data-dir /data/hbaier/azcorpus

azcorpus build v0.1 --data-dir /data/hbaier/azcorpus