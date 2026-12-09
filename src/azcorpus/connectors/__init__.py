"""Connector registry. To add a source: write a Connector subclass and list it here."""

from azcorpus.connectors.base import Connector
from azcorpus.connectors.chronam import ChronAmConnector
from azcorpus.connectors.federal_register import FederalRegisterConnector
from azcorpus.connectors.legiscan import LegiScanConnector
from azcorpus.connectors.nepatec import NepatecConnector
from azcorpus.connectors.openalex import OpenAlexConnector
from azcorpus.connectors.wordpress import AzLuminariaConnector, AzMirrorConnector, CronkiteNewsConnector

REGISTRY: dict[str, type[Connector]] = {
    c.name: c
    for c in (
        OpenAlexConnector,
        ChronAmConnector,
        FederalRegisterConnector,
        NepatecConnector,
        LegiScanConnector,
        CronkiteNewsConnector,
        AzLuminariaConnector,
        AzMirrorConnector,
    )
}


def get_connector(name: str) -> type[Connector]:
    try:
        return REGISTRY[name]
    except KeyError:
        raise SystemExit(f"Unknown source '{name}'. Available: {', '.join(sorted(REGISTRY))}")


__all__ = ["Connector", "REGISTRY", "get_connector"]
