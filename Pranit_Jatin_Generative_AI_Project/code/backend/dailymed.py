"""Read-only medication evidence from DailyMed, with application-owned links."""
from collections import OrderedDict, deque
from html import unescape
import re
from time import monotonic
from urllib.parse import urlsplit
from uuid import UUID
from xml.etree import ElementTree

import httpx

DAILYMED = "https://dailymed.nlm.nih.gov/dailymed"
NS = {"hl7": "urn:hl7-org:v3"}
SECTIONS = {
    "34067-9": "Indications and usage",
    "34071-1": "Warnings",
    "43685-7": "Warnings and precautions",
    "34084-4": "Adverse reactions",
    "34070-3": "Contraindications",
    "34073-7": "Drug interactions",
    "34066-1": "Boxed warning",
    "42229-5": "Supplemental section",
}
TOPICS = {
    "effects": {"34084-4", "34071-1"},
    "warnings": {"34066-1", "34071-1", "43685-7", "34070-3"},
    "uses": {"34067-9"},
    "interactions": {"34073-7"},
    "overview": set(SECTIONS) - {"42229-5"},
}
_topic_cache = OrderedDict()
_topic_requests = deque()


def label_items(content):
    values = []
    for list_element in content.findall("hl7:list", NS):
        for item in list_element.findall("hl7:item", NS):
            cleaned = re.sub(r"\s+", " ", " ".join(item.itertext())).strip()
            if cleaned:
                values.append(cleaned[:600])
    return values[:12]


async def search_health_topics(client, query):
    key = query.casefold()
    now = monotonic()
    if (cached := _topic_cache.get(key)) and cached[0] > now:
        return cached[1]
    while _topic_requests and _topic_requests[0] < now - 60:
        _topic_requests.popleft()
    if len(_topic_requests) >= 80:
        raise ValueError("MedlinePlus lookup limit reached.")
    _topic_requests.append(now)
    response = await client.get("https://wsearch.nlm.nih.gov/ws/query", params={
        "db": "healthTopics", "term": query, "retmax": 3, "rettype": "brief", "tool": "medscope",
    })
    response.raise_for_status()
    payload = response.content
    if len(payload) > 1_000_000 or b"<!ENTITY" in payload.upper():
        raise ValueError("Unexpected MedlinePlus response.")
    topics = []
    for document in ElementTree.fromstring(payload).findall("./list/document"):
        url = document.get("url", "")
        destination = urlsplit(url)
        if destination.scheme != "https" or destination.netloc != "medlineplus.gov":
            continue
        fields = {}
        for node in document.findall("content"):
            raw = unescape(" ".join(node.itertext()))
            fields[node.get("name", "").casefold()] = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw)).strip()
        if fields.get("title") and fields.get("fullsummary"):
            topics.append({"title": fields["title"], "url": url, "section": "Health topic summary",
                           "excerpt": fields["fullsummary"][:2000]})
    _topic_cache[key] = (now + 43200, topics)
    _topic_cache.move_to_end(key)
    if len(_topic_cache) > 256:
        _topic_cache.popitem(last=False)
    return topics


async def resolve_products(client, query):
    response = await client.get(
        f"{DAILYMED}/services/v2/spls.json", params={"drug_name": query, "pagesize": 8},
    )
    response.raise_for_status()
    products = []
    for item in response.json().get("data", []):
        try:
            setid = str(UUID(item["setid"]))
        except (ValueError, KeyError, TypeError):
            continue
        products.append({"setid": setid, "title": item["title"][:240]})
    return products


async def read_label(client, product, topic):
    setid = product["setid"]
    async with client.stream("GET", f"{DAILYMED}/services/v2/spls/{setid}.xml") as response:
        response.raise_for_status()
        payload = bytearray()
        async for chunk in response.aiter_bytes():
            payload.extend(chunk)
            if len(payload) > 12_000_000:
                raise ValueError("DailyMed label exceeds the configured size limit.")
    if b"<!DOCTYPE" in payload.upper():
        raise ValueError("Unexpected document type in DailyMed label.")
    root = ElementTree.fromstring(payload)
    version = root.find("hl7:versionNumber", NS)
    label_version = version.get("value") if version is not None else None
    out = []
    for section in root.findall(".//hl7:section", NS):
        code = section.find("hl7:code", NS)
        content = section.find("hl7:text", NS)
        if code is None or content is None or code.get("code") not in TOPICS[topic]:
            continue
        text = re.sub(r"\s+", " ", " ".join(content.itertext())).strip()
        if text:
            out.append({
                "title": product["title"], "section": SECTIONS[code.get("code")],
                "version": label_version, "url": f"{DAILYMED}/drugInfo.cfm?setid={setid}",
                "excerpt": text[:2400], "truncated": len(text) > 2400,
                "items": label_items(content),
            })
        if len(out) == 5:
            break
    return out
