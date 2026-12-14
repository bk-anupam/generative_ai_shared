"""Read-only evidence routing for claim audits."""
import asyncio
import re
from xml.etree import ElementTree as ET

import httpx

from .dailymed import read_label, resolve_products

SPRINT = {
    "title": "A Randomized Trial of Intensive versus Standard Blood-Pressure Control",
    "section": "SPRINT · Methods and conclusions",
    "excerpt": "SPRINT randomized 9,361 participants with elevated systolic blood pressure and increased cardiovascular risk. Participants with diabetes were excluded. The intensive-treatment group had fewer major cardiovascular events during the trial.",
    "url": "https://pubmed.ncbi.nlm.nih.gov/26551272/",
    "kind": "PubMed",
}
DAPA = {
    "title": "Dapagliflozin in Patients with Heart Failure and Reduced Ejection Fraction",
    "section": "DAPA-HF · Methods and conclusions",
    "excerpt": "The randomized DAPA-HF trial enrolled 4,744 patients with symptomatic heart failure and an ejection fraction of 40% or less. The combined endpoint of worsening heart failure or cardiovascular death occurred in 16.3% with dapagliflozin and 21.2% with placebo. Results were similar in participants with and without diabetes.",
    "url": "https://pubmed.ncbi.nlm.nih.gov/31535829/",
    "kind": "PubMed",
}
TAILOR = {
    "title": "TAILORx finds no chemotherapy benefit for most early breast cancers",
    "section": "TAILORx · Population and subgroup findings",
    "excerpt": "TAILORx studied hormone-receptor-positive, HER2-negative, node-negative breast cancer. Age and recurrence score affected interpretation. The trial found a possible benefit of chemotherapy in some women aged 50 or younger with recurrence scores of 16–25.",
    "url": "https://www.cancer.gov/news-events/press-releases/2018/tailorx-breast-cancer-chemotherapy",
    "kind": "National Cancer Institute",
}
STOP = set("does about prove proves including what when from that this were have with into their about article evidence claim show shows which would compared wants please where study found using said says".split())
DRUG_WORDS = re.compile(r"\b(?:label|prescribing information|side effects?|adverse reactions?|contraindications?|warnings?|interactions?)\b", re.I)
TRIAL_ID = re.compile(r"\b(?:PMID\s*:?\s*|pubmed\.ncbi\.nlm\.nih\.gov/)(\d{4,10})\b", re.I)


def extract_claims(text):
    lines = [s.strip(" •-*\t") for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n+", text)]
    claims = [s[:650] for s in lines if len(s.split()) >= 5]
    return list(dict.fromkeys(claims or [text[:650]]))[:3]


def terms_for(claim):
    return list(dict.fromkeys(word for word in re.findall(r"[a-zA-Z][a-zA-Z-]{2,}", claim.lower())
                              if word not in STOP))[:9]


async def pubmed(client, claim):
    ids = TRIAL_ID.findall(claim)
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    if not ids:
        terms = terms_for(claim)
        if not terms:
            return []
        response = await client.get(f"{base}/esearch.fcgi", params={
            "db": "pubmed", "retmode": "json", "retmax": 3, "sort": "relevance",
            "term": " ".join(terms), "tool": "healthclaimauditor",
        })
        response.raise_for_status()
        ids = response.json().get("esearchresult", {}).get("idlist", [])
    ids = [i for i in ids if i.isdecimal()][:3]
    if not ids:
        return []
    response = await client.get(f"{base}/efetch.fcgi", params={
        "db": "pubmed", "id": ",".join(ids), "retmode": "xml", "tool": "healthclaimauditor",
    })
    response.raise_for_status()
    payload = re.sub(br"<!DOCTYPE[^>]*>", b"", response.content, count=1)
    if len(payload) > 1_000_000 or b"<!ENTITY" in payload.upper():
        raise ValueError("Unexpected PubMed response")
    out = []
    for record in ET.fromstring(payload).findall(".//PubmedArticle"):
        pmid = record.findtext("./MedlineCitation/PMID", "")
        node = record.find(".//ArticleTitle")
        sections = record.findall(".//AbstractText")
        if not pmid.isdecimal() or node is None or not sections:
            continue
        def clean(element):
            return " ".join("".join(element.itertext()).split())

        words = set(terms_for(claim))
        passages = [(section.get("Label", "Abstract"), clean(section)) for section in sections]
        section, passage = max(passages, key=lambda item: len(words.intersection(terms_for(item[1]))))
        if passage:
            out.append({"title": clean(node)[:300], "section": section, "excerpt": passage[:1000],
                        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", "kind": "PubMed"})
    return out


async def look_up(client, claim, medicine):
    if re.search(r"\bsprint\b", claim, re.I) and re.search(r"blood[ -]pressure|hypertension|26551272", claim, re.I):
        scope = bool(re.search(r"all adults|including (?:adults|people|patients) with diabetes|applies to everyone", claim, re.I))
        return {"claim": claim, "status": "Scope mismatch" if scope else "Evidence located",
                "note": ("The trial excluded participants with diabetes. This study cannot establish the broader claim."
                         if scope else "Compare the article’s claim with the population enrolled in the trial."),
                "sources": [SPRINT], "tool": "PubMed · saved trial record"}

    if re.search(r"\bdapa[ -]?hf\b", claim, re.I) and re.search(r"heart failure|dapagliflozin", claim, re.I):
        return {"claim": claim, "status": "Evidence located", "tool": "PubMed · saved trial record", "sources": [DAPA],
                "note": "Check the endpoint and trial population. DAPA-HF studied symptomatic heart failure with reduced ejection fraction."}
    if re.search(r"\btailorx\b", claim, re.I) and re.search(r"breast cancer|chemotherapy", claim, re.I):
        scope = bool(re.search(r"anyone|everyone|all (?:ages|patients)|regardless of age", claim, re.I))
        return {"claim": claim, "status": "Scope mismatch" if scope else "Evidence located",
                "tool": "NCI · saved trial record", "sources": [TAILOR],
                "note": ("The trial covered a specific subtype of early breast cancer. Age and recurrence score affected the findings."
                         if scope else "Check the population, age range, and recurrence-score subgroup.")}
    drug_request = bool(DRUG_WORDS.search(claim)) or bool(medicine)
    tool = "DailyMed label" if drug_request else "PubMed"
    try:
        if drug_request:
            if not medicine:
                match = re.search(r"(?:for|of)\s+(?:oral\s+)?([a-z][a-z0-9-]{2,30})\b", claim, re.I)
                medicine = match.group(1) if match else ""
            if not medicine or medicine.lower() in {"this", "that", "the", "drug", "medicine", "patients", "all", "some"}:
                return {"claim": claim, "status": "Source needed", "tool": "Clarification",
                        "note": "Enter the exact medicine or product name to locate the matching label.", "sources": []}
            name = " ".join(re.findall(r"[A-Za-z0-9-]+", medicine))[:60]
            products = await resolve_products(client, name)
            lower = claim.lower()
            topic = ("effects" if re.search(r"side effects?|adverse reactions?", lower) else
                     "interactions" if "interaction" in lower else "warnings" if re.search(r"warn|contraindic", lower) else "overview")
            candidates = await read_label(client, products[0], topic) if products else []
            sources = [dict(row, kind="DailyMed", excerpt=row["excerpt"][:1000]) for row in candidates[:3]]
        else:
            sources = await pubmed(client, claim)
    except (httpx.HTTPError, ET.ParseError, ValueError):
        return {"claim": claim, "status": "Lookup unavailable", "tool": tool, "sources": [],
                "note": "The evidence service did not respond. Try again or provide a PMID or product name."}

    return {"claim": claim, "status": "Evidence located" if sources else "Evidence missing",
            "tool": tool, "sources": sources,
            "note": ("Review the passage against the article’s claim and check whether it covers the same population."
                     if sources else "No matching passage was returned. Provide the study citation or the exact product name.")}


async def audit_claims(claims, medicine):
    async with httpx.AsyncClient(timeout=httpx.Timeout(7, connect=4), follow_redirects=False) as client:
        return await asyncio.gather(*(look_up(client, claim, medicine) for claim in claims))
