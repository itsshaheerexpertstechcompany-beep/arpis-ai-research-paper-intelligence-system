
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET


ARXIV_API_URL = "https://export.arxiv.org/api/query"


def fetch_arxiv_metadata(arxiv_id: str) -> dict:
    """
    Retrieve research paper metadata from the official arXiv API.
    """

    if not arxiv_id:
        raise ValueError("An arXiv ID is required.")

    # Remove optional version suffix, for example v7
    arxiv_id = arxiv_id.strip()
    arxiv_id = re.sub(r"v\d+$", "", arxiv_id)

    if not re.fullmatch(r"\d{4}\.\d{4,5}", arxiv_id):
        raise ValueError(f"Invalid arXiv ID: {arxiv_id}")

    # Build API request
    params = urllib.parse.urlencode({
        "id_list": arxiv_id
    })

    url = f"{ARXIV_API_URL}?{params}"

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "ARPIS/0.1 (research paper metadata retrieval)"
        }
    )

    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            xml_data = response.read()

    except Exception as error:
        raise RuntimeError(
            f"Could not retrieve arXiv metadata: {error}"
        ) from error

    # Parse Atom XML response
    root = ET.fromstring(xml_data)

    namespace = {
        "atom": "http://www.w3.org/2005/Atom"
    }

    entry = root.find("atom:entry", namespace)

    if entry is None:
        raise RuntimeError("No paper entry found in arXiv response.")

    title = entry.findtext("atom:title", default="", namespaces=namespace)
    abstract = entry.findtext("atom:summary", default="", namespaces=namespace)
    published = entry.findtext("atom:published", default="", namespaces=namespace)
    updated = entry.findtext("atom:updated", default="", namespaces=namespace)

    authors = [
        author.findtext("atom:name", default="", namespaces=namespace)
        for author in entry.findall("atom:author", namespace)
    ]

    categories = [
        category.attrib.get("term", "")
        for category in entry.findall("atom:category", namespace)
    ]

    return {
        "arxiv_id": arxiv_id,
        "title": " ".join(title.split()),
        "authors": authors,
        "abstract": " ".join(abstract.split()),
        "published": published,
        "updated": updated,
        "categories": categories,
        "abs_url": f"https://arxiv.org/abs/{arxiv_id}",
        "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
    }
