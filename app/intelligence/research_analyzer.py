
import re
from typing import Any


# --------------------------------------------------
# Text cleaning and sentence processing
# --------------------------------------------------

def clean_sentence(sentence: str) -> str:
    """Normalize whitespace without deleting meaningful content."""

    sentence = re.sub(r"\s+", " ", sentence).strip()
    return sentence.strip(" \n\t-")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences while preserving abbreviations."""

    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    abbreviations = [
        "e.g.", "i.e.", "et al.", "Fig.", "Figs.",
        "Dr.", "Mr.", "Mrs.", "Prof.", "vs.",
        "No.", "Eq.", "Eqs.", "Sec.", "Vol.",
        "approx.", "resp.",
    ]

    placeholders = {}

    for index, abbreviation in enumerate(abbreviations):
        placeholder = f"__ABBR{index}__"

        text, count = re.subn(
            re.escape(abbreviation),
            placeholder,
            text,
            flags=re.IGNORECASE,
        )

        if count:
            placeholders[placeholder] = abbreviation

    sentences = re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9])",
        text,
    )

    results = []

    for sentence in sentences:
        for placeholder, abbreviation in placeholders.items():
            sentence = sentence.replace(
                placeholder,
                abbreviation,
            )

        sentence = clean_sentence(sentence)

        if sentence:
            results.append(sentence)

    return results


def split_sentences_with_offsets(
    text: str,
) -> list[tuple[str, int, int]]:
    """Split sentences and preserve their original character positions."""

    abbreviations = [
        "e.g.", "i.e.", "et al.", "Fig.", "Figs.",
        "Dr.", "Mr.", "Mrs.", "Prof.", "vs.",
        "No.", "Eq.", "Eqs.", "Sec.", "Vol.",
        "approx.", "resp.",
    ]

    masked_text = text
    placeholder = "\uE000"

    for abbreviation in abbreviations:
        masked_text = re.sub(
            re.escape(abbreviation),
            lambda match: match.group(0).replace(".", placeholder),
            masked_text,
            flags=re.IGNORECASE,
        )

    boundaries = list(
        re.finditer(
            r"(?<=[.!?])\s+(?=[A-Z0-9])",
            masked_text,
        )
    )

    results = []
    start = 0

    for boundary in boundaries:
        end = boundary.start()

        while start < end and text[start].isspace():
            start += 1

        while end > start and text[end - 1].isspace():
            end -= 1

        if end > start:
            sentence = masked_text[start:end].replace(
                placeholder,
                ".",
            )

            sentence = clean_sentence(sentence)

            if sentence:
                results.append((sentence, start, end))

        start = boundary.end()

    end = len(text)

    while start < end and text[start].isspace():
        start += 1

    while end > start and text[end - 1].isspace():
        end -= 1

    if end > start:
        sentence = masked_text[start:end].replace(
            placeholder,
            ".",
        )

        sentence = clean_sentence(sentence)

        if sentence:
            results.append((sentence, start, end))

    return results


def is_valid_sentence(sentence: str) -> bool:
    """Reject short, noisy, or table-contaminated text."""

    if len(sentence) < 35 or len(sentence) > 1000:
        return False

    if re.fullmatch(r"[\d\s.,;:%()\-]+", sentence):
        return False

    if re.search(
        r"\b(table|figure)\s+\d+\s+"
        r"(summarizes|shows|presents|compares|illustrates)",
        sentence,
        re.IGNORECASE,
    ):
        return False

    numeric_values = re.findall(
        r"\b\d+(?:\.\d+)?\b",
        sentence,
    )

    if len(numeric_values) >= 12:
        return False

    if re.search(
        r"\b(BLEU|FLOPs|EN-DE|EN-FR)\b.*"
        r"\b(Model|Training Cost)\b",
        sentence,
        re.IGNORECASE,
    ) and len(numeric_values) >= 5:
        return False

    return True


# --------------------------------------------------
# Section records and page-level evidence
# --------------------------------------------------

def get_section_records(
    sections_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Combine page text while retaining character offsets
    for accurate sentence-level page citations.
    """

    sections = sections_data.get("sections", {})
    records = []

    for section in sections.values():
        heading = section.get("heading", "")
        section_type = section.get("section_type", "")
        page_texts = section.get("page_texts", [])

        if page_texts:
            text_parts = []
            page_spans = []
            current_offset = 0

            for page_entry in page_texts:
                page_text = page_entry.get("text", "")

                if not page_text.strip():
                    continue

                if text_parts:
                    separator = "\n\n"
                    text_parts.append(separator)
                    current_offset += len(separator)

                page_start = current_offset
                text_parts.append(page_text)
                current_offset += len(page_text)

                page_spans.append({
                    "start": page_start,
                    "end": current_offset,
                    "page_number": page_entry.get("page_number"),
                })

            combined_text = "".join(text_parts)

            if not combined_text.strip():
                continue

            records.append({
                "heading": heading,
                "section_type": section_type,
                "text": combined_text,
                "start_page": section.get("start_page"),
                "end_page": section.get("end_page"),
                "page_spans": page_spans,
            })

        else:
            text = section.get("text", "")

            if not text.strip():
                continue

            records.append({
                "heading": heading,
                "section_type": section_type,
                "text": text,
                "start_page": section.get("start_page"),
                "end_page": section.get("end_page"),
                "page_spans": [],
            })

    return records


def get_sentences(
    sections: list[dict[str, Any]],
    section_types: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Extract complete sentences with accurate source page information."""

    results = []
    seen = set()

    for section in sections:
        if (
            section_types is not None
            and section["section_type"] not in section_types
        ):
            continue

        page_spans = section.get("page_spans", [])

        for sentence, sentence_start, sentence_end in (
            split_sentences_with_offsets(section["text"])
        ):
            if not is_valid_sentence(sentence):
                continue

            normalized = sentence.casefold()

            if normalized in seen:
                continue

            seen.add(normalized)

            start_page = section["start_page"]
            end_page = section["end_page"]

            overlapping_pages = [
                span["page_number"]
                for span in page_spans
                if (
                    sentence_start < span["end"]
                    and sentence_end > span["start"]
                    and span["page_number"] is not None
                )
            ]

            if overlapping_pages:
                start_page = overlapping_pages[0]
                end_page = overlapping_pages[-1]

            results.append({
                "text": sentence,
                "section": section["heading"],
                "section_type": section["section_type"],
                "start_page": start_page,
                "end_page": end_page,
            })

    return results


# --------------------------------------------------
# Pattern matching
# --------------------------------------------------

def extract_matching_sentences(
    sentences: list[dict[str, Any]],
    patterns: list[str],
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Identify candidate evidence sentences using regex."""

    if limit <= 0:
        return []

    compiled_patterns = [
        re.compile(pattern, re.IGNORECASE)
        for pattern in patterns
    ]

    results = []

    for item in sentences:
        if any(
            pattern.search(item["text"])
            for pattern in compiled_patterns
        ):
            results.append(item)

        if len(results) >= limit:
            break

    return results


# --------------------------------------------------
# Research objectives
# --------------------------------------------------

def extract_objectives(
    sentences: list[dict[str, Any]],
) -> list[dict[str, Any]]:

    patterns = [
        r"\bwe propose\b",
        r"\bthis paper proposes\b",
        r"\bthis work proposes\b",
        r"\bwe present\b",
        r"\bthis paper presents\b",
        r"\bthis work presents\b",
        r"\bour goal is\b",
        r"\bthe aim of this\b",
        r"\bthe objective of this\b",
        r"\bwe introduce\b",
        r"\bwe develop\b",
        r"\bwe investigate\b",
    ]

    return extract_matching_sentences(sentences, patterns, 15)


# --------------------------------------------------
# Research problems
# --------------------------------------------------

def extract_problems(
    sentences: list[dict[str, Any]],
) -> list[dict[str, Any]]:

    patterns = [
        r"\bthe problem\b",
        r"\bthe challenge\b",
        r"\bchallenges\b",
        r"\bremains difficult\b",
        r"\blimitation of\b",
        r"\bdoes not address\b",
        r"\bunable to\b",
        r"\bdifficult to\b",
        r"\bbottleneck\b",
        r"\bproblem with\b",
    ]

    return extract_matching_sentences(sentences, patterns, 20)


# --------------------------------------------------
# Research gap identification
# --------------------------------------------------

def extract_research_gaps(
    sentences: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Identify explicit statements describing gaps in research."""

    patterns = [
        r"\bfew studies\b",
        r"\blimited research\b",
        r"\blittle research\b",
        r"\blittle attention\b",
        r"\bremains unexplored\b",
        r"\bremain unexplored\b",
        r"\bhas not been studied\b",
        r"\bhave not been studied\b",
        r"\bhas not been investigated\b",
        r"\bhave not been investigated\b",
        r"\bhas not been explored\b",
        r"\bhave not been explored\b",
        r"\bnot yet been studied\b",
        r"\bnot yet been investigated\b",
        r"\bno prior work\b",
        r"\bno previous studies\b",
        r"\bgap in the literature\b",
        r"\bresearch gap\b",
        r"\bunderexplored\b",
        r"\bunder[- ]researched\b",
        r"\bpoorly understood\b",
    ]

    return extract_matching_sentences(
        sentences,
        patterns,
        20,
    )


# --------------------------------------------------
# Methodology
# --------------------------------------------------

def extract_methodology(
    sentences: list[dict[str, Any]],
) -> list[dict[str, Any]]:

    patterns = [
        r"\bwe use\b",
        r"\bwe employ\b",
        r"\bwe apply\b",
        r"\bwe train\b",
        r"\bwe implement\b",
        r"\bwe construct\b",
        r"\bwe introduce\b",
        r"\bthe model consists\b",
        r"\bthe architecture\b",
        r"\bthe proposed method\b",
        r"\bwe utilize\b",
        r"\bwe adopt\b",
        r"\bwe replace\b",
        r"\bwe encode\b",
    ]

    return extract_matching_sentences(sentences, patterns, 25)


# --------------------------------------------------
# Datasets
# --------------------------------------------------

def extract_datasets(
    sentences: list[dict[str, Any]],
) -> list[dict[str, Any]]:

    allowed_types = {
        "training",
        "experiments",
        "results",
        "methodology",
    }

    dataset_sentences = [
        item
        for item in sentences
        if item["section_type"] in allowed_types
    ]

    patterns = [
        r"\bdatasets?\b",
        r"\bcorpus\b",
        r"\bcorpora\b",
        r"\bbenchmarks?\b",
        r"\bdata sets?\b",
        r"\btraining set\b",
        r"\btest set\b",
    ]

    return extract_matching_sentences(
        dataset_sentences,
        patterns,
        20,
    )


# --------------------------------------------------
# Experiments
# --------------------------------------------------

def is_experiment_candidate(sentence: str) -> bool:
    """Reject sentences that mention evaluation without describing experiments."""

    exclusion_patterns = [
        r"\bdesigned\b.{0,120}\bimplemented\b",
        r"\bcountless model variants\b",
        r"\bstarted the effort to evaluate\b",
        r"^\s*in this section we compare\b",
        r"\bcode\b.{0,120}\bavailable\b",
        r"\bavailable\b.{0,120}\b(?:code|repository|github)\b",
        r"\bproject repository\b",
    ]

    return not any(
        re.search(pattern, sentence, re.IGNORECASE)
        for pattern in exclusion_patterns
    )


def extract_experiments(
    sentences: list[dict[str, Any]],
) -> list[dict[str, Any]]:

    allowed_types = {
        "abstract",
        "experiments",
        "results",
    }

    experiment_sentences = [
        item
        for item in sentences
        if (
            item["section_type"] in allowed_types
            and is_experiment_candidate(item["text"])
        )
    ]

    patterns = [
        r"\bexperiments?\b",
        r"\bevaluat(?:e|ed|ion|ing)\b",
        r"\bwe compare\b",
        r"\bwe conducted\b",
        r"\bwe test\b",
        r"\bwe tested\b",
        r"\bbaseline\b",
        r"\bablation\b",
        r"\baccuracy\b",
        r"\bresults on\b",
        r"\btranslation task\b",
    ]

    return extract_matching_sentences(
        experiment_sentences,
        patterns,
        25,
    )


# --------------------------------------------------
# Key findings
# --------------------------------------------------

def extract_findings(
    sentences: list[dict[str, Any]],
) -> list[dict[str, Any]]:

    patterns = [
        r"\bwe find\b",
        r"\bwe found\b",
        r"\bresults show\b",
        r"\bresults demonstrate\b",
        r"\bexperiments show\b",
        r"\bexperiments demonstrate\b",
        r"\bour results\b",
        r"\bachieves?\b",
        r"\boutperforms?\b",
        r"\bsignificantly improves\b",
        r"\bstate[- ]of[- ]the[- ]art\b",
        r"\bwe observe\b",
        r"\bwe demonstrate\b",
        r"\bwe achieve\b",
    ]

    return extract_matching_sentences(sentences, patterns, 20)


# --------------------------------------------------
# Limitations
# --------------------------------------------------

def extract_limitations(
    sentences: list[dict[str, Any]],
) -> list[dict[str, Any]]:

    patterns = [
        r"\blimitation[s]?\b",
        r"\bwe leave\b",
        r"\bremains an open\b",
        r"\bnot address\b",
        r"\bdoes not support\b",
        r"\bwe have not\b",
        r"\bcomputational cost\b",
        r"\bcomputationally expensive\b",
        r"\bshortcoming[s]?\b",
        r"\bhowever\b.{0,100}"
        r"\b(?:difficult|limited|challenge|problem)\b",
    ]

    future_patterns = [
        r"\bfuture work\b",
        r"\bfuture research\b",
        r"\bfuture direction[s]?\b",
        r"\bwe plan to\b",
        r"\bwe intend to\b",
        r"\bwe leave.*for future\b",
        r"\bremains to be explored\b",
        r"\bwill investigate\b",
        r"\bfurther investigation\b",
        r"\bfurther research\b",
    ]

    compiled_patterns = [
        re.compile(pattern, re.IGNORECASE)
        for pattern in patterns
    ]

    compiled_future_patterns = [
        re.compile(pattern, re.IGNORECASE)
        for pattern in future_patterns
    ]

    results = []
    seen = set()

    for item in sentences:
        sentence = item["text"]

        normalized = (
            sentence.casefold(),
            item["section"],
            item["start_page"],
            item["end_page"],
        )

        if normalized in seen:
            continue

        seen.add(normalized)

        matches_limitation = any(
            pattern.search(sentence)
            for pattern in compiled_patterns
        )

        if not matches_limitation:
            continue

        is_explicit_limitation = bool(
            re.search(
                r"\blimitation[s]?\b|\bshortcoming[s]?\b",
                sentence,
                re.IGNORECASE,
            )
        )

        is_future_work = any(
            pattern.search(sentence)
            for pattern in compiled_future_patterns
        )

        if is_future_work and not is_explicit_limitation:
            continue

        results.append(item)

        if len(results) >= 20:
            break

    return results


# --------------------------------------------------
# Future research directions
# --------------------------------------------------

def extract_future_directions(
    sentences: list[dict[str, Any]],
) -> list[dict[str, Any]]:

    patterns = [
        r"\bfuture work\b",
        r"\bfuture research\b",
        r"\bfuture direction[s]?\b",
        r"\bwe plan to\b",
        r"\bwe intend to\b",
        r"\bwe leave.*for future\b",
        r"\bremains to be explored\b",
        r"\bwill investigate\b",
        r"\bfurther investigation\b",
        r"\bfurther research\b",
        r"\bwe are excited about the future\b",
        r"\bgoals? of ours\b",
    ]

    return extract_matching_sentences(sentences, patterns, 20)


# --------------------------------------------------
# Structured paper summary
# --------------------------------------------------

def build_structured_summary(
    objectives: list[dict[str, Any]],
    problems: list[dict[str, Any]],
    research_gaps: list[dict[str, Any]],
    methodology: list[dict[str, Any]],
    datasets: list[dict[str, Any]],
    experiments: list[dict[str, Any]],
    findings: list[dict[str, Any]],
    limitations: list[dict[str, Any]],
    future_directions: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """
    Build a structured, evidence-based summary of a research paper.

    Original evidence records are preserved, including their
    section names and page citations.
    """

    return {
        "research_objectives": objectives,
        "research_problems": problems,
        "research_gaps": research_gaps,
        "methodology": methodology,
        "datasets": datasets,
        "experiments": experiments,
        "key_findings": findings,
        "limitations": limitations,
        "future_directions": future_directions,
    }


# --------------------------------------------------
# Main research intelligence pipeline
# --------------------------------------------------

def extract_research_intelligence(
    sections_data: dict[str, Any],
) -> dict[str, Any]:

    sections = get_section_records(sections_data)

    all_sentences = get_sentences(sections)

    introduction_sentences = get_sentences(
        sections,
        {"introduction", "related_work", "analysis"},
    )

    gap_sentences = get_sentences(
        sections,
        {
            "introduction",
            "related_work",
            "analysis",
            "discussion",
            "conclusion",
        },
    )

    methodology_sentences = get_sentences(
        sections,
        {"methodology", "training"},
    )

    results_sentences = get_sentences(
        sections,
        {"results", "discussion", "conclusion"},
    )

    future_sentences = get_sentences(
        sections,
        {"future_work", "limitations", "conclusion"},
    )

    objectives = extract_objectives(introduction_sentences)
    problems = extract_problems(introduction_sentences)
    research_gaps = extract_research_gaps(gap_sentences)

    methodology = extract_methodology(methodology_sentences)
    datasets = extract_datasets(all_sentences)
    experiments = extract_experiments(all_sentences)
    findings = extract_findings(results_sentences)

    limitations = extract_limitations(
        future_sentences + results_sentences
    )

    future_directions = extract_future_directions(
        future_sentences
    )

    structured_summary = build_structured_summary(
        objectives=objectives,
        problems=problems,
        research_gaps=research_gaps,
        methodology=methodology,
        datasets=datasets,
        experiments=experiments,
        findings=findings,
        limitations=limitations,
        future_directions=future_directions,
    )

    return {
        "filename": sections_data.get("filename", ""),
        "research_objectives": objectives,
        "research_problems": problems,
        "research_gaps": research_gaps,
        "methodology": methodology,
        "datasets": datasets,
        "experiments": experiments,
        "key_findings": findings,
        "limitations": limitations,
        "future_directions": future_directions,
        "structured_summary": structured_summary,
        "statistics": {
            "total_sections": len(
                sections_data.get("sections", {})
            ),
            "total_sentences": len(all_sentences),
            "objectives_found": len(objectives),
            "problems_found": len(problems),
            "research_gaps_found": len(research_gaps),
            "methodology_found": len(methodology),
            "datasets_found": len(datasets),
            "experiments_found": len(experiments),
            "findings_found": len(findings),
            "limitations_found": len(limitations),
            "future_directions_found": len(future_directions),
        },
    }
