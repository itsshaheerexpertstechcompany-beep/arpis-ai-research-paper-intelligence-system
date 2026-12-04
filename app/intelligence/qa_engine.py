
import re
from typing import Any

from app.retrieval.retriever import ResearchRetriever


class ResearchQAEngine:
    """Evidence-based research Q&A with conservative evidence selection."""

    STOP_WORDS = {
        "what", "which", "who", "when", "where", "why", "how",
        "does", "did", "do", "is", "are", "was", "were",
        "the", "a", "an", "of", "in", "on", "at", "to",
        "for", "from", "with", "and", "or", "by", "as",
        "this", "that", "these", "those", "its", "their",
        "it", "they", "be", "has", "have", "had",
        "paper", "research", "study", "used", "use", "using",
        "attempt", "attempts", "propose", "proposed",
        "work", "works", "based", "solve",
    }

    INTENT_CUES = {
        "architecture": {
            "transformer", "architecture", "encoder", "decoder",
            "attention", "network",
        },
        "problem": {
            "problem", "challenge", "goal", "objective",
            "sequential", "parallel", "dependency", "dependencies",
            "computation", "generation", "recurrent", "constraint",
        },
        "attention": {
            "attention", "self-attention", "multi-head",
            "queries", "keys", "values",
        },
        "dataset": {
            "dataset", "datasets", "corpus", "corpora",
            "wmt", "sentences", "training",
        },
        "limitations": {
            "limitation", "limitations", "drawback", "drawbacks",
            "weakness", "weaknesses", "shortcoming", "shortcomings",
        },
    }

    INTENT_PHRASES = {
        "problem": {
            "fundamental constraint": 3.0,
            "sequential computation": 2.5,
            "long-range dependencies": 2.5,
            "parallel computation": 2.0,
            "computational complexity": 1.5,
            "recurrent models": 1.5,
        },
    }

    LIMITATION_PATTERN = re.compile(
        r"\b(?:limitations?|drawbacks?|weakness(?:es)?|shortcomings?)\b",
        re.IGNORECASE,
    )

    # Specific indirect limitations. A generic future-work statement
    # is deliberately not considered limitation evidence.
    LIMITATION_IMPLICIT_PATTERNS = (
        re.compile(
            r"\b(?:cannot|can't|unable to|fails? to|does not|"
            r"doesn't|do not|don't|not able to)\b"
            r".{0,120}\b(?:capture|handle|model|address|support|"
            r"scale|generalize|generalise|resolve|represent|"
            r"learn|process|account for|parallelize|parallelise)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:computationally|memory|resource|training|"
            r"inference)\s+(?:expensive|intensive|limited|costly)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:remain|remains|still)\s+(?:a\s+)?"
            r"(?:challenge|challenging|difficult|problem)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:requires?|requirement)\b.{0,100}\b"
            r"(?:substantial|significant|large|high)\s+"
            r"(?:memory|computational|computing|training)\s+"
            r"(?:resources?|cost|time)\b",
            re.IGNORECASE,
        ),
    )

    def __init__(self, retriever: ResearchRetriever):
        self.retriever = retriever

    @staticmethod
    def _clean_text(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Split text into candidate evidence sentences."""

        parts = re.split(r"(?<=[.!?])\s+", text)

        sentences = []

        for part in parts:
            sentence = part.strip()

            if len(sentence) <= 25:
                continue

            # Ignore standalone numbered headings.
            if re.match(
                r"^\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z -]{2,80}$",
                sentence,
            ):
                continue

            sentences.append(sentence)

        return sentences

    @classmethod
    def _query_terms(cls, question: str) -> set[str]:
        words = re.findall(r"\b[a-zA-Z0-9-]+\b", question.lower())

        return {
            word for word in words
            if word not in cls.STOP_WORDS and len(word) > 2
        }

    @staticmethod
    def _detect_intent(question: str) -> str:
        question = question.lower()

        if any(word in question for word in [
            "limitation", "limitations", "drawback", "weakness",
            "shortcoming",
        ]):
            return "limitations"

        if any(word in question for word in [
            "dataset", "datasets", "corpus",
        ]):
            return "dataset"

        if "attention" in question:
            return "attention"

        if any(word in question for word in [
            "architecture", "network structure",
        ]):
            return "architecture"

        if any(word in question for word in [
            "problem", "challenge", "objective", "goal",
        ]):
            return "problem"

        return "general"

    @classmethod
    def _is_limitation_evidence(cls, sentence: str) -> bool:
        """Identify explicit or concrete indirect limitation evidence."""

        if cls.LIMITATION_PATTERN.search(sentence):
            return True

        return any(
            pattern.search(sentence)
            for pattern in cls.LIMITATION_IMPLICIT_PATTERNS
        )

    @staticmethod
    def _build_citation(result: dict[str, Any]) -> dict[str, Any]:
        return {
            "filename": result.get("filename", "Unknown paper"),
            "section": result.get("section", "Unknown section"),
            "start_page": result.get("start_page"),
            "end_page": result.get("end_page"),
        }

    @classmethod
    def _score_sentence(
        cls,
        sentence: str,
        result: dict[str, Any],
        query_terms: set[str],
        intent: str,
    ) -> float:
        sentence_lower = sentence.lower()

        sentence_words = set(
            re.findall(r"\b[a-zA-Z0-9-]+\b", sentence_lower)
        )

        overlap = len(query_terms & sentence_words)

        cues = cls.INTENT_CUES.get(intent, set())

        cue_matches = {
            cue for cue in cues
            if cue in sentence_lower
        }

        phrase_score = sum(
            weight
            for phrase, weight in cls.INTENT_PHRASES.get(
                intent, {}
            ).items()
            if phrase in sentence_lower
        )

        section = str(result.get("section", "")).lower()
        section_bonus = 0.0

        if intent == "problem":
            if any(word in section for word in [
                "abstract", "introduction",
            ]):
                section_bonus = 1.5
            elif "background" in section:
                section_bonus = 0.5
            elif "conclusion" in section:
                section_bonus = -0.5

        elif intent == "dataset":
            if any(word in section for word in [
                "experiment", "training", "results",
            ]):
                section_bonus = 1.0

        elif intent == "limitations":
            if any(word in section for word in [
                "limitation", "discussion", "conclusion",
            ]):
                section_bonus = 1.5

        rerank_score = float(
            result.get(
                "rerank_score",
                result.get("rrf_score", 0.0),
            )
        )

        limitation_bonus = 0.0

        if (
            intent == "limitations"
            and cls._is_limitation_evidence(sentence)
        ):
            limitation_bonus = 2.0

        return (
            overlap
            + (len(cue_matches) * 1.5)
            + phrase_score
            + (rerank_score * 10.0)
            + section_bonus
            + limitation_bonus
        )

    @staticmethod
    def _normalized_evidence(text: str) -> str:
        """Normalize text for duplicate comparison."""

        text = text.lower()
        text = re.sub(r"[^a-z0-9\s-]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @classmethod
    def _is_near_duplicate(
        cls,
        first: str,
        second: str,
    ) -> bool:
        """Detect exact and strongly overlapping evidence passages."""

        first_normalized = cls._normalized_evidence(first)
        second_normalized = cls._normalized_evidence(second)

        if first_normalized == second_normalized:
            return True

        first_words = set(first_normalized.split())
        second_words = set(second_normalized.split())

        if not first_words or not second_words:
            return False

        intersection = len(first_words & second_words)
        union = len(first_words | second_words)

        jaccard_similarity = intersection / union

        smaller_size = min(len(first_words), len(second_words))
        containment = intersection / smaller_size

        return (
            jaccard_similarity >= 0.80
            or (
                containment >= 0.90
                and smaller_size >= 8
            )
        )

    def answer_question(
        self,
        question: str,
        top_k: int = 5,
    ) -> dict[str, Any]:

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        intent = self._detect_intent(question)
        query_terms = self._query_terms(question)

        results = self.retriever.search(
            query=question,
            top_k=max(10, top_k * 2),
            candidate_k=max(40, top_k * 8),
        )

        candidates = []

        for result in results:
            text = self._clean_text(result.get("text", ""))

            if not text:
                continue

            citation = self._build_citation(result)
            sentences = self._split_sentences(text)

            for sentence in sentences:
                sentence_lower = sentence.lower()

                limitation_match = (
                    self._is_limitation_evidence(sentence)
                    if intent == "limitations"
                    else False
                )

                if intent == "limitations" and not limitation_match:
                    continue

                sentence_words = set(
                    re.findall(r"\b[a-zA-Z0-9-]+\b", sentence_lower)
                )

                overlap = len(query_terms & sentence_words)

                cues = self.INTENT_CUES.get(intent, set())

                cue_overlap = sum(
                    1 for cue in cues
                    if cue in sentence_lower
                )

                phrases = self.INTENT_PHRASES.get(intent, {})

                phrase_match = any(
                    phrase in sentence_lower
                    for phrase in phrases
                )

                if (
                    overlap == 0
                    and cue_overlap == 0
                    and not phrase_match
                    and not limitation_match
                ):
                    continue

                score = self._score_sentence(
                    sentence=sentence,
                    result=result,
                    query_terms=query_terms,
                    intent=intent,
                )

                if score <= 0:
                    continue

                candidates.append({
                    # Return the direct evidence sentence only.
                    "text": sentence,
                    "matched_sentence": sentence,
                    "source": citation,
                    "relevance_score": round(score, 4),
                })

        # Sort by relevance, then remove exact and near-duplicate passages.
        unique = []

        for item in sorted(
            candidates,
            key=lambda item: item["relevance_score"],
            reverse=True,
        ):
            duplicate = any(
                self._is_near_duplicate(
                    item["matched_sentence"],
                    existing["matched_sentence"],
                )
                for existing in unique
            )

            if not duplicate:
                unique.append(item)

        if not unique:
            return {
                "question": question,
                "intent": intent,
                "answer": (
                    "I could not identify sufficiently direct evidence "
                    "to answer this question from the indexed paper."
                ),
                "status": "insufficient_evidence",
                "evidence": [],
                "citations": [],
            }

        selected = unique[:min(3, top_k)]

        citations = []

        for item in selected:
            if item["source"] not in citations:
                citations.append(item["source"])

        answer = "Relevant statements found in the paper:\n\n"

        for item in selected:
            answer += f"- {item['text']}\n"

        return {
            "question": question,
            "intent": intent,
            "answer": answer.strip(),
            "status": "evidence_found",
            "evidence": selected,
            "citations": citations,
        }
