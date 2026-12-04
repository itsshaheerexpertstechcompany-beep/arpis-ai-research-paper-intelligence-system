
import streamlit as st

from pathlib import Path
from uuid import uuid4

from app.config import (
    PROJECT_FULL_NAME,
    PROJECT_VERSION,
    MAX_PAPERS,
    DATA_DIR,
)

from app.services.arpis_service import ARPISService


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="ARPIS | Research Intelligence",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================================================
# PREMIUM WHITE & BLUE DESIGN
# ==================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #f5f8fd;
        color: #172b4d;
    }

    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e5edf7;
    }

    [data-testid="stSidebar"] h1 {
        color: #155eef;
        font-size: 27px;
        font-weight: 800;
    }

    [data-testid="stSidebar"] p {
        color: #64748b;
    }

    .hero {
        padding: 38px;
        background: linear-gradient(115deg, #ffffff 0%, #edf5ff 100%);
        border: 1px solid #dce9fa;
        border-radius: 18px;
        margin-bottom: 28px;
        box-shadow: 0 4px 18px rgba(30, 64, 120, 0.04);
    }

    .hero h1 {
        color: #102a56;
        font-size: 36px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .hero p {
        color: #64748b;
        font-size: 15px;
        line-height: 1.7;
    }

    .hero-label {
        color: #155eef;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
        margin-bottom: 12px;
    }

    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e5edf7;
        padding: 22px;
        border-radius: 14px;
        box-shadow: 0 3px 12px rgba(30, 64, 120, 0.04);
    }

    [data-testid="stMetricLabel"] {
        color: #64748b;
        font-weight: 500;
    }

    [data-testid="stMetricValue"] {
        color: #155eef;
        font-weight: 750;
    }

    .section-heading {
        color: #102a56;
        font-size: 22px;
        font-weight: 750;
        margin-top: 25px;
        margin-bottom: 15px;
    }

    .muted {
        color: #64748b;
        font-size: 13px;
    }

    div.stButton > button {
        background-color: #155eef;
        color: #ffffff;
        border: none;
        border-radius: 9px;
        padding: 9px 18px;
        font-weight: 600;
        transition: 0.2s ease;
    }

    div.stButton > button:hover {
        background-color: #1049c7;
        color: #ffffff;
        border: none;
    }

    div[data-testid="stExpander"] {
        background-color: #ffffff;
        border: 1px solid #e5edf7;
        border-radius: 12px;
    }

    div[data-baseweb="input"] {
        border-radius: 9px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        color: #334b6e;
        font-weight: 500;
    }

    div[data-testid="stProgressBar"] > div > div {
        background-color: #155eef;
    }

    .stCaption {
        color: #71829b;
    }

    hr {
        border-color: #e5edf7;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def format_authors(authors):
    if isinstance(authors, list):
        return ", ".join(str(author) for author in authors)

    return authors or "Authors unavailable"


def format_page_label(start_page, end_page):
    if start_page is None:
        return "Page unavailable"

    if end_page is None or end_page == start_page:
        return f"Page {start_page}"

    return f"Pages {start_page}–{end_page}"


def display_capacity_progress(count):
    if MAX_PAPERS > 0:
        usage = min(count / MAX_PAPERS, 1.0)
    else:
        usage = 0.0

    st.progress(usage)


def display_ingestion_progress(update, progress_bar, status_area):
    """
    Display progress events emitted by the ingestion pipeline.

    The batch processor already provides a normalized fraction:
    0.0 means not started, 1.0 means completed.
    """

    fraction = update.get("fraction", 0.0)
    message = update.get("message", "Processing...")
    stage = update.get("stage", "processing")

    try:
        fraction = float(fraction)
    except (TypeError, ValueError):
        fraction = 0.0

    fraction = max(0.0, min(fraction, 1.0))

    progress_bar.progress(
        fraction,
        text=f"{message} ({fraction:.0%})",
    )

    status_area.caption(
        f"Stage: {stage.replace('_', ' ').title()}"
    )


def save_uploaded_pdfs(uploaded_files, batch_directory):
    """
    Validate and save uploaded PDF files into a unique batch directory.
    """

    saved_files = []

    for uploaded_file in uploaded_files:

        original_name = Path(uploaded_file.name).name

        if Path(original_name).suffix.lower() != ".pdf":
            raise ValueError(
                f"{original_name} is not a PDF file."
            )

        file_bytes = uploaded_file.getvalue()

        if not file_bytes.startswith(b"%PDF-"):
            raise ValueError(
                f"{original_name} does not appear to be a valid PDF."
            )

        stored_name = f"{uuid4().hex}_{original_name}"

        destination = batch_directory / stored_name

        destination.write_bytes(file_bytes)

        saved_files.append(destination)

    return saved_files


# ==================================================
# APPLICATION SERVICE
# ==================================================

@st.cache_resource
def get_service():
    return ARPISService()


try:
    service = get_service()
    papers = service.get_papers()
    paper_count = service.get_paper_count()

except Exception as error:
    st.error(f"ARPIS initialization failed: {error}")
    st.exception(error)
    st.stop()


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("# 🔬 ARPIS")

    st.caption(PROJECT_FULL_NAME)

    st.divider()

    st.markdown("### WORKSPACE")

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Paper Library",
            "Research Search",
            "Ask ARPIS",
            "Paper Comparison",
            "PDF Upload",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown("### SYSTEM")

    st.caption(f"Version {PROJECT_VERSION}")
    st.caption("Local Research Intelligence Platform")
    st.caption(f"Research Capacity: {MAX_PAPERS} Papers")


# ==================================================
# HEADER
# ==================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-label">RESEARCH INTELLIGENCE PLATFORM</div>
        <h1>ARPIS Research Command Center</h1>
        <p>AI Research Paper Intelligence System</p>
        <p>
            Intelligent research discovery, evidence retrieval,
            paper analysis and knowledge exploration.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# OVERVIEW
# ==================================================

if page == "Overview":

    st.markdown(
        '<div class="section-heading">System Overview</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Research Papers", paper_count)

    with col2:
        st.metric("Library Capacity", MAX_PAPERS)

    with col3:
        remaining = max(0, MAX_PAPERS - paper_count)
        st.metric("Available Capacity", remaining)

    with col4:
        st.metric("System Version", PROJECT_VERSION)

    st.markdown("### Collection Usage")

    display_capacity_progress(paper_count)

    st.caption(
        f"{paper_count} of {MAX_PAPERS} paper slots occupied"
    )

    st.divider()

    st.markdown("### Recent Research Papers")

    if papers:

        for paper in papers[-5:][::-1]:

            title = paper.get("title") or "Untitled Paper"
            authors = format_authors(paper.get("authors"))
            published = paper.get("published") or "Date unavailable"

            with st.container(border=True):

                st.markdown(f"**{title}**")
                st.caption(f"{authors} · {published}")

    else:

        st.info("Your research library is currently empty.")


# ==================================================
# PAPER LIBRARY
# ==================================================

elif page == "Paper Library":

    st.markdown("## Research Paper Library")

    st.caption(
        "Explore and search your indexed academic research collection."
    )

    search_query = st.text_input(
        "Search research papers",
        placeholder="Enter a paper title, author or keyword...",
    )

    if search_query.strip():
        displayed_papers = service.search_library(search_query)
    else:
        displayed_papers = service.get_papers()

    st.markdown(
        f"**{len(displayed_papers)} paper(s) found**"
    )

    if displayed_papers:

        for paper in displayed_papers:

            title = paper.get("title") or "Untitled Paper"

            with st.expander(title):

                col1, col2 = st.columns(2)

                with col1:

                    st.write("**Paper ID:**", paper.get("id"))

                    st.write(
                        "**Authors:**",
                        format_authors(paper.get("authors")),
                    )

                    st.write(
                        "**Published:**",
                        paper.get("published") or "Unavailable",
                    )

                with col2:

                    st.write(
                        "**Categories:**",
                        paper.get("categories") or "Unavailable",
                    )

                    st.write(
                        "**Pages:**",
                        paper.get("total_pages") or "Unavailable",
                    )

                    st.write(
                        "**Filename:**",
                        paper.get("filename") or "Unavailable",
                    )

                st.divider()

                st.markdown("**Abstract**")

                st.write(
                    paper.get("abstract") or "No abstract available."
                )

    else:

        st.info("No matching research papers found.")


# ==================================================
# RESEARCH SEARCH
# ==================================================

elif page == "Research Search":

    st.markdown("## Research Search")

    st.caption(
        "Retrieve relevant research passages from your indexed papers "
        "using ARPIS hybrid research retrieval."
    )

    with st.form("research_search_form"):

        query = st.text_input(
            "Research Query",
            placeholder="e.g. How does multi-head attention work?",
        )

        col1, col2 = st.columns([1, 3])

        with col1:
            top_k = st.selectbox(
                "Number of results",
                options=[3, 5, 10, 15],
                index=1,
            )

        with col2:
            st.markdown("")
            st.markdown("")

            search_clicked = st.form_submit_button(
                "Search Research Papers",
                type="primary",
            )

    if search_clicked:

        if not query.strip():

            st.warning("Please enter a research question or topic.")

        else:

            with st.spinner("Searching your research collection..."):

                try:

                    results = service.search(
                        query=query.strip(),
                        top_k=top_k,
                    )

                    st.session_state["arpis_search_results"] = results
                    st.session_state["arpis_search_query"] = query.strip()

                except Exception as error:

                    st.error(f"Search failed: {error}")
                    st.exception(error)

    if "arpis_search_results" in st.session_state:

        results = st.session_state["arpis_search_results"]

        previous_query = st.session_state.get(
            "arpis_search_query",
            "",
        )

        st.divider()

        st.markdown("### Search Results")

        st.caption(f"Query: {previous_query}")

        st.markdown(
            f"**{len(results)} relevant passage(s) retrieved**"
        )

        if results:

            paper_lookup = {
                paper.get("id"): paper
                for paper in service.get_papers()
            }

            for index, result in enumerate(results, start=1):

                paper_id = result.get("paper_id")
                paper = paper_lookup.get(paper_id, {})

                paper_title = paper.get(
                    "title",
                    result.get("filename", "Unknown Paper"),
                )

                section = result.get("section", "Unknown Section")
                section_type = result.get(
                    "section_type",
                    "Unclassified",
                )

                start_page = result.get("start_page")
                end_page = result.get("end_page")

                evidence = result.get("text", "")
                similarity = result.get("similarity_score")

                with st.container(border=True):

                    st.markdown(f"### {index}. {paper_title}")

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.caption("RESEARCH SECTION")
                        st.write(section)

                    with col2:
                        st.caption("PUBLICATION YEAR")
                        st.write(
                            result.get(
                                "publication_year",
                                "Unavailable",
                            )
                        )

                    with col3:
                        st.caption("SIMILARITY SCORE")

                        if similarity is not None:
                            st.write(f"{similarity:.3f}")
                        else:
                            st.write("Unavailable")

                    st.caption(f"Section type: {section_type}")

                    if start_page is not None:
                        st.caption(
                            format_page_label(start_page, end_page)
                        )

                    st.markdown("**Retrieved Evidence**")
                    st.write(evidence)

                    with st.expander("Technical retrieval details"):

                        st.write("Paper ID:", paper_id)
                        st.write("Chunk ID:", result.get("chunk_id"))
                        st.write("Filename:", result.get("filename"))
                        st.write(
                            "Semantic rank:",
                            result.get("semantic_rank"),
                        )
                        st.write(
                            "Keyword rank:",
                            result.get("keyword_rank"),
                        )
                        st.write("RRF score:", result.get("rrf_score"))
                        st.write(
                            "Rerank score:",
                            result.get("rerank_score"),
                        )

        else:

            st.info(
                "No relevant passages were found. "
                "Try a different research query."
            )

    else:

        st.info(
            "Enter a research topic above to search your indexed papers."
        )


# ==================================================
# ASK ARPIS
# ==================================================

elif page == "Ask ARPIS":

    st.markdown("## Ask ARPIS")

    st.caption(
        "Ask questions about your research collection and receive "
        "answers supported by retrieved paper evidence."
    )

    st.markdown("---")

    with st.form("ask_arpis_form"):

        question = st.text_area(
            "Your research question",
            placeholder=(
                "Example: How does multi-head attention work "
                "in the Transformer?"
            ),
            height=110,
        )

        ask_clicked = st.form_submit_button(
            "Ask ARPIS",
            type="primary",
            use_container_width=True,
        )

    if ask_clicked:

        if not question.strip():

            st.warning("Please enter a research question.")

        else:

            with st.spinner(
                "Analyzing your question and retrieving evidence..."
            ):

                try:

                    result = service.answer_question(
                        question=question.strip(),
                        top_k=5,
                    )

                    st.session_state["arpis_qa_result"] = result
                    st.session_state["arpis_qa_question"] = question.strip()

                except Exception as exc:

                    st.error(f"Question answering failed: {exc}")
                    st.exception(exc)

    if "arpis_qa_result" in st.session_state:

        result = st.session_state["arpis_qa_result"]

        st.markdown("---")
        st.markdown("### Answer")

        status = result.get("status", "unknown")

        if status == "evidence_found":
            st.success("Evidence found in your research collection.")
        else:
            st.info(
                f"Response status: {status.replace('_', ' ').title()}"
            )

        answer = result.get("answer")

        if answer:
            st.markdown(answer)
        else:
            st.warning("ARPIS did not generate an answer.")

        intent = result.get("intent")

        if intent:
            st.caption(f"Detected question intent: {intent}")

        evidence = result.get("evidence", [])

        st.markdown("---")
        st.markdown(
            f"### Supporting Evidence ({len(evidence)})"
        )

        if evidence:

            for index, item in enumerate(evidence, start=1):

                source = item.get("source") or {}

                filename = source.get("filename", "Unknown file")
                section = source.get("section", "Unknown section")

                start_page = source.get("start_page")
                end_page = source.get("end_page")

                page_label = format_page_label(
                    start_page,
                    end_page,
                )

                with st.expander(
                    f"Evidence {index}: {section} — {page_label}",
                    expanded=(index == 1),
                ):

                    st.markdown(
                        item.get(
                            "text",
                            "No evidence text available.",
                        )
                    )

                    matched_sentence = item.get("matched_sentence")

                    if matched_sentence:
                        st.markdown("**Matched sentence**")
                        st.write(matched_sentence)

                    st.caption(f"Source: {filename}")

                    relevance = item.get("relevance_score")

                    if relevance is not None:
                        st.caption(f"Relevance score: {relevance}")

        else:

            st.info("No supporting evidence was returned.")

        citations = result.get("citations", [])

        st.markdown("---")
        st.markdown(f"### Citations ({len(citations)})")

        if citations:

            for citation in citations:

                filename = citation.get("filename", "Unknown file")
                section = citation.get("section", "Unknown section")

                page_label = format_page_label(
                    citation.get("start_page"),
                    citation.get("end_page"),
                )

                st.markdown(
                    f"- **{filename}** — {section} — {page_label}"
                )

        else:

            st.caption("No citations available for this response.")


# ==================================================
# PAPER COMPARISON
# ==================================================

elif page == "Paper Comparison":

    st.markdown("## Paper Comparison")

    st.caption(
        "Compare research objectives, methodologies, datasets, "
        "experiments, findings and other research dimensions."
    )

    st.markdown("---")

    comparison_papers = service.get_papers()

    if len(comparison_papers) < 2:

        st.warning(
            "At least two papers are required for comparison."
        )

    else:

        paper_lookup = {
            paper["id"]: paper.get("title", "Untitled paper")
            for paper in comparison_papers
        }

        paper_ids = list(paper_lookup.keys())

        with st.form("paper_comparison_form"):

            st.markdown("### Select Research Papers")

            selected_ids = st.multiselect(
                "Choose exactly two papers",
                options=paper_ids,
                default=paper_ids[:2],
                format_func=lambda paper_id: (
                    f"{paper_lookup[paper_id]} (ID: {paper_id})"
                ),
            )

            similarity_threshold = st.slider(
                "Evidence similarity threshold",
                min_value=0.30,
                max_value=0.90,
                value=0.55,
                step=0.05,
                help=(
                    "Controls how closely evidence passages must match "
                    "to be considered similar."
                ),
            )

            compare_clicked = st.form_submit_button(
                "Compare Papers",
                type="primary",
                use_container_width=True,
            )

        if compare_clicked:

            if len(selected_ids) != 2:

                st.warning("Please select exactly two papers.")

            else:

                with st.spinner("Analyzing research intelligence..."):

                    try:

                        result = service.compare_papers(
                            paper_ids=selected_ids,
                            similarity_threshold=similarity_threshold,
                        )

                        st.session_state[
                            "arpis_comparison_result"
                        ] = result

                    except Exception as exc:

                        st.error(f"Comparison failed: {exc}")
                        st.exception(exc)

        if "arpis_comparison_result" in st.session_state:

            result = st.session_state["arpis_comparison_result"]

            st.markdown("---")
            st.markdown("### Comparison Overview")

            metric1, metric2, metric3 = st.columns(3)

            metric1.metric(
                "Papers Compared",
                result.get("paper_count", 0),
            )

            metric2.metric(
                "Comparisons Generated",
                result.get("comparison_count", 0),
            )

            metric3.metric(
                "Similarity Threshold",
                f"{result.get('similarity_threshold', 0):.2f}",
            )

            st.markdown("### Research Intelligence Availability")

            for paper in result.get("paper_status", []):

                with st.container(border=True):

                    st.markdown(
                        f"**{paper.get('title', 'Untitled')}**"
                    )

                    if paper.get("filename"):
                        st.caption(paper["filename"])

                    if paper.get("has_research_intelligence"):
                        st.success("Research intelligence available")
                    else:
                        st.warning(
                            "Research intelligence not available"
                        )

                    available = paper.get("available_categories", [])
                    missing = paper.get("missing_categories", [])

                    col1, col2 = st.columns(2)

                    col1.metric("Available categories", len(available))
                    col2.metric("Missing categories", len(missing))

                    if available:
                        st.caption(
                            "Available: " + ", ".join(available)
                        )

                    if missing:
                        st.caption(
                            "Missing: " + ", ".join(missing)
                        )

            comparisons = result.get("comparisons", [])

            st.markdown("---")
            st.markdown("### Detailed Research Comparison")

            if not comparisons:
                st.info(
                    "No pairwise comparison results were generated."
                )

            for comparison_index, comparison in enumerate(
                comparisons,
                start=1,
            ):

                left_paper = comparison.get("left_paper", {})
                right_paper = comparison.get("right_paper", {})

                st.markdown(
                    f"#### Comparison {comparison_index}"
                )

                left_col, right_col = st.columns(2)

                with left_col:

                    st.markdown(
                        f"**{left_paper.get('title', 'Paper A')}**"
                    )

                    st.caption(
                        left_paper.get("filename")
                        or "Filename unavailable"
                    )

                with right_col:

                    st.markdown(
                        f"**{right_paper.get('title', 'Paper B')}**"
                    )

                    st.caption(
                        right_paper.get("filename")
                        or "Filename unavailable"
                    )

                categories = comparison.get("categories", {})

                for category_key, category in categories.items():

                    category_name = category.get(
                        "category_name",
                        category_key.replace("_", " ").title(),
                    )

                    left_count = category.get("left_evidence_count", 0)
                    right_count = category.get("right_evidence_count", 0)
                    matched_count = category.get("matched_count", 0)

                    with st.expander(
                        (
                            f"{category_name} | "
                            f"Evidence: {left_count} vs {right_count} | "
                            f"Matched: {matched_count}"
                        ),
                        expanded=False,
                    ):

                        summary1, summary2, summary3 = st.columns(3)

                        summary1.metric("Paper A evidence", left_count)
                        summary2.metric("Paper B evidence", right_count)
                        summary3.metric("Matched pairs", matched_count)

                        matched_pairs = category.get("matched_pairs", [])

                        st.markdown("**Matched Evidence**")

                        if matched_pairs:

                            for pair_index, pair in enumerate(
                                matched_pairs,
                                start=1,
                            ):

                                st.markdown(f"Match {pair_index}")
                                st.json(pair)

                        else:

                            st.caption("No matched evidence pairs found.")

                        unmatched_left = category.get("unmatched_left", [])
                        unmatched_right = category.get("unmatched_right", [])

                        evidence_col1, evidence_col2 = st.columns(2)

                        with evidence_col1:

                            st.markdown(
                                "**Paper A — Unmatched Evidence**"
                            )

                            if unmatched_left:

                                for item in unmatched_left:

                                    st.markdown(
                                        item.get(
                                            "text",
                                            "Evidence text unavailable.",
                                        )
                                    )

                                    st.caption(
                                        f"Section: {item.get('section', 'Unknown')} "
                                        f"| Pages: {format_page_label(item.get('start_page'), item.get('end_page'))}"
                                    )

                                    st.divider()

                            else:

                                st.caption("No unmatched evidence.")

                        with evidence_col2:

                            st.markdown(
                                "**Paper B — Unmatched Evidence**"
                            )

                            if unmatched_right:

                                for item in unmatched_right:

                                    st.markdown(
                                        item.get(
                                            "text",
                                            "Evidence text unavailable.",
                                        )
                                    )

                                    st.caption(
                                        f"Section: {item.get('section', 'Unknown')} "
                                        f"| Pages: {format_page_label(item.get('start_page'), item.get('end_page'))}"
                                    )

                                    st.divider()

                            else:

                                st.caption("No unmatched evidence.")


# ==================================================
# PDF UPLOAD AND INGESTION
# ==================================================

elif page == "PDF Upload":

    st.markdown("## PDF Upload & Ingestion")

    st.caption(
        "Add academic research papers to your ARPIS library "
        "and make them searchable through the research intelligence system."
    )

    st.markdown("---")

    # ----------------------------------------------
    # LIBRARY CAPACITY
    # ----------------------------------------------

    current_count = service.get_paper_count()

    remaining_capacity = max(
        0,
        MAX_PAPERS - current_count,
    )

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("Papers in Library", current_count)
    metric2.metric("Maximum Capacity", MAX_PAPERS)
    metric3.metric("Available Slots", remaining_capacity)

    display_capacity_progress(current_count)

    st.markdown("---")

    # ----------------------------------------------
    # UPLOAD INSTRUCTIONS
    # ----------------------------------------------

    st.markdown("### Upload Research Papers")

    st.write(
        "Select one or more academic PDF files. "
        "ARPIS will extract their content, identify metadata, "
        "analyze research sections, and index searchable evidence."
    )

    st.info(
        "Uploaded PDF files are preserved in separate batch folders "
        "inside data/uploads/batches."
    )

    # ----------------------------------------------
    # PDF UPLOAD FORM
    # ----------------------------------------------

    with st.form("arpis_pdf_upload_form"):

        uploaded_files = st.file_uploader(
            "Choose PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help="You can upload multiple research papers together.",
        )

        upload_clicked = st.form_submit_button(
            "Process Uploaded Papers",
            type="primary",
            use_container_width=True,
        )

    # ----------------------------------------------
    # PROCESS UPLOAD BATCH
    # ----------------------------------------------

    if upload_clicked:

        if not uploaded_files:

            st.warning("Please select at least one PDF file.")

        elif remaining_capacity <= 0:

            st.error(
                "Your research library has reached its maximum capacity."
            )

        else:

            batch_id = uuid4().hex

            batch_directory = (
                DATA_DIR
                / "uploads"
                / "batches"
                / batch_id
            )

            try:

                batch_directory.mkdir(
                    parents=True,
                    exist_ok=False,
                )

                saved_files = save_uploaded_pdfs(
                    uploaded_files,
                    batch_directory,
                )

                st.markdown("---")
                st.markdown("### Live Ingestion Progress")

                progress_bar = st.progress(
                    0.0,
                    text="Preparing PDF ingestion...",
                )

                status_area = st.empty()

                def progress_callback(update):
                    display_ingestion_progress(
                        update,
                        progress_bar,
                        status_area,
                    )

                ingestion_result = service.ingest_papers(
                    directory=batch_directory,
                    progress_callback=progress_callback,
                )

                progress_bar.progress(
                    1.0,
                    text="Ingestion process completed.",
                )

                status_area.success(
                    "ARPIS has finished processing the uploaded batch."
                )

                st.session_state[
                    "arpis_upload_result"
                ] = ingestion_result

                st.session_state[
                    "arpis_upload_batch"
                ] = str(batch_directory)

                st.session_state[
                    "arpis_upload_files"
                ] = len(saved_files)

                st.success(
                    "PDF ingestion process completed."
                )

                # Refresh the displayed library information.
                papers = service.get_papers()
                paper_count = service.get_paper_count()

            except Exception as exc:

                st.error(f"Upload or ingestion failed: {exc}")

                st.exception(exc)

                st.warning(
                    "The uploaded files have been preserved "
                    "in their batch folder, if they were saved successfully."
                )

    # ----------------------------------------------
    # DISPLAY INGESTION RESULTS
    # ----------------------------------------------

    if "arpis_upload_result" in st.session_state:

        result = st.session_state["arpis_upload_result"]

        st.markdown("---")
        st.markdown("### Ingestion Report")

        total_files = result.get("total_files", 0)
        successful = result.get("successful", 0)
        duplicates = result.get("skipped_duplicates", 0)
        capacity_skips = result.get("skipped_capacity", 0)
        failed = result.get("failed", 0)

        col1, col2, col3 = st.columns(3)

        col1.metric("Files Processed", total_files)
        col2.metric("Successfully Added", successful)
        col3.metric("Failed", failed)

        col4, col5 = st.columns(2)

        col4.metric("Duplicates Skipped", duplicates)
        col5.metric("Capacity Skips", capacity_skips)

        # ------------------------------------------
        # SUCCESSFUL PAPERS
        # ------------------------------------------

        successful_results = result.get("results", [])

        with st.expander(
            f"Successfully Added ({successful})",
            expanded=successful > 0,
        ):

            if successful_results:

                for item in successful_results:

                    st.markdown(
                        f"**{item.get('title', 'Untitled paper')}**"
                    )

                    st.caption(
                        f"Database ID: {item.get('database_id', 'Unavailable')} "
                        f"| arXiv ID: {item.get('arxiv_id', 'Not available')}"
                    )

            else:

                st.caption("No papers were successfully added.")

        # ------------------------------------------
        # DUPLICATE PAPERS
        # ------------------------------------------

        duplicate_results = result.get("duplicates", [])

        with st.expander(f"Duplicate Papers ({duplicates})"):

            if duplicate_results:

                for item in duplicate_results:
                    st.json(item)

            else:

                st.caption("No duplicate papers detected.")

        # ------------------------------------------
        # CAPACITY SKIPS
        # ------------------------------------------

        capacity_results = result.get("capacity_skips", [])

        with st.expander(f"Capacity Skips ({capacity_skips})"):

            if capacity_results:

                for item in capacity_results:
                    st.json(item)

            else:

                st.caption("No papers were skipped due to capacity.")

        # ------------------------------------------
        # FAILED PAPERS
        # ------------------------------------------

        failure_results = result.get("failures", [])

        with st.expander(f"Failed Papers ({failed})"):

            if failure_results:

                for item in failure_results:
                    st.json(item)

            else:

                st.caption("No ingestion failures reported.")

        # ------------------------------------------
        # UPLOAD STORAGE
        # ------------------------------------------

        batch_path = st.session_state.get("arpis_upload_batch")

        if batch_path:

            st.markdown("---")
            st.markdown("### Upload Storage")

            st.code(
                batch_path,
                language="text",
            )

        # ------------------------------------------
        # UPDATED LIBRARY COUNT
        # ------------------------------------------

        st.markdown("---")

        updated_count = service.get_paper_count()

        st.metric(
            "Updated Library Count",
            updated_count,
        )

        display_capacity_progress(updated_count)
