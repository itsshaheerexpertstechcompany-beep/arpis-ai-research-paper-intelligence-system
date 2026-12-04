# ARPIS — AI Research Paper Intelligence System

**An AI-powered platform for processing, searching, analyzing, and understanding academic research papers.**

ARPIS is a modular research intelligence application that transforms academic PDF documents into structured, searchable research resources. It combines document processing, OCR, research analysis, semantic search, keyword retrieval, and evidence-based question answering in one application.

## Overview

Academic research often requires researchers to read large collections of papers, locate relevant evidence, understand methodologies, compare findings, and identify research directions.

ARPIS aims to streamline these activities through an integrated document-processing and research-retrieval workflow.

The application provides a Streamlit-based interface for managing research papers and accessing its research intelligence capabilities.

## Key Features

### Document ingestion
- Upload individual or multiple PDF documents.
- Process documents through a batch-ingestion pipeline.
- Validate files and identify duplicates.
- Track ingestion progress.
- Maintain a configurable research-library capacity.

### OCR and PDF processing
- Extract text and page-level information using PyMuPDF.
- Detect pages with insufficient extractable text.
- Apply RapidOCR to scanned and image-based pages.
- Preserve extracted page content for downstream processing.

### Metadata extraction
- Extract available paper titles and authors.
- Identify arXiv identifiers when available.
- Retrieve academic metadata through arXiv integration.
- Store extracted metadata.

### Research intelligence
Extract structured research information, including:
- Research objectives
- Research problems
- Methodology
- Datasets
- Results
- Limitations
- Future research directions

### Academic section extraction
Identify and organize academic paper sections to support structured analysis and retrieval.

### Hybrid research search
ARPIS combines two retrieval approaches:

- **Semantic retrieval:** Sentence Transformer embeddings and FAISS vector search.
- **Keyword retrieval:** BM25-based lexical search.

The retrieval system also supports metadata-based filtering, including publication year and section-related filters.

### Research question answering
Ask questions about the indexed research collection and retrieve relevant evidence with source-aware references.

### Paper comparison
Compare research papers using their extracted research intelligence and similarity-based analysis.

### Persistent storage and index management
- SQLite-based research-paper storage.
- Document hash-based duplicate detection.
- Versioned retrieval-index generations.
- Index validation and recovery workflows.

## Application Interface

The dashboard provides six main workspace sections:

| Section | Purpose |
|---|---|
| Overview | Research-library statistics and system overview |
| Paper Library | Browse stored research papers |
| Research Search | Search indexed research content |
| Ask ARPIS | Ask questions using retrieved research evidence |
| Paper Comparison | Compare stored research papers |
| PDF Upload | Upload and process multiple research PDFs |

## System Architecture

```mermaid
flowchart TD
    A["Streamlit Dashboard"] --> B["ARPIS Application Service"]

    B --> C["PDF Batch Ingestion"]
    B --> D["Research Search"]
    B --> E["Research Question Answering"]
    B --> F["Paper Comparison"]

    C --> G["PDF Validation and Deduplication"]
    G --> H["PyMuPDF Text Extraction"]
    H --> I{"Usable Page Text?"}
    I -->|No| J["RapidOCR"]
    I -->|Yes| K["Extracted Page Content"]
    J --> K

    K --> L["Metadata Extraction"]
    K --> M["Section Extraction"]
    K --> N["Research Intelligence"]
    K --> O["Page-Aware Chunking"]

    L --> P[("SQLite Database")]
    M --> P
    N --> P

    O --> Q["Sentence Transformer Embeddings"]
    O --> R["BM25 Keyword Index"]

    Q --> S["FAISS Vector Search"]
    S --> T["Versioned Index Management"]
    R --> T

    T --> U["Hybrid Retrieval"]
    U --> D
    U --> E
    P --> F
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Dashboard | Streamlit |
| PDF processing | PyMuPDF |
| OCR | RapidOCR |
| Metadata integration | arXiv API |
| Embeddings | Sentence Transformers |
| Embedding model | all-MiniLM-L6-v2 |
| Vector retrieval | FAISS |
| Keyword retrieval | BM25 |
| Database | SQLite |
| Numerical computing | NumPy |
| Model runtime | PyTorch |
| Testing | pytest |

## Project Structure

```text
AI-Research-Intelligence/
│
├── app/
│   ├── analysis/
│   ├── core/
│   ├── dashboard/
│   ├── database/
│   ├── ingestion/
│   ├── intelligence/
│   ├── knowledge_graph/
│   ├── reporting/
│   ├── retrieval/
│   ├── services/
│   └── config.py
│
├── data/                  # Local research data (not published)
├── docs/
│   ├── architecture/
│   ├── development/
│   ├── guides/
│   ├── methodology/
│   └── research/
│
├── experiments/
├── scripts/
├── tests/
├── assets/
│   ├── screenshots/
│   ├── diagrams/
│   └── demo/
│
├── benchmark_pdf.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### Requirements

- Python environment compatible with the pinned dependencies.
- Git.
- Internet access for initial dependency installation and model downloads where required.

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AI-Research-Intelligence
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

### 3. Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Launch ARPIS

```powershell
streamlit run app/dashboard/main.py
```

Open the local address displayed in the terminal.

## Running Tests

Run the test suite from the project root:

```powershell
python -m pytest -q
```

The project previously reached 89 passing tests during development. The final test result should be verified again before publishing.

## Example Workflow

1. Launch the ARPIS dashboard.
2. Open PDF Upload.
3. Select one or more academic PDF files.
4. Start batch processing.
5. Review ingestion progress and results.
6. Open the Paper Library.
7. Search for relevant research topics.
8. Ask ARPIS questions about indexed evidence.
9. Compare papers using the available comparison functionality.

## Configuration

The current project configuration includes:

| Setting | Value |
|---|---|
| Project name | ARPIS |
| Full name | AI Research Paper Intelligence System |
| Version | 0.1.0 |
| Maximum paper capacity | 500 |
| Supported format | PDF |

These settings are defined in `app/config.py`.

## Testing and Reliability

The test suite covers several important application areas:

- Application service
- Batch ingestion and indexing
- Batch recovery
- Database operations
- Index recovery
- Metadata storage
- Paper comparison
- Question answering
- Research analysis
- Retrieval
- Section extraction

## Limitations

ARPIS is an evolving research software project.

- OCR accuracy depends on document quality and layout.
- Complex mathematical notation and tables may not be extracted perfectly.
- Metadata extraction may be incomplete for some documents.
- Academic papers can have inconsistent section structures.
- Retrieval results depend on document quality, chunking, and indexing.
- Generated research answers and extracted findings require verification against original papers.
- Initial model downloads may require an internet connection.

## Roadmap

Potential future development includes:

- Improved document-layout understanding.
- More accurate OCR and metadata extraction.
- Advanced research-gap identification.
- Expanded citation and reference analysis.
- Knowledge-graph-based research exploration.
- Retrieval-quality evaluation and benchmarking.
- More comprehensive reporting and export functionality.
- Performance optimization for larger research collections.

## Engineering Principles

ARPIS is being developed around:

- Modular software architecture.
- Reliable document processing.
- Traceable research evidence.
- Semantic and lexical information retrieval.
- Persistent and validated indexing.
- Automated testing.
- Practical research workflows.

## License

A license has not yet been selected. Licensing will be determined before the repository is published publicly.

## Author

**M. Shaheer Ahmad**

GitHub: [GitHub Profile](https://github.com/itsshaheerexpertstechcompany-beep)

---

**ARPIS — Turning academic papers into searchable research intelligence.**