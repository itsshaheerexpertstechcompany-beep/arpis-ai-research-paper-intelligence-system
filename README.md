# ARPIS — AI Research Paper Intelligence System

**An intelligent research paper management, retrieval, analysis, and comparison system.**

[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Interface-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![FAISS](https://img.shields.io/badge/Vector%20Search-FAISS-green.svg)](https://github.com/facebookresearch/faiss)
[![Tests](https://img.shields.io/badge/Tests-89%20Passed-success.svg)](#testing)

ARPIS (AI Research Paper Intelligence System) is a Python-based research intelligence application designed to help researchers organize academic papers, retrieve relevant information, explore research findings, and compare multiple papers through a unified interface.

The system combines PDF processing, metadata extraction, structured research analysis, semantic vector search, keyword retrieval, and evidence-based question answering.

**GitHub Repository:**  
https://github.com/itsshaheerexpertstechcompany-beep/arpis-ai-research-paper-intelligence-system

---

## Table of Contents

- [Overview](#overview)
- [Problems Addressed](#problems-addressed)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Running ARPIS](#running-arpis)
- [Using the System](#using-the-system)
- [Research Retrieval and Analysis](#research-retrieval-and-analysis)
- [Configuration](#configuration)
- [Testing](#testing)
- [Current Limitations](#current-limitations)
- [Future Development](#future-development)
- [Engineering Approach](#engineering-approach)
- [Author](#author)

---

## Overview

Academic research involves reading large numbers of papers, identifying relevant information, comparing methodologies, and locating evidence across lengthy documents.

ARPIS aims to simplify this process by creating a centralized research paper intelligence environment.

Users can upload research papers in PDF format, extract document information, build a searchable research library, retrieve relevant passages, ask questions using indexed evidence, and compare research papers across multiple analytical categories.

The system is designed with a local-first approach. Research documents, databases, and generated indexes are maintained within the local project environment.

### Project Objectives

- Simplify the organization of academic research papers.
- Automate the extraction of useful research information.
- Enable semantic and keyword-based document retrieval.
- Provide evidence-based answers with page references.
- Support structured comparison between research papers.
- Maintain reliable indexing and recovery mechanisms.
- Support a research library with a configurable capacity of 500 papers.

---

## Problems Addressed

ARPIS addresses several common challenges in academic research:

| Research challenge | ARPIS approach |
|---|---|
| Managing large collections of research papers | Centralized PDF research library |
| Finding relevant information in lengthy papers | Hybrid semantic and keyword retrieval |
| Identifying research objectives and methodologies | Structured research intelligence extraction |
| Locating supporting evidence | Evidence-based retrieval with page citations |
| Comparing multiple research papers | Multi-category paper comparison |
| Processing multiple documents | Batch PDF ingestion |
| Handling duplicate documents | SHA-256 and arXiv-based duplicate detection |
| Maintaining reliable search indexes | Versioned index generations and recovery |

---

## Key Features

### 1. PDF Ingestion and Processing

- Upload individual or multiple PDF research papers.
- Extract document text using PyMuPDF.
- Apply OCR using RapidOCR when usable text is unavailable.
- Extract paper metadata.
- Detect duplicate documents.
- Process multiple papers through batch ingestion.
- Track processing results and failures.

### 2. Research Metadata Extraction

ARPIS extracts available paper information, including:

- Paper title
- Authors
- Publication information
- arXiv identifiers, where available
- Publication dates
- Document metadata

The system also integrates with the arXiv API for supported metadata retrieval.

### 3. Structured Research Intelligence

The research analysis component identifies information across several research categories:

- Research objectives
- Research problems
- Methodologies
- Datasets
- Experimental results
- Limitations
- Future research directions

Extracted information is associated with available document sections and page references.

### 4. Hybrid Research Retrieval

ARPIS combines semantic and keyword-based retrieval.

**Semantic retrieval**
- Sentence Transformers
- `all-MiniLM-L6-v2`
- 384-dimensional embeddings
- FAISS vector indexing

**Keyword retrieval**
- BM25
- Rank-based keyword matching

**Hybrid ranking**
- Reciprocal Rank Fusion (RRF)
- Additional heuristic evidence reranking

This combination helps retrieve relevant passages using both conceptual similarity and keyword matching.

### 5. Evidence-Based Research Q&A

Users can ask questions about indexed research papers.

The Q&A engine:
- Retrieves relevant research passages.
- Evaluates candidate evidence.
- Prioritizes relevant sentences.
- Reduces duplicate evidence.
- Returns answers supported by retrieved document content.
- Provides paper and page references where available.

ARPIS currently uses retrieval and rule-based evidence selection for its Q&A functionality rather than an LLM-generated answer pipeline.

### 6. Research Paper Comparison

The comparison engine evaluates research papers across nine categories:

1. Research objectives
2. Research problems
3. Research gaps
4. Methodologies
5. Datasets
6. Experiments
7. Key findings
8. Limitations
9. Future directions

It uses sentence embeddings and cosine similarity to identify related evidence and differences between papers.

### 7. Research Library Management

- SQLite-based paper database.
- Configurable maximum capacity of 500 papers.
- Duplicate detection using SHA-256 hashes.
- arXiv identifier-based duplicate checks.
- Database migrations.
- Transactional capacity enforcement.

### 8. Index Management and Recovery

ARPIS uses versioned index generations to improve indexing reliability.

The implementation includes:
- Separate vector and keyword index artifacts.
- Generation validation.
- Active generation tracking.
- Atomic active-pointer updates.
- Recovery from missing or invalid active-generation pointers.
- Fallback to valid saved generations.

---
## Application Screenshots

### ARPIS 1
![ARPIS Screenshot 1](assets/screenshots/ARPIS%201.png)

### ARPIS 2
![ARPIS Screenshot 2](assets/screenshots/ARPIS%202.png)

### ARPIS 3
![ARPIS Screenshot 3](assets/screenshots/ARPIS%203.png)

### ARPIS 4
![ARPIS Screenshot 4](assets/screenshots/ARPIS%204.png)

### ARPIS 5
![ARPIS Screenshot 5](assets/screenshots/ARPIS%205.png)

### ARPIS 6
![ARPIS Screenshot 6](assets/screenshots/ARPIS%206.png)

## ARPIS Architecture Diagram

![ARPIS System Architecture](assets/diagrams/arpis-architecture.png)

## System Architecture

The following diagram illustrates the main application workflow.

```mermaid
flowchart TD
    A[Research Paper PDFs] --> B[PDF Ingestion]
    B --> C[Text Extraction and OCR]
    C --> D[Metadata Extraction]
    C --> E[Section Extraction]
    D --> F[Research Intelligence Analysis]
    E --> F
    F --> G[SQLite Research Database]
    F --> H[Page-Aware Chunking]
    H --> I[Sentence Transformer Embeddings]
    H --> J[BM25 Keyword Index]
    I --> K[FAISS Vector Index]
    J --> L[Hybrid Retrieval]
    K --> L
    L --> M[Evidence-Based Q&A]
    L --> N[Research Paper Comparison]
    G --> O[Streamlit Dashboard]
    M --> O
    N --> O
```

### Main Processing Pipeline

1. A user uploads one or more PDF documents.
2. The ingestion component validates and processes the documents.
3. Text is extracted, with OCR used when required.
4. Metadata and research sections are identified.
5. Structured research information is extracted.
6. The document is stored in the research database.
7. Text is divided into page-aware chunks.
8. Embeddings and keyword indexes are generated.
9. The indexing system publishes a validated generation.
10. The dashboard provides access to search, Q&A, and comparison functionality.

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| User interface | Streamlit |
| PDF processing | PyMuPDF |
| OCR | RapidOCR |
| Metadata retrieval | arXiv API |
| Text embeddings | Sentence Transformers |
| Embedding model | all-MiniLM-L6-v2 |
| Vector search | FAISS |
| Keyword search | BM25 |
| Numerical processing | NumPy |
| Research database | SQLite |
| Similarity comparison | Cosine similarity |
| Testing | Pytest |
| Version control | Git and GitHub |

---

## Project Structure

```text
arpis-ai-research-paper-intelligence-system/
│
├── app/
│   ├── config.py
│   │
│   ├── dashboard/
│   │   ├── __init__.py
│   │   └── main.py
│   │
│   ├── database/
│   │   └── database.py
│   │
│   ├── ingestion/
│   │   ├── arxiv_client.py
│   │   ├── batch_processor.py
│   │   ├── metadata_extractor.py
│   │   ├── metadata_store.py
│   │   └── pdf_reader.py
│   │
│   ├── intelligence/
│   │   ├── paper_comparator.py
│   │   ├── qa_engine.py
│   │   ├── research_analyzer.py
│   │   └── section_extractor.py
│   │
│   ├── retrieval/
│   │   ├── chunker.py
│   │   ├── embedder.py
│   │   ├── hybrid_search.py
│   │   ├── index_manager.py
│   │   ├── keyword_search.py
│   │   ├── metadata_filters.py
│   │   ├── retriever.py
│   │   └── vector_store.py
│   │
│   └── services/
│       ├── __init__.py
│       └── arpis_service.py
│
├── scripts/
│   ├── rebuild_database_linked_index.py
│   ├── rebuild_page_aware_index.py
│   └── test_real_paper_qa.py
│
├── tests/
│   ├── test_arpis_service.py
│   ├── test_batch_indexing.py
│   ├── test_batch_processor.py
│   ├── test_batch_recovery.py
│   ├── test_database.py
│   ├── test_index_recovery.py
│   ├── test_metadata_store.py
│   ├── test_paper_comparison.py
│   ├── test_qa_engine.py
│   ├── test_research_analyzer.py
│   ├── test_retrieval.py
│   └── test_section_extractor.py
│
├── docs/
├── assets/
├── benchmark_pdf.py
├── requirements.txt
├── .gitignore
└── README.md
```

Local runtime data, uploaded PDFs, databases, generated indexes, and virtual environments are intentionally excluded from version control.

---

## Installation

### Prerequisites

- Python with compatibility for the pinned dependencies.
- Git.
- Visual Studio Code or another Python development environment.
- Internet access for initial package installation and model downloads.

### 1. Clone the Repository

```bash
git clone https://github.com/itsshaheerexpertstechcompany-beep/arpis-ai-research-paper-intelligence-system.git

cd arpis-ai-research-paper-intelligence-system
```

### 2. Create a Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use the environment's Python executable directly in the commands below.

### 3. Upgrade pip

```powershell
python -m pip install --upgrade pip
```

### 4. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 5. Verify Installation

```powershell
python -m pip check
```

---

## Running ARPIS

From the project root, with the virtual environment activated:

```powershell
streamlit run app/dashboard/main.py
```

Streamlit will launch the application in your browser.

---

## Using the System

The dashboard provides six main sections:

| Section | Purpose |
|---|---|
| Overview | Research library statistics and system overview |
| Paper Library | View and manage stored research papers |
| Research Search | Retrieve relevant research content |
| Ask ARPIS | Ask questions using indexed research evidence |
| Paper Comparison | Compare research papers across analytical categories |
| PDF Upload | Upload and process individual or multiple PDFs |

### Example Workflow

1. Launch the Streamlit application.
2. Open the PDF Upload section.
3. Upload one or more research papers.
4. Allow the ingestion pipeline to process the documents.
5. Open the Paper Library to review processed papers.
6. Use Research Search to retrieve relevant content.
7. Ask ARPIS questions about the research library.
8. Compare selected papers using the comparison interface.

---

## Configuration

The main configuration is maintained in:

```text
app/config.py
```

Current project settings include:

| Setting | Value |
|---|---|
| Project name | ARPIS |
| Project version | 0.1.0 |
| Maximum paper capacity | 500 |
| Supported document format | PDF |
| Database | SQLite |
| Embedding model | all-MiniLM-L6-v2 |
| Embedding dimensions | 384 |

The application maintains local data directories for uploaded papers, processed documents, metadata, and search indexes.

---

## Testing

ARPIS includes automated tests for its main application components.

The test suite covers:

- Database operations
- PDF batch processing
- Metadata extraction and storage
- Indexing and recovery
- Research analysis
- Section extraction
- Hybrid retrieval
- Evidence-based Q&A
- Paper comparison
- Application service integration

### Run the Complete Test Suite

```powershell
python -m pytest -q
```

### Latest Verified Test Result

**89 passed in 117.53 seconds**

This result was obtained locally during project preparation before publication to GitHub.

---

## Current Limitations

ARPIS is an actively developed research intelligence project. Its current implementation has several limitations:

- PDF is currently the supported document format.
- OCR currently uses English-language processing.
- Research intelligence extraction relies on rule-based and pattern-based methods.
- Q&A uses retrieved evidence and rule-based answer selection rather than generative LLM responses.
- Retrieval and comparison quality depend on document extraction quality and the selected embedding model.
- The application has not yet been validated across a broad range of operating systems and hardware configurations.
- The 500-paper capacity is a configured application limit, not a claim of production-scale performance benchmarking.

These limitations provide clear directions for future research and engineering improvements.

---

## Future Development

Potential future development areas include:

- Advanced LLM-assisted research analysis.
- More sophisticated research question answering.
- Improved research gap identification.
- Knowledge graph construction and exploration.
- Citation network analysis.
- Support for additional academic document formats.
- Multilingual OCR and document processing.
- Improved research recommendation capabilities.
- Expanded performance and scalability benchmarking.
- Enhanced evaluation using larger and more diverse research collections.

These are development goals, not claims of already implemented functionality.

---

## Engineering Approach

ARPIS has been developed with an emphasis on:

- Modular application architecture.
- Separation of ingestion, intelligence, retrieval, and presentation layers.
- Reproducible dependency management.
- Automated testing.
- Duplicate prevention.
- Transactional database operations.
- Validated and recoverable index generations.
- Evidence traceability through document references.
- Local management of research data.

The project is developed incrementally, with implementation and testing used to validate individual system components.

---

## Author

**M. Shaheer Ahmad**

AI Systems Developer | Founder, Experts Tech

- GitHub: https://github.com/itsshaheerexpertstechcompany-beep
- Project: https://github.com/itsshaheerexpertstechcompany-beep/arpis-ai-research-paper-intelligence-system

---

## License

No open-source license has been selected for this repository yet.

---

**ARPIS — Making academic research more searchable, structured, and accessible.**