
from pathlib import Path


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Main directories
APP_DIR = PROJECT_ROOT / "app"
DATA_DIR = PROJECT_ROOT / "data"
PAPERS_DIR = DATA_DIR / "papers"
PROCESSED_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"
SAMPLE_DIR = DATA_DIR / "sample"

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
TESTS_DIR = PROJECT_ROOT / "tests"
DOCS_DIR = PROJECT_ROOT / "docs"
LOGS_DIR = PROJECT_ROOT / "logs"


# Application information
PROJECT_NAME = "ARPIS"
PROJECT_FULL_NAME = "AI Research Paper Intelligence System"
PROJECT_VERSION = "0.1.0"

# Initial processing settings
MAX_PAPERS = 500
SUPPORTED_FILE_FORMATS = [".pdf"]


def validate_project_structure() -> bool:
    """Check whether essential project directories exist."""

    required_directories = [
        DATA_DIR,
        PAPERS_DIR,
        PROCESSED_DIR,
        METADATA_DIR,
        SAMPLE_DIR,
        LOGS_DIR,
    ]

    return all(directory.exists() for directory in required_directories)
