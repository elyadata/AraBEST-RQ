from logging import INFO, basicConfig, getLogger
from shutil import rmtree

basicConfig(level=INFO)
logger = getLogger(__name__)

def cleanup_cache(cache_dir: str) -> None:
    """
    Delete the HuggingFace cache directory.

    Args:
        cache_dir: Path to the cache directory to delete
    """
    logger.info(f"Deleting cache directory: {cache_dir}")
    try:
        rmtree(cache_dir)
        logger.info("Cache directory deleted successfully.")
    except OSError as e:
        logger.error(f"Error deleting cache directory {cache_dir}: {e}")
