import logging

from .dialect_enums import CountryDialect, RegionDialect, ExtraLanguage

if not logging.getLogger().hasHandlers():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

DEFAULT_SAMPLE_RATE = 16_000
__all__ = ['CountryDialect', 'RegionDialect', 'ExtraLanguage', 'DEFAULT_SAMPLE_RATE']
