from enum import Enum


class CountryDialect(str, Enum):
    """
    Dialect classes derived from the ADI-17 dataset notations and augmented.
    Paper: https://ieeexplore.ieee.org/document/9052982
    """
    ALG = "ALG"
    EGY = "EGY"
    IRA = "IRA"
    JOR = "JOR"
    KSA = "KSA"
    KUW = "KUW"
    LEB = "LEB"
    LIB = "LIB"
    MAU = "MAU"
    MOR = "MOR"
    OMA = "OMA"
    PAL = "PAL"
    QAT = "QAT"
    SUD = "SUD"
    SYR = "SYR"
    UAE = "UAE"
    YEM = "YEM"
    TUN = "TUN"


class RegionDialect(str, Enum):
    """
    Coarse classification of dialect and other generalized forms
    of Arabic (MSA and Classic).
    Note: Here, Egyptian is considered a country-level dialect.
    """
    MSA = "MSA"  # Modern Standard Arabic
    CLA = "CLA"  # Classic Arabic 
    GLF = "GLF"  # Gulf
    NAF = "NAF"  # North African
    LEV = "LEV"  # Levantine


class ExtraLanguage(str, Enum):
    """
    Additional languages used for SSL pre-training.
    """
    FR = "FR"  # French
    EN = "EN"  # English
    IT = "IT"  # Italian
    SP = "SP"  # Spanish
    ML = "ML"  # Maltese
