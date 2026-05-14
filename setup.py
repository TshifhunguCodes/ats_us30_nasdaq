from setuptools import setup, find_packages

setup(
    name="ats_us30_nas",
    version="1.0.0",
    description="US30 & Nasdaq Autonomous Trading System — Scalp M5 + Swing H1 + ML-Adaptive",
    author="Tshifhungu",
    packages=find_packages(exclude=["tests*", "scripts*"]),
    python_requires=">=3.10",
    install_requires=[
        "MetaTrader5>=5.0.45",
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "joblib>=1.3.0",
        "colorlog>=6.7.0",
        "python-dotenv>=1.0.0",
        "pytz>=2023.3",
        "requests>=2.31.0",
        "scipy>=1.11.0",
    ],
    extras_require={
        "dev": ["pytest>=7.4.0", "pytest-cov>=4.1.0"]
    },
    entry_points={
        "console_scripts": [
            "ats-start=main:main",
        ]
    },
)
